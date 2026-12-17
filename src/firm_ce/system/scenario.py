# type: ignore
import csv
from datetime import datetime
import gc
import os
import shutil
from re import sub
from typing import Dict

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult

from firm_ce.common.helpers import parse_comma_separated
from firm_ce.common.logging import init_model_logger, init_results_directory
from firm_ce.common.typing import npfloat, npintp
from firm_ce.io.binary_logs import recover_interrupted_run
from firm_ce.io.data_model import ModelData
from firm_ce.io.file_manager import DataFile
from firm_ce.io.traces import (
    load_datafiles_to_fuels,
    load_datafiles_to_generators,
    load_datafiles_to_network,
    load_datafiles_to_storages,
    peek_scenario_data_bounds,
    unload_data_from_fuels,
    unload_data_from_generators,
    unload_data_from_network,
    unload_data_from_storages,
)
from firm_ce.optimisation.solver import get_solver
from firm_ce.scalar.entities.components import construct_Fleet_object
from firm_ce.scalar.entities.topology import construct_Network_object
from firm_ce.scalar.methods import static_m
from firm_ce.system.config import ModelConfig
from firm_ce.system.parameters import construct_ScenarioParameters_object
from firm_ce.system.space import (
    approximate_feasible_solution,
    assign_indices_and_get_abs_bounds,
    assign_unit_type_idx,
    build_capacity_space_scaler,
    construct_relative_space,
    get_tech_index_map,
    parse_x0,
)
from firm_ce.tensor.entities.static import StaticTensor


class Scenario:
    def __init__(
        self,
        model_data: ModelData,
        config: ModelConfig,
        scenario_id: int,
    ) -> None:
        self.data_status = False
        self.logger = model_data.logger

        self.model_data = model_data
        self.config = config
        self.scenario_data = self.model_data.scenarios[scenario_id]
        self.id = scenario_id
        self.name = self.scenario_data["scenario_name"].lower()

        model_location = getattr(model_data, "model_location", None)
        logging_flag = getattr(model_data, "logging_flag", True)
        if model_location == "new" and logging_flag:
            timestamp = getattr(model_data, "run_timestamp", datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.results_dir = init_results_directory(
                model_data.model_name,
                logging_flag,
                "new",
                scenario_name=self.name,
                timestamp=timestamp,
            )
            self.solution_dir = self.results_dir
        else:
            self.results_dir = model_data.results_dir
            self.solution_dir = self.results_dir

        self.network = construct_Network_object(
            self.get_scenario_dicts(model_data.nodes),
            self.get_scenario_dicts(model_data.lines),
            self.scenario_data["networksteps_max"],
        )
        self.static = construct_ScenarioParameters_object(
            self.scenario_data,
            len(self.network.nodes),
            self.config.limit_timesteps,
            self.config.interval_aggregation,
            data_bounds=self._get_period_data_bounds(),
        )
        self.fleet = construct_Fleet_object(
            self.get_scenario_dicts(model_data.generators),
            self.get_scenario_dicts(model_data.storages),
            self.get_scenario_dicts(model_data.fuels),
            self.network.minor_lines,
            self.network.nodes,
        )

        self.lower_bounds_abs, self.upper_bounds_abs, self.asset_node_map = assign_indices_and_get_abs_bounds(
            self.fleet, self.network
        )

        self.x0_raw, self.x0_is_relative = parse_x0(self.name, model_data.x0s)
        self.x0_abs = np.array([], dtype=npfloat)
        self.x0_rel = np.array([], dtype=npfloat)

        self.statistics = None
        self.solution = None
        self.solutionTensor = None
        self.noptima = None
        self.noptimaTensors = None
        self.assign_unit_type_idx()
        self.relative_space_constructed = False

    def __repr__(self):
        return f"Scenario({self.id!r} {self.name!r})"

    def write_scenario_archive(self) -> str:
        """
        Writes `<solution_dir>/scenario_archive.csv` containing the header and
        only the row corresponding to this scenario from `scenarios.csv`.
        """
        os.makedirs(self.solution_dir, exist_ok=True)
        archive_path = os.path.join(self.solution_dir, "scenario_archive.csv")
        config_dir = getattr(self.model_data, "config_directory", None)
        scenarios_csv = os.path.join(config_dir, "scenarios.csv") if config_dir else None

        if scenarios_csv and os.path.isfile(scenarios_csv):
            with open(scenarios_csv, "r", newline="", encoding="utf-8") as fin:
                rows = list(csv.reader(fin))
            if rows:
                header = rows[0]
                name_idx = header.index("scenario_name") if "scenario_name" in header else None
                id_idx = header.index("id") if "id" in header else None
                matched_rows = []
                for row in rows[1:]:
                    if name_idx is not None and row[name_idx].strip().lower() == self.name:
                        matched_rows.append(row)
                        break
                    if name_idx is None and id_idx is not None and str(row[id_idx]).strip() == str(self.id):
                        matched_rows.append(row)
                        break
                with open(archive_path, "w", newline="", encoding="utf-8") as fout:
                    writer = csv.writer(fout)
                    writer.writerow(header)
                    writer.writerows(matched_rows)
                return archive_path

        # Fallback when scenario is instantiated without a scenarios.csv on disk
        keys = list(self.scenario_data.keys())
        with open(archive_path, "w", newline="", encoding="utf-8") as fout:
            writer = csv.DictWriter(fout, fieldnames=keys)
            writer.writeheader()
            writer.writerow(self.scenario_data)
        return archive_path

    def create_solution_directory(self) -> None:
        os.makedirs(self.solution_dir, exist_ok=True)

        # Ensure file logger writes to `<solution_dir>/log.txt` for per-scenario runs
        if getattr(self.model_data, "model_location", None) == "new" and getattr(self.model_data, "logging_flag", True):
            log_path = os.path.abspath(os.path.join(self.solution_dir, "log.txt"))
            has_handler = any(
                getattr(h, "baseFilename", None) and os.path.abspath(h.baseFilename) == log_path
                for h in getattr(self.logger, "handlers", [])
            )
            if not has_handler:
                self.logger = init_model_logger(self.solution_dir)

        config_dir = getattr(self.model_data, "config_directory", None)
        config_csv = os.path.join(config_dir, "config.csv") if config_dir else None
        config_archive = os.path.join(self.solution_dir, "config_archive.csv")
        if config_csv and os.path.isfile(config_csv) and (
            getattr(self.model_data, "model_location", None) == "new" or not os.path.exists(config_archive)
        ):
            shutil.copy(config_csv, config_archive)

        scenario_archive = os.path.join(self.solution_dir, "scenario_archive.csv")
        if getattr(self.model_data, "model_location", None) == "new" or not os.path.exists(scenario_archive):
            self.write_scenario_archive()

    def assign_indices_and_get_abs_bounds(self) -> tuple[NDArray[npfloat], NDArray[npfloat]]:
        lower, upper, asset_node_map = assign_indices_and_get_abs_bounds(self.fleet, self.network)
        self.asset_node_map = asset_node_map
        return lower, upper

    def construct_relative_space(self) -> None:
        if not self.data_status:
            raise RuntimeError("Load datafiles before constructing relative space")

        self.lower_bounds_rel, self.upper_bounds_rel, self.abs_rel_scaler = construct_relative_space(
            self.fleet,
            self.network,
            self.lower_bounds_abs,
            self.upper_bounds_abs,
        )
        self.relative_space_constructed = True

    def convert_x_to_rel(self, x_abs: NDArray[float]) -> NDArray[float]:
        if not self.relative_space_constructed:
            raise RuntimeError(
                "Must have called `scenario.construct_relative_space` before running arbitrary conversion"
            )
        return x_abs / self.abs_rel_scaler

    def convert_x_to_abs(self, x_rel: NDArray[float]) -> NDArray[float]:
        if not self.relative_space_constructed:
            raise RuntimeError(
                "Must have called `scenario.construct_relative_space` before running arbitrary conversion"
            )
        return x_rel * self.abs_rel_scaler

    def set_relative_scalers(self) -> None:
        if self.config.parameterisation == "relative":
            for node in self.network.nodes.values():
                node.relative_scaler = node.mean_demand

            for line in self.network.major_lines.values():
                idx = line.candidate_x_idx
                if idx != -1:
                    line.relative_scaler = self.abs_rel_scaler[idx]

        elif self.config.parameterisation == "absolute":
            for node in self.network.nodes.values():
                node.relative_scaler = 1.0

            for line in self.network.major_lines.values():
                idx = line.candidate_x_idx
                if idx != -1:
                    line.relative_scaler = 1.0

    def set_canonical_bounds_and_x0(self) -> None:
        if self.config.parameterisation == "relative":
            self.lower_bounds, self.upper_bounds, self.x0 = (
                self.lower_bounds_rel,
                self.upper_bounds_rel,
                self.x0_rel,
            )
        elif self.config.parameterisation == "absolute":
            self.lower_bounds, self.upper_bounds, self.x0 = (
                self.lower_bounds_abs,
                self.upper_bounds_abs,
                self.x0_abs,
            )
        else:
            raise ValueError(f"Unknown parameterisation type: {self.config.parameterisation}")

    def encode_nodes(self) -> None:
        self.Nodel = [node.name for node in self.network.nodes.values()]
        self.nodel_int = np.arange(len(self.Nodel), dtype=npintp)

    def construct_tensors(self) -> None:
        if not self.data_status:
            raise RuntimeError("Load datafiles before constructing tensors")

        self.encode_nodes()
        self.staticTensor = StaticTensor(
            self.static,
            self.fleet,
            self.network,
            self.asset_node_map,
            self.abs_rel_scaler,
            self.config.parameterisation == "relative",
        )

    def deconstruct_tensors(self) -> None:
        if hasattr(self, "staticTensor"):
            del self.staticTensor

    def load_datafiles(self) -> None:
        datafiles = self._get_datafiles(self.model_data.datafiles, self.model_data.data_directory)

        period = (
            int(self.static.start_year),
            int(self.static.start_month),
            int(self.static.year_count),
        )

        if self.config.limit_timesteps is not None:
            self.logger.info(
                f"Slicing data to first {self.config.limit_timesteps} timesteps from "
                f"{period[0]:04d}-{period[1]:02d} per config file."
            )

        load_datafiles_to_network(
            self.network,
            datafiles,
            self.config.limit_timesteps,
            period,
            self.config.demand_multiple,
            self.config.interval_aggregation,
        )
        load_datafiles_to_generators(
            self.fleet,
            datafiles,
            self.static.resolution,
            self.config.limit_timesteps,
            period,
            self.config.interval_aggregation,
        )
        load_datafiles_to_fuels(
            self.fleet,
            datafiles,
            period,
            self.config.interval_aggregation,
        )
        load_datafiles_to_storages(
            self.fleet,
            datafiles,
            self.config.limit_timesteps,
            period,
            self.config.interval_aggregation,
        )

        static_m.set_year_energy_demand(self.static, self.network.nodes)
        self.data_status = True

        self.construct_relative_space()
        self.projection_matrix = self.build_capacity_space_scaler()
        self.set_relative_scalers()

        if self.x0_raw.size > 0:
            if self.x0_is_relative:
                self.x0_rel = np.clip(self.x0_raw, self.lower_bounds_rel, self.upper_bounds_rel)
                self.x0_abs = self.convert_x_to_abs(self.x0_rel)
            else:
                self.x0_abs = np.clip(self.x0_raw, self.lower_bounds_abs, self.upper_bounds_abs)
                self.x0_rel = self.convert_x_to_rel(self.x0_abs)
        else:
            self.x0_rel, self.x0_abs = self._approximate_feasible_solution()

        self.set_canonical_bounds_and_x0()

        if self.config.backend == "tensor":
            self.construct_tensors()

        return None

    def unload_datafiles(self) -> None:
        unload_data_from_network(self.network)
        unload_data_from_generators(self.fleet)
        unload_data_from_fuels(self.fleet)
        unload_data_from_storages(self.fleet)

        static_m.unset_year_energy_demand(self.static)

        self.deconstruct_tensors()
        self.data_status = False

        gc.collect()

        return None

    def reset_static(self) -> None:
        self.static = construct_ScenarioParameters_object(
            self.scenario_data,
            len(self.network.nodes),
            self.config.limit_timesteps,
            self.config.interval_aggregation,
            data_bounds=self._get_period_data_bounds(),
        )
        return None

    def _get_period_data_bounds(self):
        needs_bounds = any(
            int(float(self.scenario_data.get(field, -1))) == -1
            for field in ("start_year", "start_month", "number_of_years")
        )
        if not needs_bounds:
            return None

        cache = getattr(self.model_data, "_datafile_bounds_cache", None)
        if cache is None:
            cache = {}
            self.model_data._datafile_bounds_cache = cache

        return peek_scenario_data_bounds(
            self.model_data.datafiles,
            self.name,
            self.model_data.data_directory,
            cache=cache,
        )

    def get_scenario_dicts(self, imported_dict: Dict[str, Dict[str, str]]) -> Dict[str, str]:
        """Extract scenario dict from model dict."""
        return {
            idx: imported_dict[idx]
            for idx in imported_dict
            if self.name in parse_comma_separated(imported_dict[idx]["scenarios"])
            or parse_comma_separated(imported_dict[idx]["scenarios"]) == ["all"]
        }

    def _get_datafiles(
        self, datafile_filenames_dict: Dict[str, Dict[str, str]], data_directory: str
    ) -> Dict[str, DataFile]:
        """Filter or prepare datafiles specific to this scenario."""
        return {
            idx: DataFile(datafile_filenames_dict[idx], data_directory)
            for idx in datafile_filenames_dict
            if self.name.lower() in parse_comma_separated(datafile_filenames_dict[idx]["scenarios"])
            or parse_comma_separated(datafile_filenames_dict[idx]["scenarios"]) == ["all"]
        }

    def _approximate_feasible_solution(self) -> tuple[NDArray[npfloat], NDArray[npfloat]]:
        if not self.data_status:
            raise RuntimeError("Load datafiles before constructing approximate feasible solution")
        if not self.relative_space_constructed:
            raise RuntimeError(
                "Must have called `scenario.construct_relative_space` before constructing approximate feasible solution"
            )
        return approximate_feasible_solution(
            self.fleet,
            self.network,
            self.lower_bounds_abs,
            self.lower_bounds_rel,
            self.upper_bounds_rel,
            self.abs_rel_scaler,
        )

    def assign_unit_type_idx(self) -> None:
        backend = getattr(self.config, "backend", "scalar")
        self.unit_type_idx, self.details_length = assign_unit_type_idx(self.fleet, self.network, backend)

    def get_nodal_demand_totals(self) -> np.ndarray:
        """
        Returns 1D array of total horizon energy demand (in model units, e.g. GWh)
        for each node in canonical node order.
        """
        if not self.data_status:
            raise RuntimeError("Load datafiles before querying nodal demand totals.")
        n_nodes = len(self.network.nodes)
        totals = np.zeros(n_nodes, dtype=npfloat)
        hours = self.static.intervals_count * self.static.resolution
        for node in self.network.nodes.values():
            totals[node.order] = npfloat(node.mean_demand * hours)
        return totals

    def build_capacity_space_scaler(
        self,
        space_norm: str | None = None,
        space_agg: str | None = None,
    ) -> np.ndarray:
        return build_capacity_space_scaler(self, space_norm, space_agg)

    def inspect_mhmga_recombination(
        self,
        starting_population: np.ndarray,
        objectives: np.ndarray = None,
        constraints: np.ndarray = None,
        evaluate_offspring: bool = True,
        **hyperparameters,
    ) -> dict:
        solver = get_solver(self)
        return solver.inspect_mhmga_recombination(
            starting_population,
            objectives,
            constraints,
            evaluate_offspring,
            **hyperparameters,
        )

    def _resolve_output_mode(self, output: str, allow_both: bool = False, multi_solution: bool = False) -> str:
        mode = output.lower()
        allowed = (
            ("auto", "scalar", "tensor", "summary", "both")
            if allow_both
            else ("auto", "scalar", "tensor", "summary")
        )
        if mode not in allowed:
            raise ValueError(f"Unknown output='{output}'. Expected one of {allowed}.")
        if mode == "auto":
            if multi_solution:
                return "summary"
            return "tensor" if self.config.backend == "tensor" else "scalar"
        if self.config.backend == "scalar" and mode in ("tensor", "both"):
            raise ValueError(f"Cannot produce output='{mode}' when config.backend == 'scalar'.")
        return mode

    def build_and_evaluate_solution(
        self,
        x,
        retain: bool = True,
        output: str = "auto",
        log: bool = True
    ):
        if not self.data_status:
            raise RuntimeError("Load data first.")
        mode = self._resolve_output_mode(output, allow_both=True, multi_solution=False)
        x = np.asarray(x, dtype=npfloat).reshape(-1)

        if self.config.backend == "tensor":
            from firm_ce.tensor.solution import EvaluateTensor, SolutionTensor
            from firm_ce.tensor.to_scalar import map_tensor_to_scalar

            if log:
                self.logger.info(f"Building and evaluating tensor solution for scenario: '{self.name}'")
            solutionTensor = SolutionTensor(x, self.staticTensor)
            EvaluateTensor(solutionTensor)
            if log:
                self.logger.info("Built and evaluated.")
            if mode == "summary":
                from firm_ce.analysis.solution_summary import summarize_tensor_solution

                solution = summarize_tensor_solution(self, solutionTensor)
                del solutionTensor
                solutionTensor = None
            elif mode in ("both", "scalar"):
                solution = map_tensor_to_scalar(self, solutionTensor)
                if mode == "scalar":
                    del solutionTensor
                    solutionTensor = None
            else:
                solution = None

        elif self.config.backend == "scalar":
            from firm_ce.scalar.solution import Solution, evaluate

            if log:
                self.logger.info(f"Building and evaluating tensor solution for scenario: '{self.name}'")
            raw_solution = Solution(
                x,
                self.static,
                self.fleet,
                self.network,
                self.config.balancing_type,
                self.config.fixed_costs_threshold,
            )
            evaluate(raw_solution)
            if log:
                self.logger.info("Built and evaluated.")

            if mode == "summary":
                from firm_ce.analysis.solution_summary import summarize_scalar_solution

                solution = summarize_scalar_solution(self, raw_solution)
                del raw_solution
            else:
                solution = raw_solution
            solutionTensor = None
        else:
            raise ValueError(f"Unknown config.backend. Got: '{self.config.backend}'")
        if retain:
            self.solution = solution
            self.solutionTensor = solutionTensor
        return solution, solutionTensor

    def build_and_evaluate_noptima(
        self,
        xs,
        retain: bool = True,
        output: str = "auto",
        chunk_size: int | None = None,
        log: bool = True,
    ):
        if not self.data_status:
            raise RuntimeError("Load data first.")
        mode = self._resolve_output_mode(output, allow_both=False, multi_solution=True)
        if chunk_size is not None and int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        xs = np.asarray(xs, dtype=npfloat)
        if xs.ndim == 1:
            xs = xs.reshape(1, -1)

        if self.config.backend == "tensor":
            from firm_ce.common.constants import NUM_THREADS
            from firm_ce.tensor.solution import build_eval_and_return_solutions
            from firm_ce.tensor.to_scalar import map_tensor_to_scalar

            if mode == "summary":
                from firm_ce.analysis.solution_summary import summarize_tensor_solution

                if log:
                    self.logger.info(f"Building and summarizing tensor noptima for scenario: '{self.name}'")
                step = int(chunk_size) if chunk_size is not None else max(1, int(NUM_THREADS))
                solutions = []
                primary_tensor = None
                for start in range(0, len(xs), step):
                    xs_chunk = np.ascontiguousarray(xs[start : start + step], dtype=npfloat)
                    chunk_dict = build_eval_and_return_solutions(xs_chunk, self.staticTensor)
                    for j in range(len(xs_chunk)):
                        key = npintp(j)
                        sol_t = chunk_dict[key]
                        solutions.append(summarize_tensor_solution(self, sol_t))
                        if retain and start == 0 and j == 0:
                            primary_tensor = sol_t
                        del chunk_dict[key]
                        del sol_t
                    del chunk_dict
                    gc.collect()
                if log:
                    self.logger.info("Built and summarized")
                if retain:
                    self.noptima = solutions
                    self.noptimaTensors = None
                    self.solution = None
                    self.solutionTensor = primary_tensor
                return solutions, None

            if mode == "scalar":
                if log:
                    self.logger.info(f"Building and evaluating tensor->scalar noptima for scenario: '{self.name}'")
                step = int(chunk_size) if chunk_size is not None else max(1, int(NUM_THREADS))
                solutions = []
                for start in range(0, len(xs), step):
                    xs_chunk = np.ascontiguousarray(xs[start : start + step], dtype=npfloat)
                    chunk_dict = build_eval_and_return_solutions(xs_chunk, self.staticTensor)
                    for j in range(len(xs_chunk)):
                        key = npintp(j)
                        sol_t = chunk_dict[key]
                        solutions.append(map_tensor_to_scalar(self, sol_t))
                        del chunk_dict[key]
                        del sol_t
                    del chunk_dict
                    gc.collect()
                if log:
                    self.logger.info("Built and evaluated")
                solutionTensors = None
            else:
                if log:
                    self.logger.info(f"Building and evaluating tensor noptima for scenario: '{self.name}'")
                if len(xs) == 0:
                    solutionTensors = []
                elif chunk_size is not None:
                    step = int(chunk_size)
                    solutionTensors = []
                    for start in range(0, len(xs), step):
                        xs_chunk = np.ascontiguousarray(xs[start : start + step], dtype=npfloat)
                        chunk_dict = build_eval_and_return_solutions(xs_chunk, self.staticTensor)
                        solutionTensors.extend(chunk_dict[npintp(j)] for j in range(len(xs_chunk)))
                else:
                    sol_dict = build_eval_and_return_solutions(xs, self.staticTensor)
                    solutionTensors = [sol_dict[npintp(j)] for j in range(len(xs))]
                if log:
                    self.logger.info("Built and evaluated.")
                solutions = None

        elif self.config.backend == "scalar":
            from firm_ce.common.constants import NUM_THREADS
            from firm_ce.scalar.solution import build_eval_and_return_solutions

            if mode == "summary":
                from firm_ce.analysis.solution_summary import summarize_scalar_solution

                if log:
                    self.logger.info(f"Building and summarizing scalar noptima for scenario: '{self.name}'")
                step = int(chunk_size) if chunk_size is not None else max(1, int(NUM_THREADS))
                solutions = []
                primary_scalar = None
                for start in range(0, len(xs), step):
                    xs_chunk = np.ascontiguousarray(xs[start : start + step], dtype=npfloat)
                    chunk_dict = build_eval_and_return_solutions(
                        xs_chunk,
                        self.static,
                        self.fleet,
                        self.network,
                        self.config.balancing_type,
                        self.config.fixed_costs_threshold,
                    )
                    for j in range(len(xs_chunk)):
                        sol_s = chunk_dict[j]
                        solutions.append(summarize_scalar_solution(self, sol_s))
                        if retain and start == 0 and j == 0:
                            primary_scalar = sol_s
                        del chunk_dict[j]
                        del sol_s
                    del chunk_dict
                    gc.collect()
                    if log:
                        self.logger.info("Built and evaluated")
                if retain:
                    self.noptima = solutions
                    self.noptimaTensors = None
                    self.solution = primary_scalar
                    self.solutionTensor = None
                return solutions, None

            if log:
                self.logger.info(f"Building and evaluating scalar noptima for scenario: '{self.name}'")
            if len(xs) == 0:
                solutions = []
            elif chunk_size is not None:
                step = int(chunk_size)
                solutions = []
                for start in range(0, len(xs), step):
                    xs_chunk = np.ascontiguousarray(xs[start : start + step], dtype=npfloat)
                    chunk_dict = build_eval_and_return_solutions(
                        xs_chunk,
                        self.static,
                        self.fleet,
                        self.network,
                        self.config.balancing_type,
                        self.config.fixed_costs_threshold,
                    )
                    solutions.extend(chunk_dict[j] for j in range(len(xs_chunk)))
            else:
                sol_dict = build_eval_and_return_solutions(
                    xs,
                    self.static,
                    self.fleet,
                    self.network,
                    self.config.balancing_type,
                    self.config.fixed_costs_threshold,
                )
                solutions = [sol_dict[j] for j in range(len(xs))]
            solutionTensors = None
            if log:
                self.logger.info("Built and evaluated")
        else:
            raise ValueError(f"Unknown config.backend. Got: '{self.config.backend}'")

        if retain:
            self.noptima = solutions
            self.noptimaTensors = solutionTensors

            self.solution = solutions[0] if solutions else None
            self.solutionTensor = solutionTensors[0] if solutionTensors else None
        return solutions, solutionTensors

    def build_and_evaluate_solutions(
        self,
        xs,
        retain: bool = True,
        output: str = "auto",
        mhmga_indices=None,
        skip_duplicates: bool = False,
        chunk_size: int | None = None,
        log: bool = True
    ):
        """
        Unified entry point for building and evaluating single-time or MHMGA decision vectors.
        With `output='auto'`, single-time scenarios retain their native full solution (`'tensor'`
        or `'scalar'`), while multi-solution MHMGA ensembles default to `'summary'` (~30 KB
        `SolutionSummary` per alternative in `scenario.noptima` plus a single full index-0
        `solutionTensor` / `solution` for single-solution diagnostics).
        """
        if not self.data_status:
            self.load_datafiles()

        xs_arr = np.asarray(xs, dtype=npfloat)
        if self.config.type == "single_time":
            return self.build_and_evaluate_solution(xs_arr, retain=retain, output=output, log=log)

        if self.config.type.startswith("mhmga"):
            if xs_arr.ndim == 1:
                xs_arr = xs_arr.reshape(1, -1)
            indices = list(range(len(xs_arr))) if mhmga_indices is None else list(mhmga_indices)
            if skip_duplicates and len(xs_arr) > 1 and len(indices) > 0:
                opt = xs_arr[0]
                to_keep = [0]
                for idx in indices:
                    if idx == 0 or np.allclose(xs_arr[idx], opt, atol=1e-4):
                        continue
                    to_keep.append(idx)
                indices = to_keep
            return self.build_and_evaluate_noptima(
                xs_arr[indices],
                retain=retain,
                output=output,
                chunk_size=chunk_size,
                log=log,
            )

        raise ValueError(f"Unknown config.type. Got: '{self.config.type}'")

    def get_tech_index_map(self) -> dict:
        return get_tech_index_map(self.fleet, self.network)

    def solve(self) -> OptimizeResult:
        self.create_solution_directory()

        solver = get_solver(self)
        solver.evaluate()
        return solver.result

    def recover_logs(self) -> NDArray[npfloat] | None:
        """Cleans up binary logs and converts them to CSV after an interrupted run."""
        return recover_interrupted_run(self.solution_dir)

    def polish(self, initial_population: NDArray[npfloat]) -> OptimizeResult:
        _polish_flag = self.config.polish_flag
        self.config.polish_flag = True
        solver = get_solver(self, initial_population)
        solver.evaluate()
        self.config.polish_flag = _polish_flag
        return solver.result
