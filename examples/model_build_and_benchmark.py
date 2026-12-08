"""
Benchmark FIRM_CE model evaluation speed across optimisation stages, backends, and thread counts.

Examples
--------
1. Benchmark using `latest_population.npy` from an existing results folder (read-only):
    python examples/model_build_and_benchmark.py --model-folder results/firmeur_35_7pc_20261201_160423 --scenario 7percent

2. Benchmark speed evolution across early / mid / late stages of `population.bin`:
    python examples/model_build_and_benchmark.py --model-folder latest --scenario 7percent --workloads population_history --history-stages 0.0,0.25,0.5,1.0

3. Benchmark without an existing results folder using duplicated heuristic `x0` and random cold-start points:
    python examples/model_build_and_benchmark.py --scenario 7percent --workloads x0,x0_perturbed,random --batch-size 128

4. Thread-scaling sweep and tensor vs scalar comparison with per-evaluation latency profiling:
    python examples/model_build_and_benchmark.py --model-folder latest --scenario 7percent --backends tensor,scalar --threads 1,2,4,8 --profile-per-eval

5. Quick short-horizon smoke benchmark (1 week = 168 hourly timesteps):
    python examples/model_build_and_benchmark.py --scenario Test --workloads x0,random --batch-size 64 --limit-timesteps 168 --repeats 3
"""

import argparse
import logging
import shutil
import tempfile
import time
from typing import List, Optional, Tuple

from firm_ce.benchmark import BenchmarkConfig, run_benchmark
from firm_ce.model import Model


def _parse_csv_str(value: Optional[str]) -> Optional[Tuple[str, ...]]:
    if value is None:
        return None
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    return items or None


def _parse_csv_int(value: Optional[str]) -> Optional[Tuple[int, ...]]:
    if value is None:
        return None
    items = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    return items or None


def _parse_csv_float(value: str) -> Tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_optional_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    low = value.strip().lower()
    if low in ("true", "t", "1", "yes", "y"):
        return True
    if low in ("false", "f", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value (true/false), got '{value}'.")


def _resolve_scenario(model: Model, scenario_name: Optional[str]):
    if scenario_name is None:
        return next(iter(model.scenarios.values()))
    target = scenario_name.lower()
    for scen in model.scenarios.values():
        if scen.name.lower() == target:
            return scen
    available = [s.name for s in model.scenarios.values()]
    raise ValueError(f"Scenario '{scenario_name}' not found. Available scenarios: {available}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark FIRM_CE parallel model evaluation performance.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="inputs/config",
        help="Path to model config directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="inputs/data",
        help="Path to model data directory.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Scenario name to benchmark (case-insensitive). Defaults to first scenario in config.",
    )
    parser.add_argument(
        "--model-folder",
        type=str,
        default=None,
        help="Existing results folder (or 'latest') to read population logs from (strictly read-only).",
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default=None,
        help=(
            "Comma-separated workloads from: latest_population, population_history, x0, "
            "x0_perturbed, random, optimum. Defaults to 'latest_population' when --model-folder "
            "is given, otherwise 'x0,random'."
        ),
    )
    parser.add_argument(
        "--backends",
        type=str,
        default=None,
        help="Comma-separated backends to benchmark (e.g. 'tensor', 'scalar', or 'tensor,scalar').",
    )
    parser.add_argument(
        "--threads",
        type=str,
        default=None,
        help="Comma-separated Numba thread counts to sweep (e.g. '1,2,4,8'). Defaults to NUM_THREADS.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Number of individuals per batch. For latest_population/population_history, None keeps "
            "the full logged population; for x0/random/optimum, defaults to max(4 * NUM_THREADS, 64)."
        ),
    )
    parser.add_argument(
        "--feasibility",
        type=str,
        default="all",
        choices=("all", "feasible", "infeasible"),
        help="Filter logged populations by feasibility status before benchmarking.",
    )
    parser.add_argument(
        "--history-stages",
        type=str,
        default="0.0,0.5,1.0",
        help="Comma-separated fractional stages in [0, 1] for 'population_history' workload.",
    )
    parser.add_argument(
        "--perturb-sigma",
        type=float,
        default=0.05,
        help="Gaussian jitter std (fraction of bounds width) for 'x0_perturbed' workload.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of untimed warmup calls per (workload, backend, thread_count).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed repetitions per (workload, backend, thread_count).",
    )
    parser.add_argument(
        "--limit-timesteps",
        type=int,
        default=None,
        help="Optional override for config.limit_timesteps (e.g. 8760 for 1 year, 168 for 1 week).",
    )
    parser.add_argument(
        "--interval-aggregation",
        type=int,
        default=None,
        help="Optional override for config.interval_aggregation.",
    )
    parser.add_argument(
        "--save-details",
        type=_parse_optional_bool,
        default=None,
        help="Override config.save_details (true/false) to measure details extraction overhead.",
    )
    parser.add_argument(
        "--mga-space-basis",
        type=str,
        default=None,
        choices=("capacity", "energy"),
        help="Override config.mga_space_basis to compare capacity vs energy-space projection overhead.",
    )
    parser.add_argument(
        "--profile-per-eval",
        action="store_true",
        help="Also profile single-thread per-individual latency (p50/p90/p99 and feasible vs infeasible mean).",
    )
    parser.add_argument(
        "--profile-sample-size",
        type=int,
        default=32,
        help="Max individuals to time individually when --profile-per-eval is enabled.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling/perturbation.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to save benchmark_results.csv and benchmark_report.json.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    workloads = _parse_csv_str(args.workloads)
    if workloads is None:
        workloads = ("latest_population",) if args.model_folder is not None else ("x0", "random")

    scratch_dir = tempfile.mkdtemp(prefix="firm_ce_bench_")
    try:
        t0 = time.perf_counter()
        model = Model(
            config_directory=args.config_dir,
            data_directory=args.data_dir,
            logging_flag=False,
            model_location=scratch_dir,
        )
        build_s = time.perf_counter() - t0
        print(f"[Benchmark] Model built in {build_s:.3f}s")

        scenario = _resolve_scenario(model, args.scenario)

        static_dirty = False
        if args.limit_timesteps is not None:
            scenario.config.limit_timesteps = args.limit_timesteps
            static_dirty = True
        if args.interval_aggregation is not None:
            scenario.config.interval_aggregation = args.interval_aggregation
            static_dirty = True
        if static_dirty:
            scenario.reset_static()

        t_load = time.perf_counter()
        scenario.load_datafiles()
        data_load_s = time.perf_counter() - t_load
        print(
            f"[Benchmark] Scenario '{scenario.name}' data loaded in {data_load_s:.3f}s "
            f"({scenario.static.intervals_count} intervals, {len(scenario.network.nodes)} nodes, "
            f"ndim={len(scenario.lower_bounds)})"
        )

        bench_cfg = BenchmarkConfig(
            workloads=workloads,
            model_folder=args.model_folder,
            backends=_parse_csv_str(args.backends),
            thread_counts=_parse_csv_int(args.threads),
            batch_size=args.batch_size,
            feasibility_filter=args.feasibility,
            history_stages=_parse_csv_float(args.history_stages),
            perturb_sigma=args.perturb_sigma,
            seed=args.seed,
            n_warmup=args.warmup,
            n_repeats=args.repeats,
            save_details=args.save_details,
            mga_space_basis=args.mga_space_basis,
            profile_per_eval=args.profile_per_eval,
            profile_sample_size=args.profile_sample_size,
            output_dir=args.output_dir,
            verbose=True,
        )

        report = run_benchmark(scenario, bench_cfg, data_load_s=data_load_s)
        print()
        print(report.format_table())
    finally:
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            handler.close()
            root_logger.removeHandler(handler)
        shutil.rmtree(scratch_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
