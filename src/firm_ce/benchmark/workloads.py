# type: ignore
from dataclasses import dataclass, field
import json
import os
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from firm_ce.common.constants import NUM_THREADS
from firm_ce.common.typing import npfloat


@dataclass
class BenchmarkWorkload:
    """A batch of decision vectors `xs` (shape: ``(n_points, ndim)``) ready for evaluation."""

    name: str
    xs: NDArray[npfloat]
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return int(self.xs.shape[0])

    @property
    def ndim(self) -> int:
        return int(self.xs.shape[1])


def resolve_results_solution_dir(scenario, model_folder: Optional[str]) -> str:
    """
    Resolves the scenario-level results directory from ``model_folder`` without mutating it.

    Accepts:
      - ``"latest"``: picks the most recently created non-temp folder in ``results/``.
      - A direct path to a scenario folder containing population logs (e.g. ``results/.../7percent_full``).
      - A model-level results folder (e.g. ``results/firmeur_...`` or ``firmeur_...``), automatically
        appending the scenario subdirectory ``<scenario_name>_<balancing_type>``.
    """
    if model_folder is None:
        raise ValueError("`model_folder` must be provided for population-based benchmark workloads.")

    folder = model_folder
    if folder == "latest":
        base_dir = "results"
        if not os.path.isdir(base_dir):
            raise FileNotFoundError("No 'results' directory found when resolving model_folder='latest'.")
        dirs = [
            os.path.join(base_dir, d)
            for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d)) and "temp" not in d.lower()
        ]
        if not dirs:
            raise FileNotFoundError("No previous results directories found in 'results/'.")
        folder = max(dirs, key=os.path.getctime)
    elif not os.path.isdir(folder):
        candidate = os.path.join("results", folder)
        if os.path.isdir(candidate):
            folder = candidate
        else:
            raise FileNotFoundError(f"Model folder not found: '{model_folder}'.")

    # If the user already pointed directly at the scenario solution directory, use it as-is.
    pop_markers = ("latest_population.npy", "latest_population.csv", "population.bin", "current_optimum.csv")
    if any(os.path.exists(os.path.join(folder, marker)) for marker in pop_markers):
        return folder

    scenario_subdir = os.path.basename(scenario.solution_dir)
    sol_dir = os.path.join(folder, scenario_subdir)
    if os.path.isdir(sol_dir):
        return sol_dir

    # Fallback: if there is a single subdirectory containing population logs, use it.
    subdirs = [
        os.path.join(folder, d)
        for d in os.listdir(folder)
        if os.path.isdir(os.path.join(folder, d))
        and any(os.path.exists(os.path.join(folder, d, marker)) for marker in pop_markers)
    ]
    if len(subdirs) == 1:
        return subdirs[0]

    raise FileNotFoundError(
        f"Could not locate scenario subdirectory '{scenario_subdir}' inside '{folder}'."
    )


def _extract_xs_and_violations(
    raw_pop: np.ndarray,
    ndim: int,
) -> Tuple[NDArray[npfloat], Optional[NDArray[npfloat]]]:
    """
    Extracts decision vectors ``xs`` (shape ``(N, ndim)``) and optional constraint violations
    from a logged population array.

    Supports:
      - MHMGA format: ``[objective, violation, fitness, x_0, ..., x_{ndim-1}]`` (``ndim + 3`` cols)
      - DE format: ``[x_0, ..., x_{ndim-1}, energy]`` (``ndim + 1`` cols)
      - Raw decision matrix: ``[x_0, ..., x_{ndim-1}]`` (``ndim`` cols)
    """
    if raw_pop.ndim == 1:
        raw_pop = raw_pop.reshape(1, -1)

    n_cols = raw_pop.shape[1]
    if n_cols == ndim + 3:
        violations = raw_pop[:, 1].astype(npfloat, copy=False)
        xs = raw_pop[:, 3 : ndim + 3].astype(npfloat, copy=False)
        return xs, violations
    if n_cols == ndim + 1:
        xs = raw_pop[:, :ndim].astype(npfloat, copy=False)
        return xs, None
    if n_cols == ndim:
        return raw_pop.astype(npfloat, copy=False), None

    raise ValueError(
        f"Population array has {n_cols} columns, which does not match scenario ndim={ndim} "
        f"(expected {ndim}, {ndim + 1}, or {ndim + 3})."
    )


def _apply_feasibility_filter(
    xs: NDArray[npfloat],
    violations: Optional[NDArray[npfloat]],
    feasibility_filter: str,
) -> NDArray[npfloat]:
    mode = feasibility_filter.lower()
    if mode == "all" or violations is None:
        return xs

    if mode == "feasible":
        mask = violations <= 0.0
    elif mode == "infeasible":
        mask = violations > 0.0
    else:
        raise ValueError(f"Unknown feasibility_filter '{feasibility_filter}'. Use 'all', 'feasible', or 'infeasible'.")

    filtered = xs[mask]
    if filtered.shape[0] == 0:
        raise ValueError(f"No individuals matched feasibility_filter='{feasibility_filter}' (total={xs.shape[0]}).")
    return filtered


def _resize_batch(
    xs: NDArray[npfloat],
    batch_size: Optional[int],
    seed: int,
) -> NDArray[npfloat]:
    """
    Adjusts ``xs`` to ``batch_size`` rows if requested:
      - ``batch_size is None``: returns contiguous ``xs`` unchanged.
      - ``batch_size <= len(xs)``: deterministic subsample without replacement.
      - ``batch_size > len(xs)``: deterministic tiling + remainder slice.
    """
    xs = np.ascontiguousarray(xs, dtype=npfloat)
    if batch_size is None or batch_size == xs.shape[0]:
        return xs

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    n = xs.shape[0]
    rng = np.random.default_rng(seed)
    if batch_size < n:
        idx = rng.choice(n, size=batch_size, replace=False)
        return np.ascontiguousarray(xs[idx], dtype=npfloat)

    reps = batch_size // n
    rem = batch_size % n
    chunks = [xs] * reps
    if rem > 0:
        chunks.append(xs[rng.choice(n, size=rem, replace=False)])
    return np.ascontiguousarray(np.vstack(chunks), dtype=npfloat)


def load_latest_population(
    scenario,
    model_folder: str,
    batch_size: Optional[int] = None,
    feasibility_filter: str = "all",
    seed: int = 42,
) -> BenchmarkWorkload:
    """Loads ``latest_population.npy`` (falling back to ``.csv``) from ``model_folder``."""
    sol_dir = resolve_results_solution_dir(scenario, model_folder)
    ndim = len(scenario.lower_bounds)

    npy_path = os.path.join(sol_dir, "latest_population.npy")
    csv_path = os.path.join(sol_dir, "latest_population.csv")

    if os.path.exists(npy_path):
        raw_pop = np.load(npy_path)
        loaded_from = npy_path
    elif os.path.exists(csv_path):
        raw_pop = pd.read_csv(csv_path, header=None, dtype=npfloat).to_numpy()
        loaded_from = csv_path
    else:
        raise FileNotFoundError(
            f"Neither 'latest_population.npy' nor 'latest_population.csv' found in '{sol_dir}'."
        )

    xs, violations = _extract_xs_and_violations(raw_pop, ndim)
    total_logged = int(xs.shape[0])
    xs = _apply_feasibility_filter(xs, violations, feasibility_filter)
    xs = _resize_batch(xs, batch_size, seed)

    name = "latest_population" if feasibility_filter == "all" else f"latest_population[{feasibility_filter}]"
    return BenchmarkWorkload(
        name=name,
        xs=xs,
        source="latest_population",
        metadata={
            "path": loaded_from,
            "total_logged_rows": total_logged,
            "feasibility_filter": feasibility_filter,
        },
    )


def _infer_generation_layout(sol_dir: str, ndim: int) -> Tuple[int, Optional[int]]:
    """
    Infers ``(pop_cols, rows_per_generation)`` for ``population.bin`` using
    ``mhmga_config.json`` and/or ``latest_population.npy``.
    """
    pop_cols: Optional[int] = None
    rows_per_gen: Optional[int] = None

    latest_npy = os.path.join(sol_dir, "latest_population.npy")
    if os.path.exists(latest_npy):
        arr = np.load(latest_npy, mmap_mode="r")
        rows_per_gen = int(arr.shape[0])
        pop_cols = int(arr.shape[1])

    config_json = os.path.join(sol_dir, "mhmga_config.json")
    if pop_cols is None and os.path.exists(config_json):
        with open(config_json, "r") as f:
            meta = json.load(f)
        pop_cols = int(meta.get("pop_cols", ndim + 3))

    if pop_cols is None:
        pop_cols = ndim + 3

    return pop_cols, rows_per_gen


def load_population_history_stages(
    scenario,
    model_folder: str,
    stages: Sequence[float] = (0.0, 0.5, 1.0),
    batch_size: Optional[int] = None,
    feasibility_filter: str = "all",
    seed: int = 42,
) -> List[BenchmarkWorkload]:
    """
    Slices population snapshots from ``population.bin`` at fractional progress points
    (e.g. ``0.0`` = start/early, ``0.5`` = mid-run, ``1.0`` = final generation) to measure
    how evaluation speed changes across stages of the optimisation.
    """
    sol_dir = resolve_results_solution_dir(scenario, model_folder)
    bin_path = os.path.join(sol_dir, "population.bin")
    if not os.path.exists(bin_path) or os.path.getsize(bin_path) == 0:
        raise FileNotFoundError(f"Non-empty 'population.bin' not found in '{sol_dir}'.")

    ndim = len(scenario.lower_bounds)
    pop_cols, rows_per_gen = _infer_generation_layout(sol_dir, ndim)
    dtype = np.dtype(npfloat)
    total_rows = os.path.getsize(bin_path) // (pop_cols * dtype.itemsize)
    if total_rows == 0:
        raise ValueError(f"'population.bin' in '{sol_dir}' contains 0 complete rows.")

    window_rows = rows_per_gen if rows_per_gen is not None else min(total_rows, batch_size or max(NUM_THREADS * 4, 64))
    window_rows = min(window_rows, total_rows)
    mmap_pop = np.memmap(bin_path, dtype=dtype, mode="r", shape=(total_rows, pop_cols))

    workloads: List[BenchmarkWorkload] = []
    max_start = max(0, total_rows - window_rows)

    for stage in stages:
        frac = float(np.clip(stage, 0.0, 1.0))
        start_row = int(round(frac * max_start))
        # Snap to generation boundaries when rows_per_gen is known and divides cleanly.
        if rows_per_gen and rows_per_gen > 0 and max_start >= rows_per_gen:
            gen_idx = int(round(frac * (max_start // rows_per_gen)))
            start_row = min(gen_idx * rows_per_gen, max_start)
        end_row = start_row + window_rows

        block = np.array(mmap_pop[start_row:end_row], dtype=npfloat)
        xs, violations = _extract_xs_and_violations(block, ndim)
        try:
            xs = _apply_feasibility_filter(xs, violations, feasibility_filter)
        except ValueError:
            # Skip stages with zero matching individuals if filtering (e.g., no feasible at stage 0.0)
            continue
        xs = _resize_batch(xs, batch_size, seed)

        pct = int(round(frac * 100))
        label = f"history@{pct}%"
        if feasibility_filter != "all":
            label += f"[{feasibility_filter}]"

        workloads.append(
            BenchmarkWorkload(
                name=label,
                xs=xs,
                source="population_history",
                metadata={
                    "path": bin_path,
                    "stage_fraction": frac,
                    "row_slice": (start_row, end_row),
                    "total_rows": total_rows,
                    "feasibility_filter": feasibility_filter,
                },
            )
        )

    if not workloads:
        raise ValueError(
            f"No population_history stages produced valid samples for feasibility_filter='{feasibility_filter}'."
        )
    return workloads


def build_x0_workload(
    scenario,
    batch_size: Optional[int] = None,
    perturb_sigma: float = 0.0,
    seed: int = 42,
) -> BenchmarkWorkload:
    """
    Constructs a parallel batch from the scenario's heuristic initial guess ``scenario.x0``.

    When ``perturb_sigma == 0.0``, duplicates ``x0`` ``batch_size`` times so all worker threads
    are saturated. When ``perturb_sigma > 0.0``, applies Gaussian jitter scaled by
    ``perturb_sigma * (upper_bounds - lower_bounds)`` and clips to bounds.
    """
    if scenario.x0.size == 0:
        raise ValueError(f"Scenario '{scenario.name}' has no initial guess `x0` available.")

    n = batch_size if batch_size is not None else max(NUM_THREADS * 4, 64)
    x0 = np.asarray(scenario.x0, dtype=npfloat).reshape(1, -1)
    xs = np.repeat(x0, n, axis=0)

    if perturb_sigma > 0.0:
        rng = np.random.default_rng(seed)
        lb = np.asarray(scenario.lower_bounds, dtype=npfloat)
        ub = np.asarray(scenario.upper_bounds, dtype=npfloat)
        span = ub - lb
        noise = rng.normal(loc=0.0, scale=perturb_sigma, size=xs.shape).astype(npfloat) * span
        # Keep index 0 as exact unperturbed x0 for reference
        noise[0, :] = 0.0
        xs = np.clip(xs + noise, lb, ub).astype(npfloat, copy=False)
        name = f"x0_perturbed(s={perturb_sigma:g})"
        source = "x0_perturbed"
    else:
        name = "x0_duplicated"
        source = "x0"

    return BenchmarkWorkload(
        name=name,
        xs=np.ascontiguousarray(xs, dtype=npfloat),
        source=source,
        metadata={"batch_size": n, "perturb_sigma": perturb_sigma, "seed": seed},
    )


def build_random_workload(
    scenario,
    batch_size: Optional[int] = None,
    seed: int = 42,
) -> BenchmarkWorkload:
    """Generates uniform random points within ``[lower_bounds, upper_bounds]`` (cold-start regime)."""
    n = batch_size if batch_size is not None else max(NUM_THREADS * 4, 64)
    rng = np.random.default_rng(seed)
    lb = np.asarray(scenario.lower_bounds, dtype=np.float64)
    ub = np.asarray(scenario.upper_bounds, dtype=np.float64)
    xs = rng.uniform(lb, ub, size=(n, lb.shape[0])).astype(npfloat)

    return BenchmarkWorkload(
        name="random_uniform",
        xs=np.ascontiguousarray(xs, dtype=npfloat),
        source="random",
        metadata={"batch_size": n, "seed": seed},
    )


def load_optimum_workload(
    scenario,
    model_folder: str,
    batch_size: Optional[int] = None,
) -> BenchmarkWorkload:
    """Loads ``current_optimum.csv`` from ``model_folder`` and duplicates it ``batch_size`` times."""
    sol_dir = resolve_results_solution_dir(scenario, model_folder)
    opt_path = os.path.join(sol_dir, "current_optimum.csv")
    if not os.path.exists(opt_path):
        raise FileNotFoundError(f"'current_optimum.csv' not found in '{sol_dir}'.")

    ndim = len(scenario.lower_bounds)
    row = pd.read_csv(opt_path, header=None).to_numpy().flatten()
    if row.size >= ndim + 2:
        x_opt = row[2 : ndim + 2].astype(npfloat)
    elif row.size == ndim:
        x_opt = row.astype(npfloat)
    else:
        raise ValueError(f"Unexpected column count ({row.size}) in '{opt_path}' for ndim={ndim}.")

    n = batch_size if batch_size is not None else max(NUM_THREADS * 4, 64)
    xs = np.repeat(x_opt.reshape(1, -1), n, axis=0)

    return BenchmarkWorkload(
        name="optimum_duplicated",
        xs=np.ascontiguousarray(xs, dtype=npfloat),
        source="optimum",
        metadata={"path": opt_path, "batch_size": n},
    )
