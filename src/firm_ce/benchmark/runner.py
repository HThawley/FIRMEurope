# type: ignore
import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime
import gc
import json
import os
import platform
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from firm_ce.benchmark.workloads import (
    BenchmarkWorkload,
    build_random_workload,
    build_x0_workload,
    load_latest_population,
    load_optimum_workload,
    load_population_history_stages,
)
from firm_ce.common.constants import (
    BITDEPTH,
    BOUNDSCHECK,
    FASTMATH,
    JIT_ENABLED,
    NUM_THREADS,
    TOLERANCE,
)
from firm_ce.common.typing import npfloat
from firm_ce.optimisation.objective_factory import build_objective_bundle
from firm_ce.system.space import assign_unit_type_idx


@dataclass
class BenchmarkConfig:
    """Configuration for benchmarking FIRM model evaluation performance."""

    workloads: Tuple[str, ...] = ("latest_population",)
    model_folder: Optional[str] = None
    backends: Optional[Tuple[str, ...]] = None
    thread_counts: Optional[Tuple[int, ...]] = None
    batch_size: Optional[int] = None
    feasibility_filter: str = "all"
    history_stages: Tuple[float, ...] = (0.0, 0.5, 1.0)
    perturb_sigma: float = 0.05
    seed: int = 42
    n_warmup: int = 1
    n_repeats: int = 5
    save_details: Optional[bool] = None
    mga_space_basis: Optional[str] = None
    profile_per_eval: bool = False
    profile_sample_size: int = 32
    output_dir: Optional[str] = None
    verbose: bool = True


@dataclass
class BenchmarkRecord:
    """Timing and throughput metrics for a single (workload, backend, thread_count) run."""

    workload: str
    source: str
    backend: str
    n_threads: int
    n_points: int
    n_feasible: int
    n_infeasible: int
    feasible_pct: float
    jit_warmup_s: float
    wall_mean_s: float
    wall_std_s: float
    wall_min_s: float
    wall_median_s: float
    wall_max_s: float
    throughput_evals_per_s: float
    ms_per_eval_wall: float
    ms_per_eval_core: float
    speedup_vs_1t: Optional[float] = None
    parallel_efficiency: Optional[float] = None
    single_p50_ms: Optional[float] = None
    single_p90_ms: Optional[float] = None
    single_p99_ms: Optional[float] = None
    single_feas_mean_ms: Optional[float] = None
    single_infeas_mean_ms: Optional[float] = None
    repeat_times_s: List[float] = field(default_factory=list)


@dataclass
class BenchmarkReport:
    """Structured container for benchmark metadata and results."""

    environment: Dict[str, Any]
    scenario_info: Dict[str, Any]
    records: List[BenchmarkRecord]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for rec in self.records:
            d = asdict(rec)
            d.pop("repeat_times_s", None)
            rows.append(d)
        return pd.DataFrame(rows)

    def format_table(self) -> str:
        lines: List[str] = []
        env = self.environment
        sc = self.scenario_info

        lines.append("=" * 108)
        lines.append(
            f"FIRM_CE Benchmark | Scenario: {sc['name']} | "
            f"Intervals: {sc['n_intervals']} | Nodes: {sc['n_nodes']} | ndim: {sc['ndim']}"
        )
        lines.append(
            f"Runtime: Python {env['python_version']} | Numba {env['numba_version']} "
            f"({env['numba_threading_layer']}) | BITDEPTH={env['bitdepth']} | "
            f"FASTMATH={env['fastmath']} | BOUNDSCHECK={env['boundscheck']} | CPUs={env['cpu_count']}"
        )
        if env.get("git_commit"):
            lines.append(f"Git: {env['git_branch'] or 'detached'} @ {env['git_commit']}")
        lines.append("=" * 108)

        if not self.records:
            lines.append("No benchmark records collected.")
            return "\n".join(lines)

        has_scaling = any(r.speedup_vs_1t is not None for r in self.records)
        header = (
            f"{'Workload':<24} {'Backend':<7} {'Thr':>3} {'N':>5} {'Feas%':>6} "
            f"{'Warmup(s)':>9} {'Mean±Std(s)':>15} {'Eval/s':>8} {'Wall(ms)':>9} {'Core(ms)':>9}"
        )
        if has_scaling:
            header += f" {'Spdup':>6} {'Eff%':>6}"
        lines.append(header)
        lines.append("-" * len(header))

        for r in self.records:
            mean_std = f"{r.wall_mean_s:.3f}±{r.wall_std_s:.3f}"
            row = (
                f"{r.workload:<24} {r.backend:<7} {r.n_threads:>3d} {r.n_points:>5d} {r.feasible_pct:>5.1f}% "
                f"{r.jit_warmup_s:>9.3f} {mean_std:>15} {r.throughput_evals_per_s:>8.1f} "
                f"{r.ms_per_eval_wall:>9.2f} {r.ms_per_eval_core:>9.2f}"
            )
            if has_scaling:
                sp = f"{r.speedup_vs_1t:.2f}x" if r.speedup_vs_1t is not None else "-"
                ef = f"{r.parallel_efficiency * 100:.1f}%" if r.parallel_efficiency is not None else "-"
                row += f" {sp:>6} {ef:>6}"
            lines.append(row)

        profiled = [r for r in self.records if r.single_p50_ms is not None]
        if profiled:
            lines.append("")
            lines.append("Per-Evaluation 1-Thread Latency Distribution (ms):")
            p_header = (
                f"{'Workload':<24} {'Backend':<7} {'p50(ms)':>9} {'p90(ms)':>9} "
                f"{'p99(ms)':>9} {'FeasMean':>10} {'InfeasMean':>11}"
            )
            lines.append(p_header)
            lines.append("-" * len(p_header))
            seen = set()
            for r in profiled:
                key = (r.workload, r.backend)
                if key in seen:
                    continue
                seen.add(key)
                f_ms = f"{r.single_feas_mean_ms:.2f}" if r.single_feas_mean_ms is not None else "n/a"
                i_ms = f"{r.single_infeas_mean_ms:.2f}" if r.single_infeas_mean_ms is not None else "n/a"
                lines.append(
                    f"{r.workload:<24} {r.backend:<7} {r.single_p50_ms:>9.2f} {r.single_p90_ms:>9.2f} "
                    f"{r.single_p99_ms:>9.2f} {f_ms:>10} {i_ms:>11}"
                )

        lines.append("=" * 108)
        return "\n".join(lines)

    def save(self, output_dir: str, prefix: str = "benchmark") -> Dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, f"{prefix}_results.csv")
        json_path = os.path.join(output_dir, f"{prefix}_report.json")

        self.to_dataframe().to_csv(csv_path, index=False)

        payload = {
            "environment": self.environment,
            "scenario_info": self.scenario_info,
            "records": [asdict(r) for r in self.records],
        }
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)

        return {"csv": csv_path, "json": json_path}


def _collect_environment() -> Dict[str, Any]:
    numba_version = "disabled"
    numba_max_threads = 1
    numba_layer = os.environ.get("NUMBA_THREADING_LAYER", "default")

    if JIT_ENABLED:
        import numba

        numba_version = numba.__version__
        numba_max_threads = int(numba.config.NUMBA_NUM_THREADS)

    git_commit = None
    git_branch = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "numba_version": numba_version,
        "numba_max_threads": numba_max_threads,
        "numba_threading_layer": numba_layer,
        "cpu_count": os.cpu_count(),
        "default_num_threads": int(NUM_THREADS),
        "jit_enabled": bool(JIT_ENABLED),
        "bitdepth": int(BITDEPTH),
        "fastmath": bool(FASTMATH),
        "boundscheck": bool(BOUNDSCHECK),
        "git_branch": git_branch,
        "git_commit": git_commit,
    }


def _collect_scenario_info(scenario, data_load_s: Optional[float] = None) -> Dict[str, Any]:
    return {
        "name": scenario.name,
        "type": scenario.config.type,
        "default_backend": scenario.config.backend,
        "parameterisation": scenario.config.parameterisation,
        "balancing_type": scenario.config.balancing_type,
        "n_intervals": int(scenario.static.intervals_count),
        "resolution_hr": float(scenario.static.resolution),
        "n_nodes": int(len(scenario.network.nodes)),
        "ndim": int(len(scenario.lower_bounds)),
        "limit_timesteps": scenario.config.limit_timesteps,
        "interval_aggregation": int(scenario.config.interval_aggregation),
        "data_load_s": data_load_s,
    }


def build_workloads(scenario, config: BenchmarkConfig) -> List[BenchmarkWorkload]:
    """Builds all requested ``BenchmarkWorkload`` objects according to ``config``."""
    workloads: List[BenchmarkWorkload] = []

    for spec in config.workloads:
        key = spec.strip().lower()
        if key == "latest_population":
            workloads.append(
                load_latest_population(
                    scenario=scenario,
                    model_folder=config.model_folder,
                    batch_size=config.batch_size,
                    feasibility_filter=config.feasibility_filter,
                    seed=config.seed,
                )
            )
        elif key == "population_history":
            workloads.extend(
                load_population_history_stages(
                    scenario=scenario,
                    model_folder=config.model_folder,
                    stages=config.history_stages,
                    batch_size=config.batch_size,
                    feasibility_filter=config.feasibility_filter,
                    seed=config.seed,
                )
            )
        elif key == "x0":
            workloads.append(
                build_x0_workload(
                    scenario=scenario,
                    batch_size=config.batch_size,
                    perturb_sigma=0.0,
                    seed=config.seed,
                )
            )
        elif key == "x0_perturbed":
            workloads.append(
                build_x0_workload(
                    scenario=scenario,
                    batch_size=config.batch_size,
                    perturb_sigma=config.perturb_sigma,
                    seed=config.seed,
                )
            )
        elif key == "random":
            workloads.append(
                build_random_workload(
                    scenario=scenario,
                    batch_size=config.batch_size,
                    seed=config.seed,
                )
            )
        elif key == "optimum":
            workloads.append(
                load_optimum_workload(
                    scenario=scenario,
                    model_folder=config.model_folder,
                    batch_size=config.batch_size,
                )
            )
        else:
            raise ValueError(
                f"Unknown workload '{spec}'. Expected one of: "
                "'latest_population', 'population_history', 'x0', 'x0_perturbed', 'random', 'optimum'."
            )

    return workloads


def _resolve_thread_counts(requested: Optional[Sequence[int]]) -> List[int]:
    if not JIT_ENABLED:
        return [1]

    import numba

    max_threads = int(numba.config.NUMBA_NUM_THREADS)
    if requested is None:
        return [min(int(NUM_THREADS), max_threads)]

    resolved: List[int] = []
    for t in requested:
        t_int = int(t)
        if t_int < 1:
            raise ValueError(f"Thread count must be >= 1, got {t_int}.")
        if t_int > max_threads:
            print(
                f"[Benchmark] Requested {t_int} threads exceeds NUMBA_NUM_THREADS={max_threads}; "
                f"clamping to {max_threads}."
            )
            t_int = max_threads
        if t_int not in resolved:
            resolved.append(t_int)
    return resolved


def _ensure_pool_capacity(pool, min_size: int, x0: np.ndarray, static_tensor) -> None:
    from firm_ce.tensor.solution import SolutionTensor

    x0_cast = np.asarray(x0, dtype=npfloat)
    while len(pool) < min_size:
        pool.append(SolutionTensor(x0_cast, static_tensor))


def _build_batch_evaluator(
    scenario,
    backend: str,
    max_points: int,
    max_threads: int,
    save_details: Optional[bool],
    mga_space_basis: Optional[str],
) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Constructs a callable ``eval_batch(xs) -> (lcoe, penalties)`` exercising the exact
    production Numba parallel wrapper for ``backend``, with safely sized ``details`` and
    tensor ``pool`` buffers.
    """
    backend = backend.lower()
    if backend == "tensor" and not hasattr(scenario, "staticTensor"):
        scenario.construct_tensors()

    opt_type = scenario.config.type.lower()

    if opt_type == "single_time":
        if backend == "scalar":
            from firm_ce.scalar.wrappers import parallel_wrapper

            args = (
                scenario.static,
                scenario.fleet,
                scenario.network,
                scenario.config.balancing_type,
                scenario.config.fixed_costs_threshold,
            )

            def _eval_st_scalar(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                xs_t = np.ascontiguousarray(xs.T, dtype=npfloat)
                res = parallel_wrapper(xs_t, *args)
                return res[1], res[2]

            return _eval_st_scalar

        elif backend == "tensor":
            from firm_ce.tensor.wrappers import create_solution_pool, mga_tensor_wrapper

            pool = create_solution_pool(scenario.x0, scenario.staticTensor)
            _ensure_pool_capacity(pool, max_threads, scenario.x0, scenario.staticTensor)

            def _eval_st_tensor(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                return mga_tensor_wrapper(xs, scenario.staticTensor, pool)

            return _eval_st_tensor

        raise ValueError(f"Unknown backend '{backend}'. Expected 'tensor' or 'scalar'.")

    # MHMGA mode: route through production objective_factory with a safely sized details buffer.
    bench_cfg = copy.copy(scenario.config)
    bench_cfg.backend = backend
    if save_details is not None:
        bench_cfg.save_details = bool(save_details)
    if mga_space_basis is not None:
        bench_cfg.mga_space_basis = mga_space_basis.lower()

    # Temporarily ensure scenario.details_length matches the target backend if details are saved.
    orig_details_len = scenario.details_length
    try:
        if getattr(bench_cfg, "save_details", False):
            _, target_details_len = assign_unit_type_idx(scenario.fleet, scenario.network, backend)
            scenario.details_length = target_details_len
        bundle = build_objective_bundle(scenario, bench_cfg)
    finally:
        scenario.details_length = orig_details_len

    fargs = list(bundle.fargs)

    # Ensure tensor solution pool can serve max_threads without out-of-bounds indexing.
    if backend == "tensor":
        pool = fargs[1]
        _ensure_pool_capacity(pool, max_threads, scenario.x0, scenario.staticTensor)

    # Ensure details buffer (when save_details=True) has shape (1, max_points, details_length)
    # so `j // pop_size == 0` and `j % pop_size == j` is always in bounds for arbitrary batch sizes.
    if getattr(bench_cfg, "save_details", False) and bundle.details is not None:
        safe_details = np.empty((1, max(1, max_points), bundle.details.shape[-1]), dtype=npfloat)
        fargs[-1] = safe_details

    fargs_tuple = tuple(fargs)
    func = bundle.func

    def _eval_mga(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        out = func(xs, *fargs_tuple)
        return out[0], out[1]

    return _eval_mga


def _profile_single_evaluations(
    eval_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    xs: np.ndarray,
    sample_size: int,
    seed: int,
) -> Dict[str, Optional[float]]:
    """Times individual evaluations sequentially on 1 thread to expose tail latency & early-exit gap."""
    n = xs.shape[0]
    if n > sample_size:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=sample_size, replace=False)
        sample = np.ascontiguousarray(xs[idx], dtype=npfloat)
    else:
        sample = np.ascontiguousarray(xs, dtype=npfloat)

    prev_threads = None
    if JIT_ENABLED:
        import numba

        prev_threads = numba.get_num_threads()
        numba.set_num_threads(1)

    times_ms: List[float] = []
    feas_ms: List[float] = []
    infeas_ms: List[float] = []

    try:
        # Warmup 1-row shape in case thread-count or shape specialisation occurs
        eval_fn(sample[0:1])

        for i in range(sample.shape[0]):
            xi = sample[i : i + 1]
            t0 = time.perf_counter()
            _, penalties = eval_fn(xi)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            if float(penalties[0]) <= float(TOLERANCE):
                feas_ms.append(dt_ms)
            else:
                infeas_ms.append(dt_ms)
    finally:
        if prev_threads is not None:
            import numba

            numba.set_num_threads(prev_threads)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "single_p50_ms": float(np.percentile(arr, 50)),
        "single_p90_ms": float(np.percentile(arr, 90)),
        "single_p99_ms": float(np.percentile(arr, 99)),
        "single_feas_mean_ms": float(np.mean(feas_ms)) if feas_ms else None,
        "single_infeas_mean_ms": float(np.mean(infeas_ms)) if infeas_ms else None,
    }


def run_benchmark(
    scenario,
    config: Optional[BenchmarkConfig] = None,
    workloads: Optional[Sequence[BenchmarkWorkload]] = None,
    data_load_s: Optional[float] = None,
) -> BenchmarkReport:
    """
    Runs the FIRM_CE speed benchmark on ``scenario``.

    Separates JIT warmup from steady-state parallel batch evaluation, sweeps across
    requested workloads, backends, and thread counts, and returns a ``BenchmarkReport``.
    """
    cfg = config or BenchmarkConfig()

    if not scenario.data_status:
        t_load = time.perf_counter()
        scenario.load_datafiles()
        data_load_s = time.perf_counter() - t_load

    if workloads is None:
        workloads = build_workloads(scenario, cfg)

    if not workloads:
        raise ValueError("No workloads to benchmark.")

    backends = tuple(b.lower() for b in (cfg.backends or (scenario.config.backend,)))
    thread_counts = _resolve_thread_counts(cfg.thread_counts)
    max_points = max(w.n_points for w in workloads)
    max_threads = max(thread_counts)

    env = _collect_environment()
    sc_info = _collect_scenario_info(scenario, data_load_s=data_load_s)
    records: List[BenchmarkRecord] = []

    orig_threads = None
    if JIT_ENABLED:
        import numba

        orig_threads = numba.get_num_threads()

    try:
        for backend in backends:
            eval_fn = _build_batch_evaluator(
                scenario=scenario,
                backend=backend,
                max_points=max_points,
                max_threads=max_threads,
                save_details=cfg.save_details,
                mga_space_basis=cfg.mga_space_basis,
            )

            # One-time JIT compilation warmup for this backend using the first workload
            jit_done = False

            for wl in workloads:
                xs = np.ascontiguousarray(wl.xs, dtype=npfloat)
                profile_stats: Dict[str, Optional[float]] = {}

                for n_thr in thread_counts:
                    if JIT_ENABLED:
                        import numba

                        numba.set_num_threads(n_thr)

                    # Warmup (first run on a backend also absorbs Numba JIT compilation)
                    warmup_times: List[float] = []
                    last_penalties = None
                    n_warm = max(1, cfg.n_warmup) if not jit_done else cfg.n_warmup
                    for _ in range(n_warm):
                        t0 = time.perf_counter()
                        _, last_penalties = eval_fn(xs)
                        warmup_times.append(time.perf_counter() - t0)
                    jit_done = True
                    warmup_s = warmup_times[0] if warmup_times else 0.0

                    # Timed steady-state repeats
                    gc.collect()
                    repeat_times: List[float] = []
                    for _ in range(max(1, cfg.n_repeats)):
                        t0 = time.perf_counter()
                        _, last_penalties = eval_fn(xs)
                        repeat_times.append(time.perf_counter() - t0)

                    penalties_arr = np.asarray(last_penalties, dtype=np.float64)
                    n_feasible = int(np.sum(penalties_arr <= float(TOLERANCE)))
                    n_infeasible = wl.n_points - n_feasible
                    feasible_pct = 100.0 * n_feasible / wl.n_points

                    times_arr = np.asarray(repeat_times, dtype=np.float64)
                    wall_mean = float(np.mean(times_arr))
                    wall_std = float(np.std(times_arr, ddof=1)) if len(times_arr) > 1 else 0.0
                    wall_min = float(np.min(times_arr))
                    wall_med = float(np.median(times_arr))
                    wall_max = float(np.max(times_arr))

                    throughput = wl.n_points / wall_mean if wall_mean > 0.0 else float("inf")
                    ms_wall = (wall_mean * 1000.0) / wl.n_points
                    ms_core = ms_wall * n_thr

                    if cfg.profile_per_eval and not profile_stats:
                        profile_stats = _profile_single_evaluations(
                            eval_fn=eval_fn,
                            xs=xs,
                            sample_size=cfg.profile_sample_size,
                            seed=cfg.seed,
                        )

                    rec = BenchmarkRecord(
                        workload=wl.name,
                        source=wl.source,
                        backend=backend,
                        n_threads=n_thr,
                        n_points=wl.n_points,
                        n_feasible=n_feasible,
                        n_infeasible=n_infeasible,
                        feasible_pct=feasible_pct,
                        jit_warmup_s=warmup_s,
                        wall_mean_s=wall_mean,
                        wall_std_s=wall_std,
                        wall_min_s=wall_min,
                        wall_median_s=wall_med,
                        wall_max_s=wall_max,
                        throughput_evals_per_s=throughput,
                        ms_per_eval_wall=ms_wall,
                        ms_per_eval_core=ms_core,
                        single_p50_ms=profile_stats.get("single_p50_ms"),
                        single_p90_ms=profile_stats.get("single_p90_ms"),
                        single_p99_ms=profile_stats.get("single_p99_ms"),
                        single_feas_mean_ms=profile_stats.get("single_feas_mean_ms"),
                        single_infeas_mean_ms=profile_stats.get("single_infeas_mean_ms"),
                        repeat_times_s=repeat_times,
                    )
                    records.append(rec)

                    if cfg.verbose:
                        print(
                            f"[Benchmark] {wl.name} | {backend} | {n_thr}T | N={wl.n_points} "
                            f"(feas {feasible_pct:.1f}%) -> {wall_mean:.3f}±{wall_std:.3f}s "
                            f"({throughput:.1f} eval/s, {ms_wall:.2f} ms/eval)"
                        )
    finally:
        if orig_threads is not None:
            import numba

            numba.set_num_threads(orig_threads)

    # Populate strong-scaling speedup & parallel efficiency whenever a 1-thread baseline exists.
    baseline_1t: Dict[Tuple[str, str], float] = {
        (r.workload, r.backend): r.wall_mean_s for r in records if r.n_threads == 1
    }
    for r in records:
        t1 = baseline_1t.get((r.workload, r.backend))
        if t1 is not None and r.wall_mean_s > 0.0:
            r.speedup_vs_1t = t1 / r.wall_mean_s
            r.parallel_efficiency = r.speedup_vs_1t / r.n_threads

    report = BenchmarkReport(environment=env, scenario_info=sc_info, records=records)
    if cfg.output_dir:
        written = report.save(cfg.output_dir)
        if cfg.verbose:
            print(f"[Benchmark] Saved results to {written['csv']} and {written['json']}")

    return report
