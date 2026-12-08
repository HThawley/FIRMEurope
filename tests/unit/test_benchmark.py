import csv
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from firm_ce.benchmark import (
    BenchmarkConfig,
    build_random_workload,
    build_workloads,
    build_x0_workload,
    load_latest_population,
    load_optimum_workload,
    load_population_history_stages,
    resolve_results_solution_dir,
    run_benchmark,
)
import firm_ce.benchmark.runner as runner_mod
from firm_ce.common.typing import npfloat


def _make_dummy_scenario(ndim: int = 5, name: str = "test_scen"):
    lb = np.zeros(ndim, dtype=npfloat)
    ub = np.full(ndim, 10.0, dtype=npfloat)
    x0 = np.full(ndim, 5.0, dtype=npfloat)
    return SimpleNamespace(
        name=name,
        solution_dir=os.path.join("results", "dummy_run", f"{name}_full"),
        lower_bounds=lb,
        upper_bounds=ub,
        x0=x0,
    )


def test_x0_and_perturbed_and_random_workloads():
    scen = _make_dummy_scenario(ndim=6)

    wl_x0 = build_x0_workload(scen, batch_size=16, perturb_sigma=0.0)
    assert wl_x0.xs.shape == (16, 6)
    assert np.allclose(wl_x0.xs, scen.x0)

    wl_pert = build_x0_workload(scen, batch_size=16, perturb_sigma=0.1, seed=123)
    assert wl_pert.xs.shape == (16, 6)
    assert np.allclose(wl_pert.xs[0], scen.x0)
    assert not np.allclose(wl_pert.xs[1:], scen.x0)
    assert np.all(wl_pert.xs >= scen.lower_bounds)
    assert np.all(wl_pert.xs <= scen.upper_bounds)

    wl_rand = build_random_workload(scen, batch_size=20, seed=7)
    assert wl_rand.xs.shape == (20, 6)
    assert np.all(wl_rand.xs >= scen.lower_bounds)
    assert np.all(wl_rand.xs <= scen.upper_bounds)


def test_latest_population_and_history_and_optimum(tmp_path):
    ndim = 4
    scen = _make_dummy_scenario(ndim=ndim, name="demo")
    model_dir = tmp_path / "firmeur_demo_20260101_000000"
    sol_dir = model_dir / "demo_full"
    sol_dir.mkdir(parents=True)

    # Create synthetic MHMGA latest_population.npy: [obj, viol, fit, x0..x3]
    # 6 feasible (viol=0), 4 infeasible (viol>0)
    rng = np.random.default_rng(0)
    xs = rng.uniform(0.0, 10.0, size=(10, ndim)).astype(npfloat)
    objs = rng.uniform(50.0, 100.0, size=(10, 1)).astype(npfloat)
    viols = np.array([[0.0]] * 6 + [[5.0]] * 4, dtype=npfloat)
    fits = np.ones((10, 1), dtype=npfloat)
    pop_block = np.hstack([objs, viols, fits, xs]).astype(npfloat)
    np.save(sol_dir / "latest_population.npy", pop_block)

    # Create 3-generation population.bin
    with open(sol_dir / "population.bin", "wb") as f:
        for gen in range(3):
            gen_block = pop_block.copy()
            gen_block[:, 3:] = np.clip(gen_block[:, 3:] + gen, 0.0, 10.0)
            gen_block.tofile(f)

    # Create current_optimum.csv
    with open(sol_dir / "current_optimum.csv", "w", newline="") as f:
        csv.writer(f).writerow([55.0, 0.0, 1.0, 2.0, 3.0, 4.0])

    resolved = resolve_results_solution_dir(scen, str(model_dir))
    assert resolved == str(sol_dir)

    wl_all = load_latest_population(scen, str(model_dir))
    assert wl_all.xs.shape == (10, ndim)
    assert np.allclose(wl_all.xs, xs)

    wl_feas = load_latest_population(scen, str(model_dir), feasibility_filter="feasible")
    assert wl_feas.xs.shape == (6, ndim)

    wl_infeas = load_latest_population(scen, str(model_dir), feasibility_filter="infeasible", batch_size=12)
    assert wl_infeas.xs.shape == (12, ndim)

    hist_wls = load_population_history_stages(scen, str(model_dir), stages=(0.0, 0.5, 1.0))
    assert len(hist_wls) == 3
    assert [w.name for w in hist_wls] == ["history@0%", "history@50%", "history@100%"]
    assert all(w.xs.shape == (10, ndim) for w in hist_wls)

    wl_opt = load_optimum_workload(scen, str(model_dir), batch_size=8)
    assert wl_opt.xs.shape == (8, ndim)
    assert np.allclose(wl_opt.xs[0], [1.0, 2.0, 3.0, 4.0])

    cfg = BenchmarkConfig(
        workloads=("latest_population", "population_history", "x0", "random", "optimum"),
        model_folder=str(model_dir),
        batch_size=8,
    )
    all_wls = build_workloads(scen, cfg)
    assert len(all_wls) == 7  # 1 + 3 + 1 + 1 + 1


def test_run_benchmark_end_to_end_mocked(tmp_path, monkeypatch):
    ndim = 5
    scenario = SimpleNamespace(
        name="mock_scen",
        data_status=True,
        solution_dir=str(tmp_path / "mock_scen_full"),
        lower_bounds=np.zeros(ndim, dtype=npfloat),
        upper_bounds=np.full(ndim, 10.0, dtype=npfloat),
        x0=np.full(ndim, 5.0, dtype=npfloat),
        static=SimpleNamespace(intervals_count=8760, resolution=1.0),
        network=SimpleNamespace(nodes={"N0": None, "N1": None}),
        config=SimpleNamespace(
            type="mhmga",
            backend="tensor",
            parameterisation="relative",
            balancing_type="full",
            limit_timesteps=None,
            interval_aggregation=1,
            save_details=False,
            mga_space_basis="energy",
        ),
    )

    def _fake_builder(scenario, backend, max_points, max_threads, save_details, mga_space_basis):
        def _eval(xs):
            n = xs.shape[0]
            lcoe = np.sum(xs, axis=1).astype(npfloat)
            # Mark half feasible, half infeasible based on x[:, 0]
            penalties = np.where(xs[:, 0] >= 5.0, 0.0, 1.5).astype(npfloat)
            return lcoe, penalties

        return _eval

    monkeypatch.setattr(runner_mod, "_build_batch_evaluator", _fake_builder)

    out_dir = tmp_path / "bench_out"
    cfg = BenchmarkConfig(
        workloads=("x0", "random"),
        backends=("tensor", "scalar"),
        thread_counts=(1, 2),
        batch_size=8,
        n_warmup=1,
        n_repeats=2,
        profile_per_eval=True,
        profile_sample_size=4,
        output_dir=str(out_dir),
        verbose=False,
    )

    report = run_benchmark(scenario, cfg)
    assert len(report.records) == 8  # 2 backends x 2 workloads x 2 thread counts
    df = report.to_dataframe()
    assert len(df) == 8
    assert "throughput_evals_per_s" in df.columns
    assert "speedup_vs_1t" in df.columns

    table_str = report.format_table()
    assert "FIRM_CE Benchmark" in table_str
    assert "Per-Evaluation 1-Thread Latency Distribution" in table_str

    assert (out_dir / "benchmark_results.csv").exists()
    assert (out_dir / "benchmark_report.json").exists()
    with open(out_dir / "benchmark_report.json") as f:
        payload = json.load(f)
    assert len(payload["records"]) == 8
