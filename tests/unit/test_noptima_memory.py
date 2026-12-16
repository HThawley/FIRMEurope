from types import SimpleNamespace

import numpy as np
import pytest

import firm_ce.analysis.cost_uncertainty as cu_mod
import firm_ce.analysis.mga4all as mga4all_mod
import firm_ce.analysis.solution_summary as summary_mod
import firm_ce.analysis.statistics as stats_mod
from firm_ce.analysis.accessor import Accessor
from firm_ce.analysis.behaviour_calc import _validate_solution_object
from firm_ce.analysis.solution_summary import (
    SolutionSummary,
    summarize_scalar_solution,
    summarize_tensor_solution,
)
from firm_ce.analysis.validate import Validation, ValidationTensor
from firm_ce.common.typing import npfloat
from firm_ce.system.scenario import Scenario
from firm_ce.tensor.solution import EvaluateTensor
import firm_ce.tensor.solution as tensor_sol_mod
import firm_ce.tensor.to_scalar as to_scalar_mod
from firm_ce.viz.display import Display
from tests.unit.conftest import build_test_solution


class _DummyScenario:
    _resolve_output_mode = Scenario._resolve_output_mode
    build_and_evaluate_solution = Scenario.build_and_evaluate_solution
    build_and_evaluate_noptima = Scenario.build_and_evaluate_noptima
    build_and_evaluate_solutions = Scenario.build_and_evaluate_solutions

    def __init__(self, tmp_path, backend="tensor", opt_type="mhmga"):
        self.name = "demo"
        self.data_status = True
        self.results_dir = str(tmp_path)
        self.solution_dir = str(tmp_path / "demo_full")
        self.staticTensor = "DUMMY_STATIC_TENSOR"
        self.config = SimpleNamespace(backend=backend, balancing_type="full", type=opt_type)
        self.noptima = None
        self.noptimaTensors = None
        self.solution = None
        self.solutionTensor = None


def test_build_and_evaluate_solutions_and_output_modes(tmp_path, monkeypatch):
    scen = _DummyScenario(tmp_path, backend="tensor", opt_type="mhmga")
    chunk_sizes_seen = []

    def _fake_build_eval(xs_chunk, static_tensor):
        chunk_sizes_seen.append(len(xs_chunk))
        return {
            j: SimpleNamespace(x=xs_chunk[j].copy(), evaluated=True, lcoe=float(j + 1), penalties=0.0)
            for j in range(len(xs_chunk))
        }

    monkeypatch.setattr(tensor_sol_mod, "build_eval_and_return_solutions", _fake_build_eval)
    monkeypatch.setattr(
        to_scalar_mod,
        "map_tensor_to_scalar",
        lambda s, sol_t: SimpleNamespace(x=sol_t.x.copy(), lcoe=sol_t.lcoe, evaluated=True),
    )
    monkeypatch.setattr(
        summary_mod,
        "summarize_tensor_solution",
        lambda s, sol_t: SimpleNamespace(is_summary=True, x=sol_t.x.copy(), lcoe=sol_t.lcoe, evaluated=True),
    )

    xs = np.array(
        [
            [1.0, 2.0],
            [1.0, 2.0],  # duplicate of xs[0]
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ],
        dtype=npfloat,
    )

    # 1. Default output="auto" on MHMGA + skip_duplicates=True -> summarizes all 4 unique, retains only idx-0 tensor
    sols, tensors = scen.build_and_evaluate_solutions(xs, skip_duplicates=True)
    assert tensors is None
    assert len(sols) == 4
    assert all(getattr(s, "is_summary", False) for s in sols)
    assert scen.noptima is sols
    assert scen.noptimaTensors is None
    assert scen.solution is None
    assert scen.solutionTensor is not None
    assert np.array_equal(scen.solutionTensor.x, xs[0])

    # 2. Explicit output="tensor" -> keeps tensor noptima only
    sols, tensors = scen.build_and_evaluate_solutions(xs, output="tensor", skip_duplicates=True)
    assert sols is None
    assert len(tensors) == 4
    assert scen.noptima is None
    assert scen.noptimaTensors is tensors
    assert scen.solution is None
    assert scen.solutionTensor is tensors[0]

    # 3. Explicit output="scalar" with chunk_size=2 -> chunks [2, 2, 1], tensors discarded
    chunk_sizes_seen.clear()
    sols, tensors = scen.build_and_evaluate_noptima(xs, retain=True, output="scalar", chunk_size=2)
    assert chunk_sizes_seen == [2, 2, 1]
    assert tensors is None
    assert len(sols) == 5
    assert scen.noptima is sols
    assert scen.noptimaTensors is None
    assert scen.solution is sols[0]
    assert scen.solutionTensor is None

    # 4. single_time routing with output="auto" on tensor backend -> keeps solutionTensor only
    scen_st = _DummyScenario(tmp_path, backend="tensor", opt_type="single_time")
    monkeypatch.setattr(
        tensor_sol_mod,
        "SolutionTensor",
        lambda x, st: SimpleNamespace(x=x.copy(), evaluated=False, lcoe=42.0, penalties=0.0),
    )
    monkeypatch.setattr(tensor_sol_mod, "EvaluateTensor", lambda sol_t: setattr(sol_t, "evaluated", True))
    sol, sol_t = scen_st.build_and_evaluate_solutions(xs[0])
    assert sol is None
    assert sol_t is not None and sol_t.evaluated is True
    assert scen_st.solution is None
    assert scen_st.solutionTensor is sol_t

    # 5. single_time routing with explicit output="summary" -> keeps SolutionSummary only
    sol, sol_t = scen_st.build_and_evaluate_solutions(xs[0], output="summary")
    assert getattr(sol, "is_summary", False) is True
    assert sol_t is None
    assert scen_st.solution is sol
    assert scen_st.solutionTensor is None

    # 6. invalid output or chunk_size raises
    with pytest.raises(ValueError, match="Unknown output"):
        scen.build_and_evaluate_noptima(xs, output="both")
    with pytest.raises(ValueError, match="chunk_size"):
        scen.build_and_evaluate_noptima(xs, chunk_size=0)


def test_validation_tensor_preps_already_evaluated_unprepped_solution(tmp_path):
    sol_t = build_test_solution(intervals=4, nodes=2)
    sol_t.static.mean_annual_demand_mwh = 1.0
    EvaluateTensor(sol_t)
    assert sol_t.evaluated is True
    # Before ValidationTensor, postprocessing traces are unallocated (0, 0)
    assert sol_t.operations.P_pfix.shape == (0, 0)

    dummy_scen = SimpleNamespace(
        Nodel=["N0", "N1"],
        config=SimpleNamespace(parameterisation="absolute"),
        lower_bounds_abs=np.zeros_like(sol_t.x),
        upper_bounds_abs=np.full_like(sol_t.x, 100.0),
    )
    vt = ValidationTensor(sol_t, str(tmp_path), dummy_scen)
    assert sol_t.operations.P_pfix.shape == (4, 2)
    assert sol_t.operations.P_nuke.shape == (4, 2)
    vt.check_dispatch_limits()


def test_statistics_falls_back_and_reuses_matching_scalar_solution(tmp_path, monkeypatch):
    x = np.array([1.0, 2.0], dtype=npfloat)
    tensor_sol = SimpleNamespace(x=x.copy(), evaluated=True)
    scalar_sol = SimpleNamespace(
        x=x.copy(),
        static=SimpleNamespace(intervals_count=10),
        evaluated=True,
    )
    map_calls = []

    def _fake_map(s, sol):
        map_calls.append(sol)
        return scalar_sol

    monkeypatch.setattr(stats_mod, "map_tensor_to_scalar", _fake_map)
    monkeypatch.setattr(stats_mod, "Accessor", lambda sol, units: SimpleNamespace(sol=sol))

    # Case 1: scenario.solution is None, scenario.solutionTensor is set -> converts once
    scen1 = SimpleNamespace(
        name="demo",
        results_dir=str(tmp_path),
        config=SimpleNamespace(balancing_type="full"),
        solution=None,
        solutionTensor=tensor_sol,
    )
    st1 = stats_mod.Statistics(scen1)
    assert st1.solution is scalar_sol
    assert st1.solutionTensor is tensor_sol
    assert len(map_calls) == 1

    # Case 2: Statistics(scen2, solutionTensor=tensor_sol) when scen2.solution already matches -> zero redundant conversion
    map_calls.clear()
    scen2 = SimpleNamespace(
        name="demo",
        results_dir=str(tmp_path),
        config=SimpleNamespace(balancing_type="full"),
        solution=scalar_sol,
        solutionTensor=tensor_sol,
    )
    st2 = stats_mod.Statistics(scen2, solutionTensor=tensor_sol)
    assert st2.solution is scalar_sol
    assert len(map_calls) == 0


def test_mga4all_exporter_lazy_coercion_with_tensor_noptima(monkeypatch):
    tensors = [
        SimpleNamespace(x=np.array([float(i)], dtype=npfloat), evaluated=True)
        for i in range(3)
    ]
    scen = SimpleNamespace(
        data_status=True,
        static=SimpleNamespace(
            resolution=1.0,
            intervals_count=24,
            start_year=2025,
            start_month=1,
            first_year=2025,
            final_year=2025,
            year_count=1,
            year_first_t=np.array([0], dtype=int),
            year_of_interval=np.zeros(24, dtype=int),
        ),
        network=SimpleNamespace(major_lines={}, nodes={}),
        noptima=None,
        noptimaTensors=tensors,
    )

    coerced = []
    monkeypatch.setattr(
        mga4all_mod,
        "_coerce_scalar_solution",
        lambda scenario, sol: coerced.append(sol) or SimpleNamespace(x=sol.x),
    )

    exporter = mga4all_mod.MGA4AllExporter(scen)
    # __init__ must NOT eagerly convert any of the K SolutionTensors
    assert len(coerced) == 0
    assert len(exporter.solutions) == 3

    # Accessing one alternative converts only that single alternative
    _ = exporter._get_scalar_solution(1)
    assert coerced == [tensors[1]]


def test_display_caches_lightweight_summary_for_tensor_noptima(monkeypatch):
    t0 = SimpleNamespace(operations="dummy", evaluated=True, id_tag=0)
    t1 = SimpleNamespace(operations="dummy", evaluated=True, id_tag=1)
    scen = SimpleNamespace(
        network=SimpleNamespace(nodes={}),
        noptima=None,
        noptimaTensors=[t0, t1],
    )
    cfg = SimpleNamespace(type="mhmga")

    summarize_calls = []
    monkeypatch.setattr(Display, "_load_map_data", lambda self, path: None)
    monkeypatch.setattr(
        summary_mod,
        "summarize_tensor_solution",
        lambda s, sol_t: summarize_calls.append(sol_t.id_tag)
        or SimpleNamespace(
            is_summary=True,
            tag=sol_t.id_tag,
            evaluated=True,
            static=SimpleNamespace(resolution=1.0),
        ),
    )

    disp = Display(scen, cfg)
    assert disp.noptima == [t0, t1]

    s0_first = disp._resolve_solution(0)
    acc0_first = disp._get_accessor(s0_first)
    s0_second = disp._resolve_solution(0)
    acc0_second = disp._get_accessor(s0_second)

    # Summarized once into a ~30 KB summary and cached for subsequent plot calls
    assert summarize_calls == [0]
    assert s0_first is s0_second
    assert acc0_first is acc0_second
    assert len(disp._accessor_cache) == 1


def test_run_monte_carlo_streams_from_scalar_noptima(tmp_path, monkeypatch):
    xs = [np.array([1.0, 2.0], dtype=npfloat), np.array([3.0, 4.0], dtype=npfloat)]
    scen = SimpleNamespace(
        solution_dir=str(tmp_path),
        staticTensor=SimpleNamespace(mean_annual_demand_mwh=100.0),
        noptimaTensors=None,
        noptima=[SimpleNamespace(x=x) for x in xs],
    )

    created_pools = []
    reset_calls = []

    class _FakeSolTensor:
        def __init__(self, x, static):
            self.x = x
            self.static = static
            created_pools.append(self)

    def _fake_reset(sol_t, x):
        reset_calls.append(x)
        sol_t.x = x

    def _fake_eval(sol_t):
        sol_t.lcoe = float(np.sum(sol_t.x))
        sol_t.feasible = True

    monkeypatch.setattr(tensor_sol_mod, "SolutionTensor", _FakeSolTensor)
    monkeypatch.setattr(tensor_sol_mod, "ResetSolution", _fake_reset)
    monkeypatch.setattr(tensor_sol_mod, "EvaluateTensor", _fake_eval)
    monkeypatch.setattr(
        cu_mod,
        "_summarise",
        lambda sol_t: {"lcoe": sol_t.lcoe, "feasible": sol_t.feasible, "total": sol_t.lcoe * 100.0},
    )
    monkeypatch.setattr(
        cu_mod,
        "build_component_matrix",
        lambda summaries, static, cfg: (
            np.array([[s["total"]] for s in summaries], dtype=np.float64),
            np.array([0], dtype=np.int64),
            ["total"],
        ),
    )

    df = cu_mod.run_monte_carlo(scen, cfg=cu_mod.MCConfig(n_samples=20, chunk_samples=10), plot=False)
    assert len(created_pools) == 1  # Only 1 pooled SolutionTensor allocated
    assert len(reset_calls) == 1  # First alternative skips redundant ResetSolution
    assert len(df) == 2
    assert sorted(df["baseline_lcoe"].tolist()) == pytest.approx([3.0, 7.0])


def test_run_monte_carlo_reuses_summary_mc_dict_without_resimulation(tmp_path, monkeypatch):
    s0 = SimpleNamespace(
        is_summary=True,
        x=np.array([1.0, 2.0], dtype=npfloat),
        mc_summary={"lcoe": 3.0, "feasible": True, "total": 300.0},
    )
    s1 = SimpleNamespace(
        is_summary=True,
        x=np.array([3.0, 4.0], dtype=npfloat),
        mc_summary={"lcoe": 7.0, "feasible": True, "total": 700.0},
    )
    scen = SimpleNamespace(
        solution_dir=str(tmp_path),
        staticTensor=SimpleNamespace(mean_annual_demand_mwh=100.0),
        noptimaTensors=None,
        noptima=[s0, s1],
    )

    def _fail_if_called(*args, **kwargs):
        raise AssertionError("Should not allocate SolutionTensor when SolutionSummary.mc_summary is present.")

    monkeypatch.setattr(tensor_sol_mod, "SolutionTensor", _fail_if_called)
    monkeypatch.setattr(
        cu_mod,
        "build_component_matrix",
        lambda summaries, static, cfg: (
            np.array([[s["total"]] for s in summaries], dtype=np.float64),
            np.array([0], dtype=np.int64),
            ["total"],
        ),
    )

    df = cu_mod.run_monte_carlo(scen, cfg=cu_mod.MCConfig(n_samples=20, chunk_samples=10), plot=False)
    assert len(df) == 2
    assert sorted(df["baseline_lcoe"].tolist()) == pytest.approx([3.0, 7.0])


def test_solution_summary_scalar_parity_and_lazy_materialization(tmp_path):
    res = npfloat(1.0)
    T = 4
    static = SimpleNamespace(resolution=res, intervals_count=T, year_count=1, mean_annual_demand_mwh=100.0)

    n0 = SimpleNamespace(
        id=0,
        order=0,
        name="N0",
        object_class="node",
        data_status=True,
        data=np.array([10.0, 12.0, 8.0, 10.0], dtype=npfloat),
        deficits=np.array([0.0, 0.5, 0.0, 0.0], dtype=npfloat),
        curtail=np.array([2.0, 0.0, 1.0, 0.0], dtype=npfloat),
        imports_exports=np.array([-3.0, 2.0, -1.0, 0.0], dtype=npfloat),
    )
    n1 = SimpleNamespace(
        id=1,
        order=1,
        name="N1",
        object_class="node",
        data_status=True,
        data=np.array([6.0, 8.0, 7.0, 9.0], dtype=npfloat),
        deficits=np.zeros(T, dtype=npfloat),
        curtail=np.zeros(T, dtype=npfloat),
        imports_exports=np.array([2.7, -2.0, 0.9, 0.0], dtype=npfloat),
    )

    minor_l0 = SimpleNamespace(
        id=10,
        order=0,
        name="ML0",
        object_class="line",
        major=False,
        efficiency=npfloat(1.0),
        capacity=npfloat(25.0),
        new_build=npfloat(5.0),
        initial_capacity=npfloat(20.0),
        min_build=npfloat(0.0),
        max_build=npfloat(50.0),
        node_start=n0,
        node_end=n0,
        flows=np.empty(0, dtype=npfloat),
        lt_costs=SimpleNamespace(annualised_build_p=10.0, annualised_build_e=0.0, fom=1.0, vom=0.0, fuel=0.0),
    )
    major_l0 = SimpleNamespace(
        id=20,
        order=0,
        name="L01",
        object_class="line",
        major=True,
        efficiency=npfloat(0.9),
        capacity=npfloat(10.0),
        new_build=npfloat(4.0),
        initial_capacity=npfloat(6.0),
        min_build=npfloat(0.0),
        max_build=npfloat(20.0),
        node_start=n0,
        node_end=n1,
        flows=np.array([3.0, -2.0, 1.0, 0.0], dtype=npfloat),
        lt_costs=SimpleNamespace(annualised_build_p=50.0, annualised_build_e=0.0, fom=5.0, vom=1.5, fuel=0.0),
    )

    fuel0 = SimpleNamespace(
        id=0,
        order=0,
        name="gas",
        object_class="fuel",
        remaining_energy=np.array([100.0, 95.0, 95.0, 92.0], dtype=npfloat),
    )

    gen_solar = SimpleNamespace(
        id=100,
        order=0,
        name="solar_N0",
        object_class="generator",
        unit_type="pv_fixed",
        is_flexible=False,
        is_baseload=False,
        capacity=npfloat(20.0),
        new_build=npfloat(15.0),
        initial_capacity=npfloat(5.0),
        min_build=npfloat(0.0),
        max_build=npfloat(50.0),
        data_status=True,
        data=np.array([0.6, 0.2, 0.5, 0.1], dtype=npfloat),
        node=n0,
        line=minor_l0,
        fuel=fuel0,
        lt_costs=SimpleNamespace(annualised_build_p=120.0, annualised_build_e=0.0, fom=12.0, vom=0.5, fuel=0.0),
    )
    gen_gas = SimpleNamespace(
        id=101,
        order=1,
        name="ocgt_N0",
        object_class="generator",
        unit_type="ocgt",
        is_flexible=True,
        is_baseload=False,
        capacity=npfloat(10.0),
        new_build=npfloat(10.0),
        initial_capacity=npfloat(0.0),
        min_build=npfloat(0.0),
        max_build=npfloat(30.0),
        dispatch_power=np.array([0.0, 5.0, 0.0, 3.0], dtype=npfloat),
        node=n0,
        line=minor_l0,
        fuel=fuel0,
        lt_costs=SimpleNamespace(annualised_build_p=80.0, annualised_build_e=0.0, fom=8.0, vom=2.0, fuel=25.0),
    )

    sto_hydro = SimpleNamespace(
        id=200,
        order=0,
        name="hydro_N0",
        object_class="storage",
        unit_type="hydro",
        inflows=True,
        data_status=True,
        data=np.array([4.0, 1.0, 3.0, 1.0], dtype=npfloat),
        initial_soc=npfloat(0.5),
        charge_efficiency=npfloat(0.9),
        discharge_efficiency=npfloat(0.8),
        power_capacity=npfloat(8.0),
        energy_capacity=npfloat(20.0),
        new_build_p=npfloat(2.0),
        new_build_e=npfloat(4.0),
        initial_power_capacity=npfloat(6.0),
        initial_energy_capacity=npfloat(16.0),
        min_build_p=npfloat(0.0),
        max_build_p=npfloat(10.0),
        min_build_e=npfloat(0.0),
        max_build_e=npfloat(20.0),
        duration=npfloat(0.0),
        dispatch_power=np.array([1.0, 2.0, -2.0, 1.0], dtype=npfloat),
        stored_energy=np.array([11.0, 9.5, 13.0, 12.75], dtype=npfloat),
        node=n0,
        line=minor_l0,
        lt_costs=SimpleNamespace(annualised_build_p=60.0, annualised_build_e=40.0, fom=6.0, vom=1.0, fuel=0.0),
    )

    fleet = SimpleNamespace(
        generators={0: gen_solar, 1: gen_gas},
        storages={0: sto_hydro},
        fuels={0: fuel0},
    )
    network = SimpleNamespace(
        nodes={0: n0, 1: n1},
        major_lines={0: major_l0},
        minor_lines={0: minor_l0},
    )

    x = np.array([15.0, 10.0, 2.0, 4.0], dtype=npfloat)
    full_sol = SimpleNamespace(
        x=x.copy(),
        evaluated=True,
        lcoe=65.5,
        penalties=0.0,
        annual_cost=6550.0,
        net_soc_delta_gwh=2.2,
        soc_cost_multiplier=0.99,
        static=static,
        fleet=fleet,
        network=network,
    )
    scenario = SimpleNamespace(
        name="demo",
        results_dir=str(tmp_path),
        config=SimpleNamespace(balancing_type="full"),
        static=static,
        fleet=fleet,
        network=network,
        solution=full_sol,
        solutionTensor=None,
    )

    summary = summarize_scalar_solution(scenario, full_sol)

    assert isinstance(summary, SolutionSummary)
    assert summary.lcoe == pytest.approx(full_sol.lcoe)
    assert summary.annual_cost == pytest.approx(full_sol.annual_cost)
    assert summary.penalties == pytest.approx(full_sol.penalties)

    acc_full = Accessor(full_sol, "GW")
    acc_sum = Accessor(summary, "GW")

    # 1. Exact parity on all 23 integrable system-level gross metrics
    system_metrics = [
        "power",
        "dispatch",
        "generation",
        "discharge",
        "charge",
        "charge_loss",
        "discharge_loss",
        "storage_loss",
        "inflow",
        "spillage",
        "demand",
        "deficit",
        "curtail",
        "net_flow",
        "import",
        "export",
        "nominal_curtailment",
        "expected_curtailment",
        "post_curtailment_power",
        "local_consumption",
        "transmission",
        "line_loss",
        "line_use",
    ]
    for metric in system_metrics:
        assert acc_sum.get_gross(metric, "system") == pytest.approx(
            acc_full.get_gross(metric, "system"), rel=1e-5, abs=1e-5
        ), f"Mismatch on system gross metric '{metric}'"

    # 2. Exact parity on per-asset capacities, costs, node aggregation, and MW scaling
    acc_full_mw = Accessor(full_sol, "MW")
    acc_sum_mw = Accessor(summary, "MW")
    for order, gen_sum in acc_sum.get_assets("generators").items():
        gen_full = acc_full.get_assets("generators")[order]
        assert acc_sum_mw.get_power_capacity(gen_sum) == pytest.approx(acc_full_mw.get_power_capacity(gen_full))
        assert acc_sum_mw.get_dispatch_gross(gen_sum) == pytest.approx(
            acc_full_mw.get_dispatch_gross(gen_full), rel=1e-5, abs=1e-3
        )
        assert acc_sum.get_all_costs(gen_sum) == pytest.approx(acc_full.get_all_costs(gen_full), rel=1e-5, abs=1e-5)

        # Raw dynamic trace access on AssetSummary raises clearly
        with pytest.raises(AttributeError, match="does not retain raw"):
            _ = gen_sum.dispatch_power

    node0_sum = acc_sum.get_assets("nodes")[0]
    node0_full = acc_full.get_assets("nodes")[0]
    assert acc_sum.get_dispatch_gross(node0_sum) == pytest.approx(acc_full.get_dispatch_gross(node0_full))
    assert acc_sum.get_post_curtailment_power_gross(node0_sum) == pytest.approx(
        acc_full.get_post_curtailment_power_gross(node0_full)
    )

    # 3. Lazy trace materialization on Accessor.get_trace reuses scenario.solution when x matches
    first_gen = acc_sum.get_assets("generators")[1]
    trace_sum = acc_sum.get_dispatch_trace(first_gen)
    trace_full = acc_full.get_dispatch_trace(gen_gas)
    assert np.allclose(trace_sum, trace_full)
    assert acc_sum._materialized_accessor.solution is full_sol

    # 4. Downstream consumers (_validate_solution_object, Validation, Statistics) accept SolutionSummary
    assert _validate_solution_object(scenario, summary) is full_sol
    val = Validation(summary, str(tmp_path))
    assert val.solution is full_sol
    st = stats_mod.Statistics(scenario, solution=summary)
    assert st.solution is full_sol


def test_run_statistics_handles_unlimited_fuels_and_noptima_idx(tmp_path):
    from examples.model_build_and_statistics import run_statistics

    T = 4
    static = SimpleNamespace(resolution=npfloat(1.0), intervals_count=T, year_count=1, mean_annual_demand_mwh=100.0)
    n0 = SimpleNamespace(
        id=0,
        order=0,
        name="N0",
        object_class="node",
        data_status=True,
        data=np.array([10.0, 12.0, 8.0, 10.0], dtype=npfloat),
        deficits=np.zeros(T, dtype=npfloat),
        curtail=np.zeros(T, dtype=npfloat),
        imports_exports=np.zeros(T, dtype=npfloat),
    )
    ml0 = SimpleNamespace(
        id=10,
        order=0,
        name="ML0",
        object_class="line",
        major=False,
        unit_type="minor",
        efficiency=npfloat(1.0),
        capacity=npfloat(25.0),
        new_build=npfloat(5.0),
        initial_capacity=npfloat(20.0),
        min_build=npfloat(0.0),
        max_build=npfloat(50.0),
        node_start=n0,
        node_end=n0,
        flows=np.empty(0, dtype=npfloat),
        lt_costs=SimpleNamespace(annualised_build_p=0.0, annualised_build_e=0.0, fom=0.0, vom=0.0, fuel=0.0),
    )
    l0 = SimpleNamespace(
        id=20,
        order=0,
        name="L01",
        object_class="line",
        major=True,
        unit_type="ac_ohl_transmission",
        efficiency=npfloat(0.9),
        capacity=npfloat(10.0),
        new_build=npfloat(4.0),
        initial_capacity=npfloat(6.0),
        min_build=npfloat(0.0),
        max_build=npfloat(20.0),
        node_start=n0,
        node_end=n0,
        flows=np.array([3.0, -2.0, 1.0, 0.0], dtype=npfloat),
        lt_costs=SimpleNamespace(annualised_build_p=50.0, annualised_build_e=0.0, fom=5.0, vom=1.5, fuel=0.0),
    )
    # Unlimited fuel with empty remaining_energy (as produced by map_tensor_to_scalar)
    f0 = SimpleNamespace(id=0, order=0, name="gas", object_class="fuel", remaining_energy=np.empty(0, dtype=npfloat))
    g0 = SimpleNamespace(
        id=100,
        order=0,
        name="solar_N0",
        object_class="generator",
        unit_type="pv_fixed",
        is_flexible=False,
        is_baseload=False,
        capacity=npfloat(20.0),
        new_build=npfloat(15.0),
        initial_capacity=npfloat(5.0),
        min_build=npfloat(0.0),
        max_build=npfloat(50.0),
        data_status=True,
        data=np.array([0.6, 0.2, 0.5, 0.1], dtype=npfloat),
        node=n0,
        line=ml0,
        fuel=f0,
        lt_costs=SimpleNamespace(annualised_build_p=120.0, annualised_build_e=0.0, fom=12.0, vom=0.5, fuel=0.0),
    )
    s0 = SimpleNamespace(
        id=200,
        order=0,
        name="hydro_N0",
        object_class="storage",
        unit_type="hydro",
        inflows=True,
        data_status=True,
        data=np.array([4.0, 1.0, 3.0, 1.0], dtype=npfloat),
        initial_soc=npfloat(0.5),
        charge_efficiency=npfloat(0.9),
        discharge_efficiency=npfloat(0.8),
        power_capacity=npfloat(8.0),
        energy_capacity=npfloat(20.0),
        new_build_p=npfloat(2.0),
        new_build_e=npfloat(4.0),
        initial_power_capacity=npfloat(6.0),
        initial_energy_capacity=npfloat(16.0),
        min_build_p=npfloat(0.0),
        max_build_p=npfloat(10.0),
        min_build_e=npfloat(0.0),
        max_build_e=npfloat(20.0),
        duration=npfloat(0.0),
        dispatch_power=np.array([1.0, 2.0, -2.0, 1.0], dtype=npfloat),
        stored_energy=np.array([11.0, 9.5, 13.0, 12.75], dtype=npfloat),
        node=n0,
        line=ml0,
        lt_costs=SimpleNamespace(annualised_build_p=60.0, annualised_build_e=40.0, fom=6.0, vom=1.0, fuel=0.0),
    )
    fleet = SimpleNamespace(generators={0: g0}, storages={0: s0}, fuels={0: f0})
    network = SimpleNamespace(nodes={0: n0}, major_lines={0: l0}, minor_lines={0: ml0})

    sol0 = SimpleNamespace(
        x=np.array([15.0, 2.0, 4.0], dtype=npfloat),
        evaluated=True,
        lcoe=65.5,
        penalties=0.0,
        annual_cost=6550.0,
        static=static,
        fleet=fleet,
        network=network,
    )
    sol1 = SimpleNamespace(
        x=np.array([18.0, 2.0, 4.0], dtype=npfloat),
        evaluated=True,
        lcoe=67.0,
        penalties=0.0,
        annual_cost=6700.0,
        static=static,
        fleet=fleet,
        network=network,
    )

    scen = SimpleNamespace(
        name="demo",
        results_dir=str(tmp_path),
        config=SimpleNamespace(balancing_type="full", parameterisation="absolute"),
        abs_rel_scaler=np.ones(3, dtype=npfloat),
        static=static,
        fleet=fleet,
        network=network,
        solution=sol0,
        solutionTensor=None,
        noptima=[sol0, sol1],
        noptimaTensors=None,
    )

    # Optimum (idx=0) writes to `statistics` (no suffix)
    run_statistics(scen, write=True)
    opt_dir = tmp_path / "demo_full" / "statistics"
    assert opt_dir.is_dir()
    assert (opt_dir / "energy_balance_SYSTEM.csv").is_file()
    assert (opt_dir / "summary_UNIT_TYPES.csv").is_file()

    # Alternative (idx=1) writes to `statistics_alt_1`
    run_statistics(scen, write=True, idx=1)
    alt_dir = tmp_path / "demo_full" / "statistics_alt_1"
    assert alt_dir.is_dir()
    assert (alt_dir / "energy_balance_SYSTEM.csv").is_file()
    assert scen.statistics.solution is sol1

    with pytest.raises(IndexError):
        run_statistics(scen, write=False, idx=5)


def test_resolve_mhmga_noptima_xs_flag_combinations(tmp_path):
    from examples.model_build_and_statistics import resolve_mhmga_noptima_xs

    mga_dir = tmp_path / "mga_logs"
    mga_dir.mkdir()

    # Write new mhmga logger outputs: niche_metadata, noptima (knees + diversity), extrema
    (mga_dir / "mga-niche_metadata.csv").write_text(
        "niche_id,niche_type,dim_k,is_min\n"
        "optimum,optimal,,\n"
        "nopt1,extreme,0,1\n"
        "nopt2,extreme,0,0\n"
        "nopt3,diverse,,\n"
    )
    (mga_dir / "mga-noptima.csv").write_text(
        "niche_id,objective,penalties,noptimal,fitness,x_0,x_1\n"
        "optimum,100.0,0.0,1,0.0,1.0,1.0\n"
        "nopt1,103.0,0.0,1,0.5,2.0,2.0\n"
        "nopt2,104.0,0.0,1,0.6,3.0,3.0\n"
        "nopt3,105.0,0.0,1,0.7,4.0,4.0\n"
    )
    (mga_dir / "mga-extrema.csv").write_text(
        "niche_id,dim_k,is_min,extremum,objective,penalties,noptimal,x_0,x_1\n"
        "nopt1,0,1,0.1,108.0,0.0,1,10.0,10.0\n"
        "nopt2,0,0,0.9,109.0,0.0,1,20.0,20.0\n"
    )

    scen = SimpleNamespace(name="demo", solution_dir=str(tmp_path), lower_bounds=np.zeros(2, dtype=npfloat))

    # 1. Default: optimum + noptima (knees) + diversity
    xs = resolve_mhmga_noptima_xs(scen)
    assert np.allclose(xs[:, 0], [1.0, 2.0, 3.0, 4.0])

    # 2. Optimum + strict extrema only
    xs = resolve_mhmga_noptima_xs(
        scen, include_optimum=True, include_noptima=False, include_extrema=True, include_diversity=False
    )
    assert np.allclose(xs[:, 0], [1.0, 10.0, 20.0])

    # 3. Pareto knees only (no optimum, no diversity)
    xs = resolve_mhmga_noptima_xs(
        scen, include_optimum=False, include_noptima=True, include_extrema=False, include_diversity=False
    )
    assert np.allclose(xs[:, 0], [2.0, 3.0])

    # 4. Extrema + diversity (no optimum, no knees)
    xs = resolve_mhmga_noptima_xs(
        scen, include_optimum=False, include_noptima=False, include_extrema=True, include_diversity=True
    )
    assert np.allclose(xs[:, 0], [10.0, 20.0, 4.0])

    # 5. All four combined: optimum + knees + extrema + diversity
    xs = resolve_mhmga_noptima_xs(
        scen, include_optimum=True, include_noptima=True, include_extrema=True, include_diversity=True
    )
    assert np.allclose(xs[:, 0], [1.0, 2.0, 3.0, 10.0, 20.0, 4.0])

    # 6. All False raises ValueError
    with pytest.raises(ValueError, match="At least one"):
        resolve_mhmga_noptima_xs(
            scen, include_optimum=False, include_noptima=False, include_extrema=False, include_diversity=False
        )

    # 7. Interrupted run fallback (history CSVs without niche_metadata.csv)
    hist_dir = tmp_path / "interrupted" / "mga_logs"
    hist_dir.mkdir(parents=True)
    (hist_dir / "mga-noptima_history.csv").write_text(
        "iter,niche_id,objective,penalties,noptimal,fitness,x_0,x_1\n"
        "0,optimum,120.0,0.0,1,0.0,0.0,0.0\n"
        "1,optimum,100.0,0.0,1,0.0,1.0,1.0\n"
        "1,nopt1,103.0,0.0,1,0.5,2.0,2.0\n"
        "1,nopt2,105.0,0.0,1,0.7,4.0,4.0\n"
    )
    (hist_dir / "mga-extrema_history.csv").write_text(
        "iter,niche_id,dim_k,is_min,extremum,objective,penalties,noptimal,x_0,x_1\n"
        "0,nopt1,0,1,0.2,115.0,0.0,1,9.0,9.0\n"
        "1,nopt1,0,1,0.1,108.0,0.0,1,10.0,10.0\n"
    )
    scen_int = SimpleNamespace(
        name="int", solution_dir=str(tmp_path / "interrupted"), lower_bounds=np.zeros(2, dtype=npfloat)
    )
    xs_int = resolve_mhmga_noptima_xs(
        scen_int, include_optimum=True, include_noptima=False, include_extrema=True, include_diversity=True
    )
    assert np.allclose(xs_int[:, 0], [1.0, 10.0, 4.0])


def test_plot_extrema_ranges_and_summary(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from firm_ce.viz.extrema_plots import extract_extrema_summary, plot_extrema_ranges

    mga_dir = tmp_path / "mga_logs"
    mga_dir.mkdir()

    # 3 decision variables: x0 = pv_fixed, x1 = onsw, x2 = ocgt
    n0 = SimpleNamespace(order=0, name="N0", mean_demand=npfloat(50.0))
    gens = {
        0: SimpleNamespace(unit_type="pv_fixed", candidate_x_idx=0, initial_capacity=npfloat(10.0), node=n0),
        1: SimpleNamespace(unit_type="onsw", candidate_x_idx=1, initial_capacity=npfloat(5.0), node=n0),
        2: SimpleNamespace(unit_type="ocgt", candidate_x_idx=2, initial_capacity=npfloat(0.0), node=n0),
    }
    scen = SimpleNamespace(
        name="demo",
        data_status=True,
        solution_dir=str(tmp_path),
        lower_bounds=np.zeros(3, dtype=npfloat),
        lower_bounds_abs=np.zeros(3, dtype=npfloat),
        abs_rel_scaler=np.ones(3, dtype=npfloat),
        config=SimpleNamespace(parameterisation="absolute", mga_space_basis="energy", mga_space_agg="unit_type"),
        network=SimpleNamespace(nodes={0: n0}, major_lines={}),
        fleet=SimpleNamespace(generators=gens, storages={}),
    )

    # dim_k=0 (solar), dim_k=2 (onsw), dim_k=5 (ocgt), dim_k=8 (curtailment -> skipped)
    (mga_dir / "mga-noptima.csv").write_text(
        "niche_id,objective,penalties,noptimal,fitness,x_0,x_1,x_2\n"
        "optimum,80.0,0.0,1,0.0,100.0,80.0,20.0\n"
        "nopt1,82.0,0.0,1,0.5,60.0,90.0,25.0\n"
        "nopt2,83.0,0.0,1,0.6,150.0,70.0,15.0\n"
        "nopt3,81.5,0.0,1,0.5,120.0,40.0,30.0\n"
        "nopt4,84.0,0.0,1,0.6,70.0,130.0,10.0\n"
        "nopt5,82.5,0.0,1,0.5,110.0,90.0,5.0\n"
        "nopt6,83.5,0.0,1,0.6,90.0,70.0,40.0\n"
        "nopt7,82.0,0.0,1,0.5,95.0,85.0,20.0\n"
    )
    (mga_dir / "mga-extrema.csv").write_text(
        "niche_id,dim_k,is_min,extremum,objective,penalties,noptimal,x_0,x_1,x_2\n"
        "nopt1,0,1,0.1,86.0,0.0,1,30.0,110.0,30.0\n"
        "nopt2,0,0,0.9,87.0,0.0,1,190.0,60.0,10.0\n"
        "nopt3,2,1,0.1,85.0,0.0,1,140.0,20.0,35.0\n"
        "nopt4,2,0,0.9,88.0,0.0,1,50.0,160.0,5.0\n"
        "nopt5,5,1,0.0,86.5,0.0,1,120.0,100.0,0.0\n"
        "nopt6,5,0,0.5,87.5,0.0,1,80.0,60.0,55.0\n"
        "nopt7,8,1,0.0,85.0,0.0,1,95.0,85.0,20.0\n"
    )

    df = extract_extrema_summary(scen, space="abs", include_existing=True)
    assert list(df["capacity_col"]) == ["solar", "onsw", "ocgt"]
    assert df.attrs["skipped_dims"] == [(8, "Curtailment")]
    # Solar existing = 10 -> opt=110, min_ext=40, max_ext=200, min_knee=70, max_knee=160
    solar_row = df[df["capacity_col"] == "solar"].iloc[0]
    assert solar_row["opt_cap"] == pytest.approx(110.0)
    assert solar_row["min_ext_cap"] == pytest.approx(40.0)
    assert solar_row["max_ext_cap"] == pytest.approx(200.0)
    assert solar_row["min_knee_cap"] == pytest.approx(70.0)
    assert solar_row["max_knee_cap"] == pytest.approx(160.0)
    assert solar_row["min_ext_obj_pct"] == pytest.approx(7.5)

    # Without cost axis
    fig1, ax1, ax_c1 = plot_extrema_ranges(scen, show_cost=False)
    assert ax_c1 is None
    assert ax1.get_ylim()[0] == 0.0
    plt.close(fig1)

    # With cost axis (pct and abs)
    fig2, ax2, ax_c2 = plot_extrema_ranges(scen, show_cost=True, cost_mode="pct")
    assert ax_c2 is not None
    assert ax2.get_ylim()[0] == 0.0
    assert ax_c2.get_ylim()[0] == 0.0
    plt.close(fig2)

    fig3, ax3, ax_c3 = plot_extrema_ranges(scen, dims=["solar", "ocgt"], show_cost=True, cost_mode="abs")
    assert len(ax3.get_xticklabels()) == 2
    assert ax_c3.get_ylim()[0] == 0.0
    plt.close(fig3)


def test_plot_pareto_fronts_and_tradeoff(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from firm_ce.viz.extrema_plots import load_pareto_fronts, plot_pareto_fronts, plot_pareto_tradeoff

    mga_dir = tmp_path / "mga_logs"
    mga_dir.mkdir()

    n0 = SimpleNamespace(order=0, name="N0", mean_demand=npfloat(50.0))
    gens = {
        0: SimpleNamespace(unit_type="pv_fixed", candidate_x_idx=0, initial_capacity=npfloat(10.0), node=n0),
        1: SimpleNamespace(unit_type="onsw", candidate_x_idx=1, initial_capacity=npfloat(5.0), node=n0),
        2: SimpleNamespace(unit_type="ocgt", candidate_x_idx=2, initial_capacity=npfloat(0.0), node=n0),
    }
    scen = SimpleNamespace(
        name="demo",
        data_status=True,
        solution_dir=str(tmp_path),
        lower_bounds=np.zeros(3, dtype=npfloat),
        lower_bounds_abs=np.zeros(3, dtype=npfloat),
        abs_rel_scaler=np.ones(3, dtype=npfloat),
        static=SimpleNamespace(mean_annual_demand_mwh=438_000_000.0),
        config=SimpleNamespace(parameterisation="absolute", mga_space_basis="energy", mga_space_agg="unit_type"),
        network=SimpleNamespace(nodes={0: n0}, major_lines={}),
        fleet=SimpleNamespace(generators=gens, storages={}),
    )

    (mga_dir / "mga-pareto_fronts.csv").write_text(
        "niche_id,dim_k,is_min,front_idx,extremum_val,objective,penalties,is_extremum,is_knee,x_0,x_1,x_2\n"
        # dim_k=0 (solar): min front + max front meeting at optimum (0.25, 100.0)
        "nopt2,0,1,0,0.10,115.0,0.0,1,0,40.0,120.0,30.0\n"
        "nopt2,0,1,1,0.16,104.0,0.0,0,1,65.0,100.0,22.0\n"
        "nopt2,0,1,2,0.25,100.0,0.0,0,0,100.0,80.0,20.0\n"
        "nopt1,0,0,0,0.45,116.0,0.0,1,0,180.0,50.0,10.0\n"
        "nopt1,0,0,1,0.36,103.5,0.0,0,1,145.0,62.0,14.0\n"
        "nopt1,0,0,2,0.25,100.0,0.0,0,0,100.0,80.0,20.0\n"
        # dim_k=8 (curtailment): still plotted in pareto fronts grid & tradeoff
        "nopt18,8,1,0,0.01,110.0,0.0,1,1,85.0,85.0,25.0\n"
        "nopt18,8,1,1,0.05,100.0,0.0,0,0,100.0,80.0,20.0\n"
        "nopt17,8,0,0,0.20,112.0,0.0,1,1,140.0,95.0,10.0\n"
        "nopt17,8,0,1,0.05,100.0,0.0,0,0,100.0,80.0,20.0\n"
    )

    pf = load_pareto_fronts(scen)
    assert pf.attrs["opt_obj"] == pytest.approx(100.0)
    assert set(pf["dim_k"].unique()) == {0, 8}

    # Proposal 1: facet grid (pct and twh modes)
    fig1, axes1 = plot_pareto_fronts(scen, cost_mode="pct", x_mode="native")
    assert axes1.shape == (1, 2)
    assert axes1[0, 0].get_xlim()[0] == 0.0
    assert axes1[0, 0].get_ylim()[0] == 0.0
    plt.close(fig1)

    fig2, axes2 = plot_pareto_fronts(scen, dims=["solar"], cost_mode="abs", x_mode="twh")
    assert axes2.shape == (1, 1)
    assert axes2[0, 0].get_xlim()[0] == 0.0
    assert axes2[0, 0].get_ylim()[0] == 0.0
    plt.close(fig2)

    # Proposal 3: single-dimension deep dive with stacked replacement capacities
    fig3, (ax_top, ax_bot) = plot_pareto_tradeoff(scen, "solar", cost_mode="pct", x_mode="pct_demand")
    assert ax_top.get_xlim()[0] == 0.0
    assert ax_top.get_ylim()[0] == 0.0
    assert ax_bot.get_ylim()[0] == 0.0
    plt.close(fig3)

    # Also works on curtailment (dim_k=8, which has no capacity_col of its own)
    fig4, (ax_top4, ax_bot4) = plot_pareto_tradeoff(scen, 8, cost_mode="pct")
    assert ax_top4.get_ylim()[0] == 0.0
    assert ax_bot4.get_ylim()[0] == 0.0
    plt.close(fig4)
