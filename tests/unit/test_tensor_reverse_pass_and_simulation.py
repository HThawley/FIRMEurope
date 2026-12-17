import pytest

from firm_ce.tensor.dynamics import ResetAnnualBudgets
from firm_ce.tensor.forward_pass import ForwardPassBaseload, ForwardPassPeak, ForwardPassRenewables
from firm_ce.tensor.reverse_pass import (
    ComputeBaseloadDonorReachability,
    ComputeHydroDonorReachability,
    ComputePeakDonorReachability,
    FillPrechargers,
    GetReverseStorageHeadroom,
    InitHydroMinFuture,
    InitStallTracking,
    InitStorageMinMaxFuture,
    LocalTrickleBaseloadTier,
    LocalTrickleTier,
    MAX_ELIGIBLE_STALL_STEPS,
    NetworkTrickleBaseloadTier,
    NetworkTrickleTier,
    ReversePassBaseload,
    ReversePassHydro,
    ReversePassPeak,
    SetupPrechargePools,
    SetupStorageDonors,
    TrickleBaseload,
    TricklePeak,
    UpdateDynamics,
    UpdateEligibleStalls,
    UpdateHydroMinFuture,
    UpdateRollingDeficits,
    UpdateStorageMinMaxFuture,
)
from firm_ce.tensor.entities.operations import init_mnetload, reset_operations
from firm_ce.tensor.simulation import Simulate
from firm_ce.tensor.solution import (
    CalculateCost,
    EvaluateTensorFromDetails,
    ExtractDetailsTensor,
    prep_solution_for_postprocessing,
)


def test_future_soc_envelope_tracking(make_solution):
    """
    Verifies backward minimum/maximum SOC envelope tracking:
    - When W_rolling_deficits > 0, W_stor_max_future tracks the running max over [t, t_def].
    - When W_rolling_deficits == 0, W_stor_max_future resets to Soc_stor[t] so post-deficit
      full-storage periods do not block earlier deficit blocks.
    """
    sol = make_solution(intervals=4, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8

    a.C_stor_E[0, 3] = 10.0
    a.C_stor_P[0, 3] = 5.0
    o.Soc_stor[3, 0, 3] = 10.0  # Full at t=3 (after the deficit at t=2)
    o.Soc_stor[2, 0, 3] = 4.0   # Deficit occurs at t=2
    o.Soc_stor[1, 0, 3] = 8.4
    o.Soc_stor[0, 0, 3] = 2.0

    InitStorageMinMaxFuture(sol, 3)
    assert o.W_stor_min_future[0, 3] == pytest.approx(10.0, abs=1e-5)
    assert o.W_stor_max_future[0, 3] == pytest.approx(10.0, abs=1e-5)

    # At t=2, W_rolling_deficits is still 0 upon entering UpdateStorageMinMaxFuture, so W_stor_max_future resets to 4.0
    o.W_rolling_deficits[0] = 0.0
    UpdateStorageMinMaxFuture(sol, 2)
    assert o.W_stor_min_future[0, 3] == pytest.approx(4.0, abs=1e-5)
    assert o.W_stor_max_future[0, 3] == pytest.approx(4.0, abs=1e-5)

    # Now deficit at t=2 activates W_rolling_deficits > 0 for t=1 and t=0
    o.W_rolling_deficits[0] = 2.0
    UpdateStorageMinMaxFuture(sol, 1)
    assert o.W_stor_min_future[0, 3] == pytest.approx(4.0, abs=1e-5)
    assert o.W_stor_max_future[0, 3] == pytest.approx(8.4, abs=1e-5)

    UpdateStorageMinMaxFuture(sol, 0)
    assert o.W_stor_min_future[0, 3] == pytest.approx(2.0, abs=1e-5)
    assert o.W_stor_max_future[0, 3] == pytest.approx(8.4, abs=1e-5)

    # At t=0, future max SOC over [0, 2] is 8.4, so max energy headroom is (10.0 - 8.4) / 0.8 = 2.0 GW
    assert GetReverseStorageHeadroom(sol, 0, 0, 3) == pytest.approx(2.0, abs=1e-5)

    # Also check hydro min future envelope
    o.Soc_hyd[2, 0, 1] = 7.0
    o.Soc_hyd[1, 0, 1] = 3.5
    InitHydroMinFuture(sol, 2)
    UpdateHydroMinFuture(sol, 1)
    assert o.W_hyd_min_future[0, 1] == pytest.approx(3.5, abs=1e-5)


def test_update_rolling_deficits_hybrid_power_and_energy_caps(make_solution):
    """
    Verifies UpdateRollingDeficits enforces:
    1. Paradigm B (Power Cap): New deficit at t is capped by unused storage discharge power (C_stor_P - P_discharge).
    2. Paradigm A (Energy Cap): Rolling deficit is clamped to deliverable future energy headroom
       ((C_stor_E - W_stor_max_future) * Eff_stor_dis / res), dropping immediately to 0 when storage saturates.
    """
    sol = make_solution(intervals=3, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_dis[:] = 0.8

    # Node 0 has only B2 (s=3): P = 3.0 GW, E = 5.0 GWh
    a.C_stor_P[0, 3] = 3.0
    a.C_stor_E[0, 3] = 5.0

    # Step t=2: P_deficit = 10.0 GW, but B2 was already discharging 1.0 GW -> unused_dis_p = 2.0 GW (Paradigm B)
    # W_stor_max_future = 0.0 -> max_deliv_p = 5.0 * 0.8 = 4.0 GW
    o.P_deficit[2, 0] = 10.0
    o.P_discharge[2, 0, 3] = 1.0
    o.W_stor_max_future[0, 3] = 0.0

    assert bool(UpdateRollingDeficits(sol, 2)) is True
    assert o.W_rolling_deficits[0] == pytest.approx(2.0, abs=1e-5)

    # Step t=1: P_deficit = 3.0 GW, P_discharge = 0.0 -> unused_dis_p = 3.0 GW -> uncapped sum = 2.0 + 3.0 = 5.0 GW
    # But W_stor_max_future = 1.0 GWh -> remaining E = 4.0 GWh -> max_deliv_p = 4.0 * 0.8 = 3.2 GW (Paradigm A)
    o.P_deficit[1, 0] = 3.0
    o.P_discharge[1, 0, 3] = 0.0
    o.W_stor_max_future[0, 3] = 1.0

    assert bool(UpdateRollingDeficits(sol, 1)) is True
    assert o.W_rolling_deficits[0] == pytest.approx(3.2, abs=1e-5)

    # Step t=0: Battery was already 100% full at t=0 (W_stor_max_future = 5.0 GWh == C_stor_E)
    # Paradigm A immediately zeroes W_rolling_deficits in 1 step!
    o.P_deficit[0, 0] = 0.0
    o.W_stor_max_future[0, 3] = 5.0

    assert bool(UpdateRollingDeficits(sol, 0)) is False
    assert o.W_rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)


def test_setup_precharge_pools_and_fill_prechargers(make_solution):
    """
    Verifies SetupPrechargePools grosses up W_charge_max by 1 / rt_eff and
    FillPrechargers decrements W_rolling_deficits by post-loss deliverable power (allocated * rt_eff).
    """
    sol = make_solution(intervals=1, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[3] = 0.8
    s.Eff_stor_dis[3] = 0.8  # rt_eff = 0.64

    a.C_stor_P[0, 3] = 5.0
    a.C_stor_E[0, 3] = 10.0
    o.W_stor_max_future[0, 3] = 0.0
    o.W_rolling_deficits[0] = 1.6  # needs 1.6 / 0.64 = 2.5 GW of charging power

    has_fill = SetupPrechargePools(sol, 0)
    assert bool(has_fill) is True
    assert bool(o.W_precharge_flag[0, 3]) is True
    assert o.W_charge_max[0, 3] == pytest.approx(2.5, abs=1e-5)
    assert o.W_fill[0] == pytest.approx(2.5, abs=1e-5)

    # Supplying 2.5 GW of pre-charge power should reduce W_rolling_deficits by 2.5 * 0.64 = 1.6 to 0.0
    rem = FillPrechargers(sol, 0, 0, 2.5)
    assert rem == pytest.approx(0.0, abs=1e-5)
    assert o.P_charge[0, 0, 3] == pytest.approx(2.5, abs=1e-5)
    assert o.W_rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)


def test_setup_storage_donors_intranode_and_internode(make_solution):
    """
    Verifies SetupPrechargePools + SetupStorageDonors:
    1. SetupPrechargePools stops flagging longer-duration tiers once remaining_fill is satisfied,
       so longer-duration tiers with charging headroom remain eligible as intra-node donors.
    2. When multiple tiers pre-charge (e.g. s=3 and s=1 while s=2 is full), only tiers with
       s < min_precharge_s may donate locally (preventing shorter-duration s=2 from charging s=1).
    3. At non-deficient nodes, all storage tiers with future energy headroom can act as inter-node donors.
    """
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 1.0, 10.0)])
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0

    for n in (0, 1):
        for tier in range(4):
            a.C_stor_P[n, tier] = 2.0
            a.C_stor_E[n, tier] = 10.0
            o.W_stor_min_future[n, tier] = 5.0
            o.W_stor_max_future[n, tier] = 5.0  # All tiers have charging headroom!

    # Case 1: Node 0 rolling deficit (1.0 GW) is fully absorbed by s=3 (bess2h, headroom=2.0 GW)
    o.W_rolling_deficits[0] = 1.0
    o.W_rolling_deficits[1] = 0.0

    assert bool(SetupPrechargePools(sol, 0)) is True
    assert list(o.W_precharge_flag[0]) == [False, False, False, True]

    SetupStorageDonors(sol, 0)
    # At deficient Node 0: s=0, 1, 2 can donate (s < 3) despite having charging headroom
    assert list(o.W_trickling_flag[0]) == [True, True, True, False]
    # At non-deficient Node 1: all tiers s=0..3 can donate
    assert list(o.W_trickling_flag[1]) == [True, True, True, True]

    # Case 2: Multi-tier pre-charging with a gap (s=2 is full, so s=3 and s=1 both pre-charge)
    o.W_stor_max_future[0, 2] = 10.0  # s=2 has 0 charging headroom, but W_stor_min_future=5.0
    o.W_rolling_deficits[0] = 3.0     # s=3 takes 2.0 GW, s=1 takes 1.0 GW

    assert bool(SetupPrechargePools(sol, 0)) is True
    assert list(o.W_precharge_flag[0]) == [False, True, False, True]

    SetupStorageDonors(sol, 0)
    # Only s=0 (s < min_precharge_s=1) may donate; s=2 must NOT donate into s=1
    assert list(o.W_trickling_flag[0]) == [True, False, False, False]


def test_reverse_pass_hydro_resolves_power_constrained_deficit(make_solution):
    """
    3-step single-node test of ReversePassHydro + UpdateDynamics:
    Node 0 has a seasonal hydro reservoir (P = 2.0 GW, E = 20.0 GWh, init_soc = 10.0 GWh)
    and a 2h battery (s=3, P = 2.0 GW, E = 2.0 GWh, init_soc = 0.0 GWh, eff = 1.0).
    - At t=0: netload = 0.0 GW (both hydro and battery idle after ForwardPassRenewables).
    - At t=1: netload = 3.5 GW (hydro runs at max 2.0 GW, leaving a 1.5 GW deficit because battery is empty).
    - At t=2: netload = -2.0 GW (surplus fills battery to 100% SOC = 2.0 GWh after the deficit!).
    Verifies that the full battery at t=2 does NOT block pre-charging at t=0 for the t=1 deficit.
    """
    sol = make_solution(intervals=3, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0
    s.Eff_hyd_dis[:] = 1.0

    a.C_hyd_P[0, 1], a.C_hyd_E[0, 1], o.Soc0_hyd[0, 1] = 2.0, 20.0, 10.0
    a.C_stor_P[0, 3], a.C_stor_E[0, 3], o.Soc0_stor[0, 3] = 2.0, 2.0, 0.0

    o.P_netload[0, 0] = 0.0
    o.P_netload[1, 0] = 3.5
    o.P_netload[2, 0] = -2.0

    ForwardPassRenewables(sol)
    assert o.P_deficit[1, 0] == pytest.approx(1.5, abs=1e-5)
    assert o.Soc_stor[2, 0, 3] == pytest.approx(2.0, abs=1e-5)  # Full at t=2

    ReversePassHydro(sol)
    UpdateDynamics(sol)

    assert o.P_hyd[0, 0, 1] == pytest.approx(1.5, abs=1e-5)
    assert o.P_charge[0, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_discharge[1, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_deficit[1, 0] == pytest.approx(0.0, abs=1e-5)


def test_donor_reachability_and_eligible_stall_write_off(make_solution):
    """
    Verifies:
    1. ComputeBaseloadDonorReachability, ComputePeakDonorReachability, and ComputeHydroDonorReachability
       mark donor nodes and nodes reachable via active lines (C_lines > 0), excluding isolated / zero-line nodes.
    2. UpdateEligibleStalls ignores ineligible steps (req == 0), resets on positive transfer,
       and writes off W_rolling_deficits after MAX_ELIGIBLE_STALL_STEPS consecutive zero-transfer eligible steps.
    """
    # 3 nodes: line 0->1 active (cap=5.0), line 1->2 inactive (cap=0.0)
    sol = make_solution(intervals=1, nodes=3, lines=[(0, 1, 0.9, 5.0), (1, 2, 0.9, 0.0)])
    a, o = sol.assets, sol.operations

    # Baseload donor reachability: only Node 0 has flexible nuclear (m=0)
    a.C_base_flex[0, 0] = 4.0
    ComputeBaseloadDonorReachability(sol)
    assert bool(o.W_reachable[0]) is True
    assert bool(o.W_reachable[1]) is True
    assert bool(o.W_reachable[2]) is False

    # Peak donor reachability: only Node 2 has OCGT (k=2) -> only Node 2 reachable (line 1->2 has cap=0)
    a.C_peak[2, 2] = 3.0
    ComputePeakDonorReachability(sol)
    assert bool(o.W_reachable[0]) is False
    assert bool(o.W_reachable[1]) is False
    assert bool(o.W_reachable[2]) is True

    # Hydro donor reachability: Node 0 has seasonal hydro -> Nodes 0 and 1 reachable, Node 2 unreachable
    a.C_hyd_P[0, 1], a.C_hyd_E[0, 1] = 2.0, 10.0
    ComputeHydroDonorReachability(sol)
    assert bool(o.W_reachable[0]) is True
    assert bool(o.W_reachable[1]) is True
    assert bool(o.W_reachable[2]) is False

    # Node 2 is unreachable -> UpdateRollingDeficits must not accrue its deficit
    a.C_stor_P[2, 3], a.C_stor_E[2, 3] = 5.0, 10.0
    o.P_deficit[0, 2] = 3.0
    assert bool(UpdateRollingDeficits(sol, 0)) is False
    assert o.W_rolling_deficits[2] == pytest.approx(0.0, abs=1e-5)

    # Eligible-step stall tracking on Node 0
    InitStallTracking(sol)
    o.W_rolling_deficits[0] = 5.0

    # Ineligible step (req == 0.0, e.g. active deficit hour) must not increment stall counter
    o.W_stall_fill_init[0] = 0.0
    o.W_fill[0] = 0.0
    UpdateEligibleStalls(sol)
    assert o.W_stall_counter[0] == 0

    # Eligible zero-transfer steps increment counter
    o.W_stall_fill_init[0] = 2.0
    o.W_fill[0] = 2.0
    for step in range(MAX_ELIGIBLE_STALL_STEPS - 1):
        UpdateEligibleStalls(sol)
        assert o.W_rolling_deficits[0] == pytest.approx(5.0, abs=1e-5)
        assert o.W_stall_counter[0] == step + 1

    # Positive transfer resets counter to 0
    o.W_fill[0] = 1.5
    UpdateEligibleStalls(sol)
    assert o.W_stall_counter[0] == 0

    # MAX_ELIGIBLE_STALL_STEPS consecutive zero-transfer eligible steps writes off rolling deficit
    o.W_fill[0] = 2.0
    for _ in range(MAX_ELIGIBLE_STALL_STEPS):
        UpdateEligibleStalls(sol)
    assert o.W_rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)
    assert o.W_stall_counter[0] == 0


def test_local_and_network_trickle_baseload_and_reverse_pass(make_solution):
    """
    Directly tests LocalTrickleBaseloadTier, NetworkTrickleBaseloadTier, TrickleBaseload,
    and ReversePassBaseload + UpdateDynamics with transmission and storage round-trip losses.
    """
    # 2 nodes connected by line 0->1 (eff=0.8, cap=10.0); storage rt_eff = 0.8 * 0.8 = 0.64
    sol = make_solution(intervals=2, nodes=2, lines=[(0, 1, 0.8, 10.0)], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8
    s.Eff_stor_dis[:] = 0.8

    # Node 0 has 5.0 GW flex baseload; Node 1 has 1.0 GW local flex baseload + 2h battery (P=3.0, E=6.0, init=0.0)
    a.C_base_flex[0, 0] = 5.0
    a.C_base_flex[1, 0] = 1.0
    a.C_stor_P[1, 3], a.C_stor_E[1, 3], o.Soc0_stor[1, 3] = 3.0, 6.0, 0.0

    # Direct TrickleBaseload check at t=0: Node 1 needs 1.6 GW delivered -> 1.6 / 0.64 = 2.5 GW charge
    # Local N1 supplies 1.0 GW; remaining 1.5 GW imported from N0 -> N0 sends 1.5 / 0.8 = 1.875 GW
    o.W_rolling_deficits[1] = 1.6
    assert bool(SetupPrechargePools(sol, 0)) is True
    LocalTrickleBaseloadTier(sol, 0, 0)
    assert o.P_base_flex[0, 1, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.W_fill[1] == pytest.approx(1.5, abs=1e-5)
    NetworkTrickleBaseloadTier(sol, 0, 0)
    assert o.P_base_flex[0, 0, 0] == pytest.approx(1.875, abs=1e-5)
    assert o.P_charge[0, 1, 3] == pytest.approx(2.5, abs=1e-5)
    assert o.W_rolling_deficits[1] == pytest.approx(0.0, abs=1e-5)

    # Full ReversePassBaseload + UpdateDynamics check on fresh state
    sol2 = make_solution(intervals=2, nodes=2, lines=[(0, 1, 0.8, 10.0)], resolution=1.0)
    s2, a2, o2 = sol2.static, sol2.assets, sol2.operations
    s2.Eff_stor_chg[:] = 0.8
    s2.Eff_stor_dis[:] = 0.8
    a2.C_base_flex[0, 0] = 5.0
    a2.C_base_flex[1, 0] = 1.0
    a2.C_stor_P[1, 3], a2.C_stor_E[1, 3], o2.Soc0_stor[1, 3] = 3.0, 6.0, 0.0

    # t=0: zero netload; t=1: N1 netload = 6.28 GW -> ForwardPassBaseload gives 1.0 local + 4.0 from N0 (5.0*0.8) = 5.0 GW,
    # leaving 1.28 GW deficit -> ReversePassBaseload charges 1.28 / 0.64 = 2.0 GW at t=0 (1.0 local + 1.25 from N0)
    o2.P_netload[0, 1] = 0.0
    o2.P_netload[1, 1] = 6.28
    ForwardPassRenewables(sol2)
    ForwardPassBaseload(sol2)
    assert o2.P_deficit[1, 1] == pytest.approx(1.28, abs=1e-5)

    ReversePassBaseload(sol2)
    UpdateDynamics(sol2)
    assert o2.P_base_flex[0, 1, 0] == pytest.approx(1.0, abs=1e-5)
    assert o2.P_base_flex[0, 0, 0] == pytest.approx(1.25, abs=1e-5)
    assert o2.P_charge[0, 1, 3] == pytest.approx(2.0, abs=1e-5)
    assert o2.P_discharge[1, 1, 3] == pytest.approx(1.28, abs=1e-5)
    assert o2.P_deficit[1, 1] == pytest.approx(0.0, abs=1e-5)


def test_simulate_dedicated_baseload_reverse_pass_displaces_ocgt(make_solution):
    """
    Verifies Simulate runs ReversePassBaseload (m=0) BEFORE OCGT (k=2) dispatches:
    At t=0 nuclear flex has spare headroom and charges the battery; at t=1 the battery
    discharges to cover the peak, avoiding OCGT completely.
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0

    # Node 0: 2.0 GW flexible nuclear (m=0), 5.0 GW OCGT (k=2), 2h battery (P=2.0, E=4.0, init=0.0)
    a.C_base_flex[0, 0] = 2.0
    a.C_peak[0, 2] = 5.0
    a.C_stor_P[0, 3], a.C_stor_E[0, 3], o.Soc0_stor[0, 3] = 2.0, 4.0, 0.0

    # t=0: netload = 0.0 (2.0 GW spare flex nuclear)
    # t=1: netload = 3.5 GW (2.0 GW flex nuclear + 1.5 GW pre-charged battery -> 0.0 GW OCGT!)
    o.P_netload[0, 0] = 0.0
    o.P_netload[1, 0] = 3.5

    Simulate(sol)
    assert sol.feasible is True
    assert o.P_base_flex[0, 0, 0] == pytest.approx(1.5, abs=1e-5)  # Pre-charged from nuclear flex
    assert o.P_base_flex[1, 0, 0] == pytest.approx(2.0, abs=1e-5)
    assert o.P_charge[0, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_discharge[1, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_peak[:, 0, 2].sum() == pytest.approx(0.0, abs=1e-5)  # OCGT completely avoided!


def test_simulate_network_baseload_precharge_and_infeasibility_pruning(make_solution):
    """
    Verifies two multi-pass Simulate behaviours:
    1. Multi-node: Node 0 flexible baseload exports at t=0 to pre-charge Node 1's battery,
       displacing Node 1's OCGT at t=1.
    2. Pre-ReversePassBaseload 90% headroom bound prunes hopeless infeasible candidates
       before ReversePassBaseload runs (leaving P_charge == 0).
    """
    # Case 1: Cross-border baseload pre-charging avoids OCGT at Node 1
    sol = make_solution(intervals=2, nodes=2, lines=[(0, 1, 1.0, 10.0)], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0
    a.C_base_flex[0, 0] = 2.0
    a.C_peak[1, 2] = 5.0
    a.C_stor_P[1, 3], a.C_stor_E[1, 3], o.Soc0_stor[1, 3] = 2.0, 4.0, 0.0
    o.P_netload[0, 1] = 0.0
    o.P_netload[1, 1] = 3.5  # 2.0 direct from N0 + 1.5 pre-charged battery -> 0 OCGT

    Simulate(sol)
    assert sol.feasible is True
    assert o.P_base_flex[0, 0, 0] == pytest.approx(1.5, abs=1e-5)
    assert o.P_base_flex[1, 0, 0] == pytest.approx(2.0, abs=1e-5)
    assert o.P_charge[0, 1, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_peak[:, 1, 2].sum() == pytest.approx(0.0, abs=1e-5)

    # Case 2: Hopeless infeasible candidate pruned before ReversePassBaseload
    sol_inf = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    a_i, o_i = sol_inf.assets, sol_inf.operations
    a_i.C_base_flex[0, 0] = 1.0  # Max 1.0 GW/step -> 1.0 GWh spare at t=0
    a_i.C_stor_P[0, 3], a_i.C_stor_E[0, 3], o_i.Soc0_stor[0, 3] = 2.0, 4.0, 0.0
    o_i.P_netload[0, 0] = 0.0
    o_i.P_netload[1, 0] = 5.0  # After 1.0 GW baseload at t=1, 4.0 GWh deficit > 0.9 * 1.0 GWh headroom

    Simulate(sol_inf)
    assert sol_inf.feasible is False
    assert o_i.P_charge[0, 0, 3] == pytest.approx(0.0, abs=1e-5)  # ReversePassBaseload skipped!


def test_local_and_network_trickle_tier_and_trickle_peak(make_solution):
    """
    Directly tests LocalTrickleTier, NetworkTrickleTier, and TricklePeak:
    Verifies the 6-step merit order (local biom -> net biom -> local biog -> net biog -> local gas -> net gas),
    annual fuel budget constraints, and transmission losses when pre-charging storage.
    """
    # 2 nodes connected by line 0->1 with eff = 0.8, cap = 20.0
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.8, 20.0)], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0

    # Node 1 has a 2h battery (s=3) with P = 10.0 GW, E = 20.0 GWh, W_stor_max_future = 0.0
    a.C_stor_P[1, 3] = 10.0
    a.C_stor_E[1, 3] = 20.0
    o.W_stor_max_future[1, 3] = 0.0

    # Give biomass (k=0), biogas (k=1), and OCGT (k=2) 1.0 GW capacity at Node 1 (local) and Node 0 (neighbour),
    # except limit biomass annual fuel budget to 1.5 GWh total (so local biom uses 1.0, neighbour biom only has 0.5 budget!)
    for k in range(3):
        a.C_peak[1, k] = 1.0
        a.C_peak[0, k] = 1.0
    s.B_peak[0, 0] = 1.5   # Biomass budget = 1.5 GWh
    s.B_peak[0, 1] = 10.0  # Biogas budget = 10.0 GWh
    ResetAnnualBudgets(sol)

    # Node 1 needs 4.6 GW of pre-charge power:
    # 1. Local biomass (N1, k=0): dispatches 1.0 GW -> delivers 1.0 GW (rem = 3.6, biom budget left = 0.5)
    # 2. Network biomass (N0, k=0): budget-capped to 0.5 GW -> N1 receives 0.5 * 0.8 = 0.4 GW (rem = 3.2, biom budget = 0)
    # 3. Local biogas (N1, k=1): dispatches 1.0 GW -> delivers 1.0 GW (rem = 2.2)
    # 4. Network biogas (N0, k=1): dispatches 1.0 GW -> N1 receives 1.0 * 0.8 = 0.8 GW (rem = 1.4)
    # 5. Local OCGT (N1, k=2): dispatches 1.0 GW -> delivers 1.0 GW (rem = 0.4)
    # 6. Network OCGT (N0, k=2): N1 needs 0.4 GW -> N0 dispatches 0.4 / 0.8 = 0.5 GW (rem = 0.0)
    o.W_rolling_deficits[1] = 4.6
    assert bool(SetupPrechargePools(sol, 0)) is True
    TricklePeak(sol, 0)

    assert o.P_peak[0, 1, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 0, 0] == pytest.approx(0.5, abs=1e-5)
    assert o.W_rem_peak_budget[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert o.P_peak[0, 1, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 0, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 1, 2] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 0, 2] == pytest.approx(0.5, abs=1e-5)
    assert o.P_charge[0, 1, 3] == pytest.approx(4.6, abs=1e-5)
    assert o.W_rolling_deficits[1] == pytest.approx(0.0, abs=1e-5)

    # Also verify LocalTrickleTier and NetworkTrickleTier can be invoked individually
    o.W_rolling_deficits[1] = 0.4
    SetupPrechargePools(sol, 0)
    LocalTrickleTier(sol, 0, 2)  # N1 local gas already at 1.0 GW cap -> 0 transfer
    assert o.W_rolling_deficits[1] == pytest.approx(0.4, abs=1e-5)
    NetworkTrickleTier(sol, 0, 2)  # N0 gas has 0.5 GW left -> sends 0.5 * 0.8 = 0.4 GW to N1
    assert o.P_peak[0, 0, 2] == pytest.approx(1.0, abs=1e-5)
    assert o.W_rolling_deficits[1] == pytest.approx(0.0, abs=1e-5)


def test_reverse_pass_peak_direct_and_simulate(make_solution):
    """
    Directly tests ReversePassPeak + UpdateDynamics with round-trip storage efficiency < 1.0:
    Verifies ReversePassPeak grosses up t=0 peak generation by 1 / rt_eff to pre-charge
    a battery ahead of a t=1 demand spike, and UpdateDynamics discharges it to eliminate P_deficit.
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8
    s.Eff_stor_dis[:] = 0.8  # rt_eff = 0.64

    # Node 0 has 3.0 GW OCGT (k=2) and a 2h battery (s=3, P=2.0 GW, E=4.0 GWh, init=0.0)
    a.C_peak[0, 2] = 3.0
    a.C_stor_P[0, 3], a.C_stor_E[0, 3], o.Soc0_stor[0, 3] = 2.0, 4.0, 0.0

    # t=0: netload = 0.5 GW (OCGT dispatches 0.5 GW in ForwardPassPeak, leaving 2.5 GW spare)
    # t=1: netload = 4.28 GW (OCGT dispatches 3.0 GW in ForwardPassPeak, leaving 1.28 GW deficit)
    o.P_netload[0, 0] = 0.5
    o.P_netload[1, 0] = 4.28

    ForwardPassRenewables(sol)
    ForwardPassPeak(sol)
    assert o.P_deficit[1, 0] == pytest.approx(1.28, abs=1e-5)

    # Direct call to ReversePassPeak: meeting 1.28 GW deficit with rt_eff=0.64 requires 1.28 / 0.64 = 2.0 GW charge at t=0
    ReversePassPeak(sol)
    UpdateDynamics(sol)

    assert o.P_peak[0, 0, 2] == pytest.approx(2.5, abs=1e-5)  # 0.5 + 2.0 pre-charge
    assert o.P_charge[0, 0, 3] == pytest.approx(2.0, abs=1e-5)
    assert o.P_discharge[1, 0, 3] == pytest.approx(1.28, abs=1e-5)
    assert o.P_deficit[1, 0] == pytest.approx(0.0, abs=1e-5)


def test_simulate_early_exits_and_infeasibility_bound(make_solution):
    """Verifies Simulate early-exit feasibility and the 90% peak headroom infeasibility pre-check."""
    # Case 1: Deficit exceeds 0.9 * total_peak_headroom -> rejected immediately without ReversePassPeak
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    a, o = sol.assets, sol.operations
    a.C_peak[0, 2] = 1.0  # Max 1.0 GW per interval
    a.C_stor_P[0, 3], a.C_stor_E[0, 3] = 2.0, 4.0
    o.P_netload[0, 0] = 0.0   # 1.0 GWh spare peak headroom at t=0
    o.P_netload[1, 0] = 3.0   # After 1.0 GW peak at t=1, 2.0 GWh deficit > 0.9 * 1.0 GWh remaining headroom

    Simulate(sol)
    assert sol.feasible is False
    assert sol.simulated is True
    # ReversePassPeak was skipped, so no pre-charging occurred at t=0
    assert o.P_charge[0, 0, 3] == pytest.approx(0.0, abs=1e-5)


def test_reverse_pass_min_future_not_inflated_and_tier_coupled_cap(make_solution):
    """
    Regression test for reverse-pass envelope soundness:
    1. FillPrechargers must update W_stor_max_future without inflating W_stor_min_future,
       since pre-charged energy is earmarked for future deficit consumption.
    2. UpdateRollingDeficits must couple per-tier unused discharge power with that same
       tier's remaining energy headroom (preventing cross-tier power/energy phantom capacity).
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8
    s.Eff_stor_dis[:] = 0.8

    # Part 1: FillPrechargers must leave W_stor_min_future untouched
    a.C_stor_P[0, 3], a.C_stor_E[0, 3] = 5.0, 10.0
    o.W_stor_min_future[0, 3] = 0.0
    o.W_stor_max_future[0, 3] = 2.0
    o.W_rolling_deficits[0] = 1.6  # needs 2.5 GW charge at rt_eff = 0.64 -> adds 2.0 GWh stored
    assert bool(SetupPrechargePools(sol, 0)) is True
    FillPrechargers(sol, 0, 0, 2.5)
    assert o.W_stor_max_future[0, 3] == pytest.approx(4.0, abs=1e-5)
    assert o.W_stor_min_future[0, 3] == pytest.approx(0.0, abs=1e-5)

    # Part 2: Tier s=3 has 5 GW unused power but 0 energy headroom (full);
    # tier s=1 has 0 unused power (discharging at max) but 10 GWh energy headroom.
    # Neither tier can deliver additional energy at t=1 -> rolling deficit must remain 0.
    o.W_rolling_deficits[0] = 0.0
    a.C_stor_P[0, 3], a.C_stor_E[0, 3] = 5.0, 10.0
    o.P_discharge[1, 0, 3] = 0.0
    o.W_stor_max_future[0, 3] = 10.0

    a.C_stor_P[0, 1], a.C_stor_E[0, 1] = 4.0, 20.0
    o.P_discharge[1, 0, 1] = 4.0
    o.W_stor_max_future[0, 1] = 10.0

    o.P_deficit[1, 0] = 5.0
    assert bool(UpdateRollingDeficits(sol, 1)) is False
    assert o.W_rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)


def test_two_part_baseload_nuclear_and_initial_soc(make_solution):
    """
    Verifies Option 2b (two-part baseload nuclear: must-run floor + k=0 flexible band)
    and configurable initial_soc (Init_soc_stor / Init_soc_hyd):
    1. reset_operations initializes Soc0_stor and Soc0_hyd from Init_soc_stor / Init_soc_hyd.
    2. init_mnetload subtracts the must-run floor (C_nuke * Avail_nuke * Min_nuke).
    3. ForwardPassPeak dispatches flexible nuclear (k=0) ahead of OCGT (k=3).
    4. CalculateCost bills total nuclear (floor + k=0) apportioned between new nuclear and LTE.
    5. prep_solution_for_postprocessing reconstructs P_nuke = floor + P_peak[:, :, 0].
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations

    # Configurable initial SOC: 1.0 for B2 (s=3), 0.75 for seasonal hydro (h=1)
    s.Init_soc_stor[0, 3] = 1.0
    s.Init_soc_hyd[0, 1] = 0.75
    a.C_stor_E[0, 3] = 4.0
    a.C_hyd_E[0, 1] = 8.0

    # Nuclear: 10.0 GW total (8.0 new + 2.0 LTE), availability=0.95, min_operating=0.5
    # -> must-run floor = 5.0 GW (0.5 * 10.0), flexible band (m=0) = 4.5 GW ((0.95 - 0.5) * 10.0)
    a.C_nuke[0] = 10.0
    a.C_nlte[0] = 2.0
    s.Avail_base[0, 0] = 0.95
    s.Min_base[0, 0] = 0.5
    a.C_base_floor[0, 0] = 5.0
    a.C_base_flex[0, 0] = 4.5
    a.C_peak[0, 2] = 5.0  # OCGT
    s.costs.V_nuke[0] = 40.0
    s.costs.V_nlte[0] = 30.0
    s.mean_annual_demand_mwh = 1.0

    # t=0: load = 5.0 GW (met exactly by must-run floor -> 0 flex nuclear, 0 OCGT)
    # t=1: load = 11.50 GW (5.0 floor + 4.5 flex nuclear + 2.0 OCGT)
    s.P_netload_ror[0, 0] = 5.0
    s.P_netload_ror[1, 0] = 11.50

    reset_operations(o, s, a)
    assert o.Soc0_stor[0, 3] == pytest.approx(4.0, abs=1e-5)
    assert o.Soc0_hyd[0, 1] == pytest.approx(6.0, abs=1e-5)
    assert o.P_netload[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert o.P_netload[1, 0] == pytest.approx(6.50, abs=1e-5)

    Simulate(sol)
    assert sol.feasible is True
    assert o.P_base_flex[0, 0, 0] == pytest.approx(0.0, abs=1e-5)
    assert o.P_base_flex[1, 0, 0] == pytest.approx(4.5, abs=1e-5)
    assert o.P_peak[1, 0, 2] == pytest.approx(2.0, abs=1e-5)

    CalculateCost(sol)
    sol.evaluated = True
    # Total nuclear = 2 * 5.0 (floor) + 4.5 (flex) = 14.5 -> 80% new (11.6), 20% LTE (2.9)
    assert sol.nodal_energy[0, 4] == pytest.approx(11.6, abs=1e-4)
    assert sol.nodal_energy[0, 5] == pytest.approx(2.9, abs=1e-4)
    assert sol.nodal_energy[0, 8] == pytest.approx(2.0, abs=1e-4)
    assert sol.total_annual_cost == pytest.approx(11.6 * 40.0 + 2.9 * 30.0, abs=1e-3)

    prep_solution_for_postprocessing(sol)
    assert o.P_nuke[0, 0] == pytest.approx(5.0, abs=1e-5)
    assert o.P_nuke[1, 0] == pytest.approx(9.50, abs=1e-5)


def test_reverse_pass_hydro_respects_discharge_efficiency(make_solution):
    """
    Verifies ReversePassHydro scales W_hyd_min_future donor headroom and depletion by Eff_hyd_dis.
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0
    s.Eff_hyd_dis[:] = 0.8

    # Hydro h=1 has 2.0 GWh stored water (deliverable = 2.0 * 0.8 = 1.6 GW) and 5.0 GW turbine capacity
    a.C_hyd_P[0, 1], a.C_hyd_E[0, 1], o.Soc0_hyd[0, 1] = 5.0, 20.0, 2.0
    # Battery s=3 has 3.0 GW / 3.0 GWh empty at t=0
    a.C_stor_P[0, 3], a.C_stor_E[0, 3], o.Soc0_stor[0, 3] = 3.0, 3.0, 0.0

    # t=0: zero netload; t=1: 6.0 GW netload -> hydro discharges its full 1.6 GW at t=1 during forward pass?
    # Keep t=0 idle and give hydro 2.0 GWh leftover after t=1 by setting C_hyd_P = 1.2 GW:
    # At t=1 forward pass: hydro outputs 1.2 GW (depletes 1.2 / 0.8 = 1.5 GWh -> Soc_hyd[1] = 0.5 GWh left -> 0.4 GW deliverable at t=0)
    a.C_hyd_P[0, 1] = 1.2
    o.P_netload[0, 0] = 0.0
    o.P_netload[1, 0] = 2.0

    ForwardPassRenewables(sol)
    assert o.P_hyd[1, 0, 1] == pytest.approx(1.2, abs=1e-5)
    assert o.Soc_hyd[1, 0, 1] == pytest.approx(0.5, abs=1e-5)
    assert o.P_deficit[1, 0] == pytest.approx(0.8, abs=1e-5)

    ReversePassHydro(sol)
    UpdateDynamics(sol)

    # At t=0, hydro had 0.5 GWh future min SOC -> can only donate 0.5 * 0.8 = 0.4 GW into battery precharge
    assert o.P_hyd[0, 0, 1] == pytest.approx(0.4, abs=1e-5)
    assert o.P_charge[0, 0, 3] == pytest.approx(0.4, abs=1e-5)
    assert o.Soc_hyd[1, 0, 1] == pytest.approx(0.0, abs=1e-5)
    assert o.P_deficit[1, 0] == pytest.approx(0.4, abs=1e-5)


def test_asymmetric_soc_cost_adjustment_and_cross_storage_pooling(make_solution):
    """
    Verifies CalculateCost, EvaluateTensorFromDetails, and cost_uncertainty:
    1. Pools deliverable electrical GWh across non-chargeable hydro (Eff_hyd_dis) and chargeable storage (Eff_stor_dis).
    2. Applies 3.0x LCOE debit on net drawdown and 0.25x LCOE credit on net surplus.
    """
    from firm_ce.analysis.cost_uncertainty import MCConfig, _summarise, build_component_matrix
    import numpy as np

    sol = make_solution(intervals=2, nodes=2, lines=[], resolution=1.0, years=1)
    s, a, o = sol.static, sol.assets, sol.operations

    s.Eff_stor_dis[:] = 0.8
    s.Eff_hyd_dis[:] = 0.5
    s.legacy_costs = 100_000.0  # $100k/yr baseline cost
    s.mean_annual_demand_mwh = 10_000.0  # 10,000 MWh/yr (= 10 GWh horizon demand) -> base LCOE = $10/MWh
    s.years_float = 1.0

    # Case 1: Cross-storage offset -> Hydro draws down 2.0 GWh water (-1.0 GWh deliverable at eff=0.5),
    # while Battery at Node 1 gains 1.25 GWh stored (+1.0 GWh deliverable at eff=0.8) -> net delta = 0.0
    o.Soc0_hyd[0, 1] = 4.0
    o.Soc_hyd[1, 0, 1] = 2.0
    o.Soc0_stor[1, 2] = 1.0
    o.Soc_stor[1, 1, 2] = 2.25

    CalculateCost(sol)
    assert sol.net_soc_delta_gwh == pytest.approx(0.0, abs=1e-6)
    assert sol.soc_cost_multiplier == pytest.approx(1.0, abs=1e-6)
    assert sol.lcoe == pytest.approx(10.0, abs=1e-5)

    # Case 2: Net drawdown of -1.0 GWh (-1,000 MWh = -10% of 10,000 MWh demand)
    # -> multiplier = 1 + 3.0 * 0.10 = 1.30 -> LCOE = $13.0/MWh
    o.Soc_stor[1, 1, 2] = 1.0  # zero battery delta, leaving -1.0 GWh hydro deliverable delta
    CalculateCost(sol)
    assert sol.net_soc_delta_gwh == pytest.approx(-1.0, abs=1e-6)
    assert sol.soc_cost_multiplier == pytest.approx(1.30, abs=1e-6)
    assert sol.total_annual_cost == pytest.approx(130_000.0, abs=1e-2)
    assert sol.lcoe == pytest.approx(13.0, abs=1e-5)

    details = np.zeros(10, dtype=sol.x.dtype)
    ExtractDetailsTensor(sol, details)
    lcoe_from_det, _pen = EvaluateTensorFromDetails(sol.x, s, details)
    assert lcoe_from_det == pytest.approx(13.0, abs=1e-5)

    comp, _gidx, _gnames = build_component_matrix([_summarise(sol)], s, MCConfig())
    assert comp.sum() == pytest.approx(sol.total_annual_cost, rel=1e-6)

    # Case 3: Net surplus of +2.0 GWh (+2,000 MWh = +20% of 10,000 MWh demand)
    # -> multiplier = 1 - 0.25 * 0.20 = 0.95 -> LCOE = $9.50/MWh
    o.Soc_hyd[1, 0, 1] = 4.0  # zero hydro delta
    o.Soc_stor[1, 1, 2] = 3.5  # +2.5 GWh stored * 0.8 = +2.0 GWh deliverable
    CalculateCost(sol)
    assert sol.net_soc_delta_gwh == pytest.approx(2.0, abs=1e-6)
    assert sol.soc_cost_multiplier == pytest.approx(0.95, abs=1e-6)
    assert sol.total_annual_cost == pytest.approx(95_000.0, abs=1e-2)
    assert sol.lcoe == pytest.approx(9.5, abs=1e-5)

    ExtractDetailsTensor(sol, details)
    lcoe_from_det_surplus, _ = EvaluateTensorFromDetails(sol.x, s, details)
    assert lcoe_from_det_surplus == pytest.approx(9.5, abs=1e-5)


def test_extract_energy_space_tensor_grouping(make_solution):
    """
    Verifies ExtractEnergySpaceTensor projects the 14 granular nodal_energy columns
    across AGG_TECH_GROUP (data-driven via static.energy_tech_group_map),
    AGG_UNIT_TYPE (14 granular components), AGG_NODE, and AGG_NONE under both
    absolute and relative norms, including custom tech_group remapping.
    """
    import numpy as np
    from firm_ce.tensor.solution import (
        AGG_NODE,
        AGG_NONE,
        AGG_TECH_GROUP,
        AGG_UNIT_TYPE,
        ExtractEnergySpaceTensor,
        N_ENERGY_COMPONENTS,
        NORM_ABSOLUTE,
        NORM_RELATIVE,
    )

    assert N_ENERGY_COMPONENTS == 14
    sol = make_solution(intervals=2, nodes=2, resolution=1.0)
    dtype = sol.x.dtype
    n_tg = int(sol.static.N_energy_tech_groups)
    assert n_tg == 10

    # Populate all 14 raw columns at nodes 0 and 1
    # [pfix, psat, offw, onsw, nuke, nlte, biom, biog, ocgt, phes_dis, b4_dis, b2_dis, curtail, trans]
    raw_n0 = np.array(
        [10.0, 20.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
        dtype=dtype,
    )
    raw_n1 = np.array(
        [1.0, 2.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0],
        dtype=dtype,
    )
    sol.nodal_energy[0, :] = raw_n0
    sol.nodal_energy[1, :] = raw_n1

    nodal_demand = np.array([100.0, 300.0], dtype=dtype)  # total = 400.0
    expected_tg_n0 = np.array([30.0, 3.0, 4.0, 11.0, 15.0, 9.0, 10.0, 23.0, 13.0, 14.0], dtype=dtype)
    expected_tg_n1 = np.array([3.0, 30.0, 40.0, 110.0, 150.0, 90.0, 100.0, 230.0, 130.0, 140.0], dtype=dtype)

    # 1. AGG_TECH_GROUP + NORM_ABSOLUTE (10 default groups)
    out_tg_abs = np.zeros(n_tg, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_ABSOLUTE, AGG_TECH_GROUP, out_tg_abs)
    assert out_tg_abs == pytest.approx((expected_tg_n0 + expected_tg_n1) / 400.0, rel=1e-5)

    # 2. AGG_TECH_GROUP + NORM_RELATIVE (10 default groups)
    out_tg_rel = np.zeros(n_tg, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_RELATIVE, AGG_TECH_GROUP, out_tg_rel)
    assert out_tg_rel == pytest.approx(0.5 * (expected_tg_n0 / 100.0 + expected_tg_n1 / 300.0), rel=1e-5)

    # 3. AGG_TECH_GROUP with custom remapping (merge offw + onsw into one wind group -> 9 groups)
    sol.static.energy_tech_group_map = np.array(
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 8], dtype=sol.static.energy_tech_group_map.dtype
    )
    out_custom = np.zeros(9, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_ABSOLUTE, AGG_TECH_GROUP, out_custom)
    expected_custom_n0 = np.array([30.0, 7.0, 11.0, 15.0, 9.0, 10.0, 23.0, 13.0, 14.0], dtype=dtype)
    expected_custom_n1 = np.array([3.0, 70.0, 110.0, 150.0, 90.0, 100.0, 230.0, 130.0, 140.0], dtype=dtype)
    assert out_custom == pytest.approx((expected_custom_n0 + expected_custom_n1) / 400.0, rel=1e-5)

    # 4. AGG_UNIT_TYPE + NORM_ABSOLUTE (14 components)
    out_ut_abs = np.zeros(N_ENERGY_COMPONENTS, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_ABSOLUTE, AGG_UNIT_TYPE, out_ut_abs)
    assert out_ut_abs == pytest.approx((raw_n0 + raw_n1) / 400.0, rel=1e-5)

    # 5. AGG_UNIT_TYPE + NORM_RELATIVE (14 components)
    out_ut_rel = np.zeros(N_ENERGY_COMPONENTS, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_RELATIVE, AGG_UNIT_TYPE, out_ut_rel)
    assert out_ut_rel == pytest.approx(0.5 * (raw_n0 / 100.0 + raw_n1 / 300.0), rel=1e-5)

    # 6. AGG_NODE + NORM_ABSOLUTE
    out_node_abs = np.zeros(2, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_ABSOLUTE, AGG_NODE, out_node_abs)
    assert out_node_abs == pytest.approx(np.array([raw_n0.sum(), raw_n1.sum()]) / 400.0, rel=1e-5)

    # 7. AGG_NONE + NORM_RELATIVE (2 * 14 components)
    out_none_rel = np.zeros(2 * N_ENERGY_COMPONENTS, dtype=dtype)
    ExtractEnergySpaceTensor(sol, nodal_demand, NORM_RELATIVE, AGG_NONE, out_none_rel)
    assert out_none_rel[:N_ENERGY_COMPONENTS] == pytest.approx(raw_n0 / 100.0, rel=1e-5)
    assert out_none_rel[N_ENERGY_COMPONENTS:] == pytest.approx(raw_n1 / 300.0, rel=1e-5)
