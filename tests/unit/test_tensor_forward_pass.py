import pytest

from firm_ce.tensor.dynamics import (
    GetLongDurSurplust,
    GetShortDurSurplust,
    ResetAnnualBudgets,
    UpdateLocalCharge,
)
from firm_ce.tensor.forward_pass import (
    ForwardPassBaseload,
    ForwardPassPeak,
    ForwardPassRenewables,
    GetForwardStorageHeadroom,
    LocalDispatchBaseloadTier,
    LocalDispatchPeakTier,
    NetworkDispatchBaseloadTier,
    NetworkDispatchPeakTier,
)


def test_get_forward_storage_headroom(make_solution):
    """Verifies forward storage charging headroom accounts for prev_soc, inflows, and active charge."""
    sol = make_solution(intervals=1, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8
    s.Eff_stor_dis[:] = 0.8

    # Open-loop PHES (s=0): E = 10.0, P = 5.0, init_soc = 6.0, inflow = 2.4 -> free E = 1.6 -> max_e_p = 2.0 GW
    # Already charging 0.5 GW -> remaining power = 4.5, remaining energy power = (10 - (8.4 + 0.4))/0.8 = 1.5 GW
    a.C_stor_E[0, 0] = 10.0
    a.C_stor_P[0, 0] = 5.0
    o.Soc0_stor[0, 0] = 6.0
    s.Infl_phes[0, 0] = 2.4
    o.P_charge[0, 0, 0] = 0.5

    assert GetForwardStorageHeadroom(sol, 0, 0) == pytest.approx(1.5, abs=1e-5)


def test_local_and_network_dispatch_peak_tier(make_solution):
    """Verifies LocalDispatchPeakTier dispatches local capacity and NetworkDispatchPeakTier transmits neighbour capacity."""
    # Node 0 -> Node 1 line with eff = 0.8, cap = 10.0
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.8, 10.0)])
    s, a, o = sol.static, sol.assets, sol.operations

    # Biomass (k=0): Node 0 has 5.0 GW spare, Node 1 has 2.0 GW local capacity and 4.4 GW deficit
    a.C_peak[0, 0] = 5.0
    a.C_peak[1, 0] = 2.0
    s.B_peak[0, 0] = 100.0
    ResetAnnualBudgets(sol)

    o.P_deficit[0, 1] = 4.4

    still_has_def = LocalDispatchPeakTier(sol, 0, 0)
    assert still_has_def is True
    assert o.P_peak[0, 1, 0] == pytest.approx(2.0, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(2.4, abs=1e-5)

    # Network dispatch of tier 0: Node 1 needs 2.4 GW -> Node 0 must send 2.4 / 0.8 = 3.0 GW
    NetworkDispatchPeakTier(sol, 0, 0)
    assert o.P_peak[0, 0, 0] == pytest.approx(3.0, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(0.0, abs=1e-5)


def test_local_and_network_dispatch_baseload_tier_and_forward_pass(make_solution):
    """Verifies LocalDispatchBaseloadTier, NetworkDispatchBaseloadTier (with line losses), and ForwardPassBaseload."""
    sol = make_solution(intervals=2, nodes=2, lines=[(0, 1, 0.8, 10.0)])
    a, o = sol.assets, sol.operations

    # Node 0 has 5.0 GW flexible baseload (m=0); Node 1 has 2.0 GW local flexible baseload
    a.C_base_flex[0, 0] = 5.0
    a.C_base_flex[1, 0] = 2.0

    # t=0: direct local + network tier test (Node 1 deficit = 4.4 GW -> 2.0 local + 2.4/0.8 = 3.0 from Node 0)
    o.P_deficit[0, 1] = 4.4
    assert bool(LocalDispatchBaseloadTier(sol, 0, 0)) is True
    assert o.P_base_flex[0, 1, 0] == pytest.approx(2.0, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(2.4, abs=1e-5)

    NetworkDispatchBaseloadTier(sol, 0, 0)
    assert o.P_base_flex[0, 0, 0] == pytest.approx(3.0, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(0.0, abs=1e-5)

    # t=1: end-to-end ForwardPassBaseload (Node 1 deficit = 3.6 GW -> 2.0 local + 1.6/0.8 = 2.0 from Node 0)
    o.P_netload[1, 1] = 3.6
    o.P_deficit[1, 1] = 3.6
    ForwardPassBaseload(sol)
    assert o.P_base_flex[1, 1, 0] == pytest.approx(2.0, abs=1e-5)
    assert o.P_base_flex[1, 0, 0] == pytest.approx(2.0, abs=1e-5)
    assert o.P_deficit[1, 1] == pytest.approx(0.0, abs=1e-5)


def test_forward_pass_renewables_step_sequence(make_solution):
    """
    Verifies the chronological step hierarchy in ForwardPassRenewables:
    1. t=0: Node 0 has surplus (-4.0) and local battery; Node 1 has deficit (+1.8).
       Line 0->1 (eff=0.9) transmits 2.0 from N0 to N1 (meeting N1's 1.8 deficit) BEFORE N0 charges its own battery.
       N0's remaining 2.0 surplus charges N0's 2h battery (1.5 GW cap) and exports the remaining 0.5 GW to charge N1's battery.
    2. t=1: Node 1 has a deficit (+2.7) and no local reserves; it draws first from N0's short-duration B2 reserve
       before touching N0's long-duration PHES reserve.
    """
    sol = make_solution(intervals=2, nodes=2, lines=[(0, 1, 0.9, 10.0)], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0

    # Node 0: B2 (s=3) P=1.5, E=4.0, init=0.0; CLPHES (s=1) P=5.0, E=20.0, init=20.0 (full so it doesn't charge at t=0)
    a.C_stor_P[0, 3], a.C_stor_E[0, 3], o.Soc0_stor[0, 3] = 1.5, 4.0, 0.0
    a.C_stor_P[0, 1], a.C_stor_E[0, 1], o.Soc0_stor[0, 1] = 5.0, 20.0, 20.0
    # Node 1: B2 (s=3) P=2.0, E=4.0, init=0.0
    a.C_stor_P[1, 3], a.C_stor_E[1, 3], o.Soc0_stor[1, 3] = 2.0, 4.0, 0.0

    # Interval 0: N0 netload = -4.0 (surplus), N1 netload = +1.8 (deficit)
    o.P_netload[0, 0] = -4.0
    o.P_netload[0, 1] = 1.8

    # Interval 1: N0 netload = 0.0, N1 netload = +2.7 (deficit)
    o.P_netload[1, 0] = 0.0
    o.P_netload[1, 1] = 2.7

    ForwardPassRenewables(sol)

    # Check t=0:
    # 1. N0 sends 2.0 to N1 to cover 1.8 deficit.
    # 2. N0 charges local B2 at max power 1.5 GW (Soc_stor[0, 0, 3] = 1.5).
    # 3. N0 sends remaining 0.5 surplus to N1, which receives 0.45 and charges N1's B2 (Soc_stor[0, 1, 3] = 0.45).
    assert o.P_charge[0, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_charge[0, 1, 3] == pytest.approx(0.45, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert o.P_curtail[0, 0] == pytest.approx(0.0, abs=1e-5)

    # Check t=1:
    # N1 has 2.7 deficit. First it discharges its own local B2 (0.45 GWh -> leaves 2.25 deficit).
    # Next it imports short-duration reserve from N0's B2 (1.5 GW sent -> 1.35 received at N1 -> leaves 0.90 deficit).
    # Next it imports long-duration reserve from N0's CLPHES (1.0 GW sent -> 0.90 received at N1 -> 0 deficit).
    assert o.P_discharge[1, 1, 3] == pytest.approx(0.45, abs=1e-5)
    assert o.P_discharge[1, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.P_discharge[1, 0, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.P_deficit[1, 1] == pytest.approx(0.0, abs=1e-5)


def test_forward_pass_peak_merit_order(make_solution):
    """
    Verifies ForwardPassPeak dispatches in strict 6-step merit order:
    local biomass -> network biomass -> local biogas -> network biogas -> local OCGT -> network OCGT.
    """
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 1.0, 20.0)])  # eff = 1.0 for clean arithmetic
    s, a, o = sol.static, sol.assets, sol.operations

    # Node 1 has a deficit of 5.5 GW; each of the 6 tiers across N1 (local) and N0 (neighbour) has 1.0 GW capacity
    for k in range(3):
        a.C_peak[1, k] = 1.0  # local at Node 1
        a.C_peak[0, k] = 1.0  # neighbour at Node 0
    s.B_peak[0, 0] = 100.0
    s.B_peak[0, 1] = 100.0
    ResetAnnualBudgets(sol)

    o.P_netload[0, 1] = 5.5
    o.P_deficit[0, 1] = 5.5

    ForwardPassPeak(sol)

    # Tiers 1..5 (local biom, net biom, local biog, net biog, local gas) dispatch full 1.0 GW each;
    # Tier 6 (net gas at Node 0) dispatches the remaining 0.5 GW.
    assert o.P_peak[0, 1, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 1, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 0, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 1, 2] == pytest.approx(1.0, abs=1e-5)
    assert o.P_peak[0, 0, 2] == pytest.approx(0.5, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(0.0, abs=1e-5)


def test_forward_pass_charge_discharge_mutual_exclusion(make_solution):
    """
    Regression test for Pass 1 charge-discharge mutual exclusion:
    - GetShortDurSurplust / GetLongDurSurplust must exclude storage tiers currently charging (P_charge > TOLERANCE).
    - GetForwardStorageHeadroom must return 0 for nodes in deficit and exclude tiers currently discharging.
    - UpdateLocalCharge must not charge a storage tier that is already discharging in the same interval.
    """
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 1.0, 10.0)], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 1.0

    # Node 0: B2 (s=3) and CLPHES (s=1) have stored energy, but B2 is actively charging
    a.C_stor_P[0, 3], a.C_stor_E[0, 3], o.Soc0_stor[0, 3] = 4.0, 10.0, 5.0
    a.C_stor_P[0, 2], a.C_stor_E[0, 2], o.Soc0_stor[0, 2] = 3.0, 10.0, 5.0
    a.C_stor_P[0, 1], a.C_stor_E[0, 1], o.Soc0_stor[0, 1] = 5.0, 20.0, 10.0
    o.P_charge[0, 0, 3] = 1.0
    o.P_charge[0, 0, 1] = 2.0

    buf = o.W_surplus
    # Short-duration surplus should only count B4 (3.0 GW) and skip charging B2
    assert GetShortDurSurplust(sol, 0, buf) is True
    assert buf[0] == pytest.approx(3.0, abs=1e-5)
    # Long-duration surplus should skip charging CLPHES -> 0.0 GW
    assert GetLongDurSurplust(sol, 0, buf) is False
    assert buf[0] == pytest.approx(0.0, abs=1e-5)

    # Node 1: B2 (s=3) is discharging (2.0 GW), B4 (s=2) is idle with 3.0 GW charging headroom
    a.C_stor_P[1, 3], a.C_stor_E[1, 3], o.Soc0_stor[1, 3] = 4.0, 10.0, 5.0
    a.C_stor_P[1, 2], a.C_stor_E[1, 2], o.Soc0_stor[1, 2] = 3.0, 10.0, 5.0
    o.P_discharge[0, 1, 3] = 2.0

    # When Node 1 is in deficit, charging headroom must be 0
    o.P_deficit[0, 1] = 1.0
    assert GetForwardStorageHeadroom(sol, 0, 1) == pytest.approx(0.0, abs=1e-5)

    # When Node 1 is not in deficit, headroom excludes discharging B2 and only counts B4 (3.0 GW)
    o.P_deficit[0, 1] = 0.0
    assert GetForwardStorageHeadroom(sol, 0, 1) == pytest.approx(3.0, abs=1e-5)

    # UpdateLocalCharge must skip discharging B2 (s=3) and charge B4 (s=2) instead
    o.P_unbalanced[0, 1] = 0.0  # unbal after subtracting P_discharge[0,1,3]=2.0 is -2.0
    UpdateLocalCharge(sol, 0)
    assert o.P_charge[0, 1, 3] == pytest.approx(0.0, abs=1e-5)
    assert o.P_charge[0, 1, 2] == pytest.approx(2.0, abs=1e-5)
