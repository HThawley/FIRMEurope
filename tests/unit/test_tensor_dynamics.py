import pytest

from firm_ce.tensor.dynamics import (
    CommitTrickle,
    DispatchBaseload,
    DispatchPeak,
    GetBaseloadHeadroom,
    GetHydroMinGen,
    GetLongDurSurplust,
    GetNaiveCurtailDeficit,
    GetPeakHeadroom,
    GetPhesMinGen,
    GetShortDurSurplust,
    GetTotalBaseloadHeadroomBound,
    GetTotalPeakHeadroomBound,
    ResetAnnualBudgets,
    UpdateLocalCharge,
    UpdateLocalChargeDischarge,
    UpdateLocalDischarge,
    UpdateSOCt,
    UpdateUnbalancedt,
)
from firm_ce.tensor.entities.operations import init_mnetload


def test_init_mnetload(make_solution):
    """Verifies vectorised netload calculation with VRE, nuclear, RoR, and internal loss."""
    sol = make_solution(intervals=2, nodes=1, lines=[])
    s, a, o = sol.static, sol.assets, sol.operations

    # Demand = 9.0 GW, internal_loss = 0.10 -> gross demand = 10.0 GW
    # RoR = 1.0 GW -> P_netload_ror = 9.0 GW
    s.P_netload_ror[0, 0] = 9.0
    s.P_netload_ror[1, 0] = 5.0

    a.C_pfix[0], s.Cf_pfix[0, 0], s.Cf_pfix[1, 0] = 2.0, 0.5, 0.0      # 1.0, 0.0
    a.C_psat[0], s.Cf_psat[0, 0], s.Cf_psat[1, 0] = 4.0, 0.25, 0.5     # 1.0, 2.0
    a.C_offw[0], s.Cf_offw[0, 0], s.Cf_offw[1, 0] = 3.0, 0.5, 1.0      # 1.5, 3.0
    a.C_onsw[0], s.Cf_onsw[0, 0], s.Cf_onsw[1, 0] = 2.0, 0.25, 0.5     # 0.5, 1.0
    a.C_base_floor[0, 0] = 1.8                                         # 1.8, 1.8

    init_mnetload(o.P_netload, s, a)

    # t=0: 9.0 - (1.0 + 1.0 + 1.5 + 0.5 + 1.8) = 3.2
    # t=1: 5.0 - (0.0 + 2.0 + 3.0 + 1.0 + 1.8) = -2.8
    assert o.P_netload[0, 0] == pytest.approx(3.2, abs=1e-5)
    assert o.P_netload[1, 0] == pytest.approx(-2.8, abs=1e-5)


def test_get_hydro_and_phes_min_gen(make_solution):
    """Verifies must-run overflow floor calculation for hydro and open-loop PHES."""
    sol = make_solution(intervals=1, nodes=1, lines=[], resolution=2.0)
    s, a, o = sol.static, sol.assets, sol.operations

    # Hydro h=0: capacity E = 10 GWh, P = 3 GW, prev_soc = 8 GWh, dis_eff = 0.8
    a.C_hyd_E[0, 0] = 10.0
    a.C_hyd_P[0, 0] = 3.0
    o.Soc0_hyd[0, 0] = 8.0
    s.Eff_hyd_dis[0] = 0.8

    # Case 1: Inflow = 1.5 GWh -> total 9.5 <= 10.0 -> min gen = 0
    s.Infl_hyd[0, 0, 0] = 1.5
    assert GetHydroMinGen(sol, 0, 0, 0) == pytest.approx(0.0, abs=1e-6)

    # Case 2: Inflow = 6.0 GWh -> excess = 4.0 GWh -> power = 4.0 * 0.8 / 2.0 = 1.6 GW (<= 3.0 GW cap)
    s.Infl_hyd[0, 0, 0] = 6.0
    assert GetHydroMinGen(sol, 0, 0, 0) == pytest.approx(1.6, abs=1e-5)

    # Case 3: Inflow = 12.0 GWh -> excess = 10.0 GWh -> power = 10.0 * 0.8 / 2.0 = 4.0 GW -> capped at C_hyd_P = 3.0 GW
    s.Infl_hyd[0, 0, 0] = 12.0
    assert GetHydroMinGen(sol, 0, 0, 0) == pytest.approx(3.0, abs=1e-5)

    # Open-loop PHES (s=0): capacity E = 20 GWh, P = 5 GW, prev_soc = 18 GWh, dis_eff = 0.8
    a.C_stor_E[0, 0] = 20.0
    a.C_stor_P[0, 0] = 5.0
    o.Soc0_stor[0, 0] = 18.0
    s.Eff_stor_dis[0] = 0.8
    s.Infl_phes[0, 0] = 6.0  # excess = 4.0 GWh -> power = 4.0 * 0.8 / 2.0 = 1.6 GW
    assert GetPhesMinGen(sol, 0, 0) == pytest.approx(1.6, abs=1e-5)


def test_get_naive_curtail_deficit(make_solution):
    """Verifies must-run deduction and partitioning into P_deficit and P_curtail."""
    sol = make_solution(intervals=1, nodes=2, lines=[])
    s, a, o = sol.static, sol.assets, sol.operations

    # Node 0: netload = 5.0, pondage excess = 1.5 GWh * eff 1.0 = 1.5 GW -> deficit = 3.5
    s.Eff_hyd_dis[:] = 1.0
    o.P_netload[0, 0] = 5.0
    a.C_hyd_E[0, 0], a.C_hyd_P[0, 0], o.Soc0_hyd[0, 0], s.Infl_hyd[0, 0, 0] = 10.0, 5.0, 9.0, 2.5

    # Node 1: netload = -2.0, no must-run -> curtail = 2.0
    o.P_netload[0, 1] = -2.0

    UpdateUnbalancedt(sol, 0)
    GetNaiveCurtailDeficit(sol, 0)

    assert o.P_hyd[0, 0, 0] == pytest.approx(1.5, abs=1e-5)
    assert o.P_deficit[0, 0] == pytest.approx(3.5, abs=1e-5)
    assert o.P_curtail[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert o.P_deficit[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert o.P_curtail[0, 1] == pytest.approx(2.0, abs=1e-5)
    assert o.W_has_deficit is True
    assert o.W_has_curtail is True


def test_update_local_charge_merit_order(make_solution):
    """Verifies local surplus charges shortest-duration storage first (s=3 -> 2 -> 1 -> 0)."""
    sol = make_solution(intervals=1, nodes=1, lines=[])
    s, a, o = sol.static, sol.assets, sol.operations

    # Set charge efficiency to 0.8 for all tiers
    s.Eff_stor_chg[:] = 0.8
    # Give each tier P = 2.0 GW, E = 10.0 GWh, prev_soc = 9.2 GWh (so energy cap = (10 - 9.2) / 0.8 = 1.0 GW for s=3)
    for tier in range(4):
        a.C_stor_P[0, tier] = 2.0
        a.C_stor_E[0, tier] = 10.0
        o.Soc0_stor[0, tier] = 0.0
    # Constrain s=3 by energy to 1.0 GW charging; s=2 constrained by power to 2.0 GW; s=1 gets remaining 0.5 GW
    o.Soc0_stor[0, 3] = 9.2

    o.P_unbalanced[0, 0] = -3.5
    UpdateLocalCharge(sol, 0)

    assert o.P_charge[0, 0, 3] == pytest.approx(1.0, abs=1e-5)  # bess2h energy-limited
    assert o.P_charge[0, 0, 2] == pytest.approx(2.0, abs=1e-5)  # bess4h power-limited
    assert o.P_charge[0, 0, 1] == pytest.approx(0.5, abs=1e-5)  # clphes absorbs remainder
    assert o.P_charge[0, 0, 0] == pytest.approx(0.0, abs=1e-5)  # olphes untouched
    assert o.P_curtail[0, 0] == pytest.approx(0.0, abs=1e-5)


def test_update_local_discharge_merit_order(make_solution):
    """
    Verifies local deficit discharges in exact merit order:
    pondage (h=0) -> bess2h (s=3) -> bess4h (s=2) -> clphes (s=1) -> olphes (s=0) -> reservoir (h=1).
    """
    sol = make_solution(intervals=1, nodes=1, lines=[])
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_dis[:] = 1.0
    s.Eff_hyd_dis[:] = 1.0

    # Give each of the 6 tiers 1.0 GW of available discharge capability
    a.C_hyd_P[0, 0], a.C_hyd_E[0, 0], o.Soc0_hyd[0, 0] = 1.0, 10.0, 5.0
    for tier in range(4):
        a.C_stor_P[0, tier] = 1.0
        a.C_stor_E[0, tier] = 10.0
        o.Soc0_stor[0, tier] = 5.0
    a.C_hyd_P[0, 1], a.C_hyd_E[0, 1], o.Soc0_hyd[0, 1] = 1.0, 10.0, 5.0

    # Deficit of 5.4 GW should exhaust h=0, s=3, s=2, s=1, s=0 (1.0 each = 5.0) and draw 0.4 from h=1
    o.P_unbalanced[0, 0] = 5.4
    UpdateLocalChargeDischarge(sol, 0)

    assert o.P_hyd[0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.P_discharge[0, 0, 3] == pytest.approx(1.0, abs=1e-5)
    assert o.P_discharge[0, 0, 2] == pytest.approx(1.0, abs=1e-5)
    assert o.P_discharge[0, 0, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.P_discharge[0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.P_hyd[0, 0, 1] == pytest.approx(0.4, abs=1e-5)
    assert o.P_deficit[0, 0] == pytest.approx(0.0, abs=1e-5)

    # Also verify UpdateLocalDischarge matches
    o.P_unbalanced[0, 0] = 2.5
    UpdateLocalDischarge(sol, 0)
    assert o.P_hyd[0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.P_discharge[0, 0, 3] == pytest.approx(1.0, abs=1e-5)
    assert o.P_discharge[0, 0, 2] == pytest.approx(0.5, abs=1e-5)
    assert o.P_discharge[0, 0, 1] == pytest.approx(0.0, abs=1e-5)
    assert o.P_hyd[0, 0, 1] == pytest.approx(0.0, abs=1e-5)


def test_get_short_and_long_dur_surplus(make_solution):
    """Verifies short-duration (pondage, B2, B4) vs long-duration (reservoir, clphes, olphes) surplus grouping."""
    sol = make_solution(intervals=1, nodes=1, lines=[])
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_dis[:] = 1.0
    s.Eff_hyd_dis[:] = 1.0

    # Short duration: pondage (h=0) = 1.0, B2 (s=3) = 2.0, B4 (s=2) = 3.0 -> sum = 6.0
    a.C_hyd_P[0, 0], o.Soc0_hyd[0, 0] = 1.0, 10.0
    a.C_stor_P[0, 3], o.Soc0_stor[0, 3] = 2.0, 10.0
    a.C_stor_P[0, 2], o.Soc0_stor[0, 2] = 3.0, 10.0

    # Long duration: reservoir (h=1) = 4.0, clphes (s=1) = 5.0, olphes (s=0) = 6.0 -> sum = 15.0
    a.C_hyd_P[0, 1], o.Soc0_hyd[0, 1] = 4.0, 10.0
    a.C_stor_P[0, 1], o.Soc0_stor[0, 1] = 5.0, 10.0
    a.C_stor_P[0, 0], o.Soc0_stor[0, 0] = 6.0, 10.0

    buf = o.W_surplus
    assert GetShortDurSurplust(sol, 0, buf) is True
    assert buf[0] == pytest.approx(6.0, abs=1e-5)

    assert GetLongDurSurplust(sol, 0, buf) is True
    assert buf[0] == pytest.approx(15.0, abs=1e-5)


def test_update_soc_t_and_spillage(make_solution):
    """Verifies SOC accrual and overflow spillage recording for hydro and open-loop PHES."""
    sol = make_solution(intervals=1, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8
    s.Eff_stor_dis[:] = 0.8
    s.Eff_hyd_dis[:] = 0.8

    # Hydro h=0: init = 9.0, inflow = 3.0, discharge = 0.8 GW (draws 0.8 / 0.8 = 1.0 GWh)
    # -> theoretical = 11.0, cap = 10.0 -> spill = 1.0
    a.C_hyd_E[0, 0] = 10.0
    o.Soc0_hyd[0, 0] = 9.0
    s.Infl_hyd[0, 0, 0] = 3.0
    o.P_hyd[0, 0, 0] = 0.8

    # Open-loop PHES s=0: init = 8.0, inflow = 5.0, charge = 0, dis = 0 -> theoretical = 13.0, cap = 10.0 -> spill = 3.0
    a.C_stor_E[0, 0] = 10.0
    o.Soc0_stor[0, 0] = 8.0
    s.Infl_phes[0, 0] = 5.0

    # B2 s=3: init = 2.0, charge = 2.0 (adds 1.6), dis = 0.8 (removes 1.0) -> theoretical = 2.6
    a.C_stor_E[0, 3] = 5.0
    o.Soc0_stor[0, 3] = 2.0
    o.P_charge[0, 0, 3] = 2.0
    o.P_discharge[0, 0, 3] = 0.8

    UpdateSOCt(sol, 0)

    assert o.Soc_hyd[0, 0, 0] == pytest.approx(10.0, abs=1e-5)
    assert o.Spill_hyd[0, 0, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.Soc_stor[0, 0, 0] == pytest.approx(10.0, abs=1e-5)
    assert o.Spill_phes[0, 0] == pytest.approx(3.0, abs=1e-5)
    assert o.Soc_stor[0, 0, 3] == pytest.approx(2.6, abs=1e-5)


def test_commit_trickle_discharges_precharged_storage(make_solution):
    """Verifies CommitTrickle discharges newly pre-charged storage energy into remaining deficits."""
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 1.0
    s.Eff_stor_dis[:] = 0.8

    a.C_stor_P[0, 3] = 3.0
    a.C_stor_E[0, 3] = 6.0
    # After t=0 precharging, Soc_stor[0, 0, 3] has 2.5 GWh stored (deliverable = 2.5 * 0.8 = 2.0 GW)
    o.Soc_stor[0, 0, 3] = 2.5
    # At t=1, node has an unbalanced load (deficit) of 3.5 GW and 0 existing discharge
    o.P_unbalanced[1, 0] = 3.5

    CommitTrickle(sol, 1)

    assert o.P_discharge[1, 0, 3] == pytest.approx(2.0, abs=1e-5)
    assert o.P_deficit[1, 0] == pytest.approx(1.5, abs=1e-5)


def test_commit_trickle_clamps_to_physical_energy_bounds(make_solution):
    """
    Regression test: CommitTrickle must clamp P_charge, P_discharge, and P_hyd to physical
    energy headroom from prev_soc / prev_hyd so UpdateSOCt never produces negative SOC or
    silent over-charging beyond C_E.
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=2.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.Eff_stor_chg[:] = 0.8
    s.Eff_stor_dis[:] = 0.8
    s.Eff_hyd_dis[:] = 0.8

    # s=3 (bess2h): prev_soc = 1.0 GWh -> max_dis = 1.0 * 0.8 / 2.0 = 0.4 GW
    a.C_stor_P[0, 3], a.C_stor_E[0, 3] = 5.0, 10.0
    o.Soc_stor[0, 0, 3] = 1.0
    o.P_discharge[1, 0, 3] = 1.5  # Exceeds max_dis (0.4 GW)

    # s=2 (bess4h): prev_soc = 9.2 GWh, C_E = 10.0 -> max_chg = 0.8 / 0.8 / 2.0 = 0.5 GW
    a.C_stor_P[0, 2], a.C_stor_E[0, 2] = 5.0, 10.0
    o.Soc_stor[0, 0, 2] = 9.2
    o.P_charge[1, 0, 2] = 2.0  # Exceeds max_chg (0.5 GW)

    # h=1 (reservoir): prev_hyd = 0.5 GWh, inflow = 0.25 GWh (0.75 GWh water * 0.8 eff / 2.0 h -> max_hyd = 0.3 GW)
    a.C_hyd_P[0, 1], a.C_hyd_E[0, 1] = 5.0, 50.0
    o.Soc_hyd[0, 0, 1] = 0.5
    s.Infl_hyd[1, 0, 1] = 0.25
    o.P_hyd[1, 0, 1] = 0.8  # Exceeds max_hyd (0.3 GW)

    o.P_unbalanced[1, 0] = 0.0
    CommitTrickle(sol, 1)
    UpdateSOCt(sol, 1)

    assert o.P_discharge[1, 0, 3] == pytest.approx(0.4, abs=1e-5)
    assert o.P_charge[1, 0, 2] == pytest.approx(0.5, abs=1e-5)
    assert o.P_hyd[1, 0, 1] == pytest.approx(0.3, abs=1e-5)
    assert o.Soc_stor[1, 0, 3] == pytest.approx(0.0, abs=1e-5)
    assert o.Soc_stor[1, 0, 2] == pytest.approx(10.0, abs=1e-5)
    assert o.Soc_hyd[1, 0, 1] == pytest.approx(0.0, abs=1e-5)
    # Net nodal balance: 0 + 0.5 - 0.4 - 0.3 = -0.2 -> curtail = 0.2, deficit = 0.0
    assert o.P_curtail[1, 0] == pytest.approx(0.2, abs=1e-5)
    assert o.P_deficit[1, 0] == pytest.approx(0.0, abs=1e-5)


def test_peak_headroom_and_fuel_budget_scaling(make_solution):
    """Verifies GetPeakHeadroom, DispatchPeak, and GetTotalPeakHeadroomBound scale with resolution."""
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=2.0, years=1)
    s, a, o = sol.static, sol.assets, sol.operations

    # Biomass (k=0): P = 5.0 GW, annual budget = 6.0 GWh (with res=2.0h, max power from budget = 3.0 GW)
    # Biogas (k=1): P = 2.0 GW, annual budget = 10.0 GWh (max power = 2.0 GW, power-limited)
    # OCGT (k=2): P = 4.0 GW, availability = 0.9 (max available = 3.6 GW), no budget limit
    a.C_peak[0, 0] = 5.0
    a.C_peak[0, 1] = 2.0
    a.C_peak[0, 2] = 4.0
    s.Avail_peak[0, 2] = 0.9
    s.B_peak[0, 0] = 6.0
    s.B_peak[0, 1] = 10.0
    ResetAnnualBudgets(sol)

    assert GetPeakHeadroom(sol, 0, 0, 0) == pytest.approx(3.0, abs=1e-5)
    assert GetPeakHeadroom(sol, 0, 0, 1) == pytest.approx(2.0, abs=1e-5)
    assert GetPeakHeadroom(sol, 0, 0, 2) == pytest.approx(3.6, abs=1e-5)

    # Dispatch 2.0 GW of biomass (k=0) at t=0 for 2.0 hours -> consumes 4.0 GWh, leaving 2.0 GWh (1.0 GW headroom)
    DispatchPeak(sol, 0, 0, 0, 2.0)
    assert o.W_rem_peak_budget[0, 0] == pytest.approx(2.0, abs=1e-5)
    assert GetPeakHeadroom(sol, 1, 0, 0) == pytest.approx(1.0, abs=1e-5)

    # Total peak headroom bound across 2 intervals (res=2.0h):
    # Gas: 3.6 GW * 2 intervals * 2.0h = 14.4 GWh
    # Biomass: min((5.0*2 - 2.0)*2.0 = 16.0 GWh, remaining_budget = 2.0 GWh) = 2.0 GWh
    # Biogas: min(2.0*2*2.0 = 8.0 GWh, remaining_budget = 10.0 GWh) = 8.0 GWh
    # Total = 24.4 GWh
    assert GetTotalPeakHeadroomBound(sol) == pytest.approx(24.4, abs=1e-5)


def test_baseload_headroom_dispatch_and_bound(make_solution):
    """Verifies GetBaseloadHeadroom, DispatchBaseload, and GetTotalBaseloadHeadroomBound."""
    sol = make_solution(intervals=2, nodes=2, lines=[], resolution=2.0, years=1)
    a, o = sol.assets, sol.operations

    a.C_base_flex[0, 0] = 3.0
    a.C_base_flex[1, 0] = 2.0

    assert GetBaseloadHeadroom(sol, 0, 0, 0) == pytest.approx(3.0, abs=1e-5)
    assert GetBaseloadHeadroom(sol, 0, 1, 0) == pytest.approx(2.0, abs=1e-5)

    DispatchBaseload(sol, 0, 0, 0, 1.5)
    assert o.P_base_flex[0, 0, 0] == pytest.approx(1.5, abs=1e-5)
    assert GetBaseloadHeadroom(sol, 0, 0, 0) == pytest.approx(1.5, abs=1e-5)
    assert GetBaseloadHeadroom(sol, 1, 0, 0) == pytest.approx(3.0, abs=1e-5)

    # Total remaining baseload energy = ((3.0 + 2.0) * 2 - 1.5) * 2.0h = 17.0 GWh
    assert GetTotalBaseloadHeadroomBound(sol) == pytest.approx(17.0, abs=1e-5)
