import pytest

from firm_ce.tensor.dynamics import ResetAnnualBudgets
from firm_ce.tensor.forward_pass import ForwardPassPeak, ForwardPassRenewables
from firm_ce.tensor.reverse_pass import (
    FillPrechargers,
    GetReverseStorageHeadroom,
    InitHydroMinFuture,
    InitStallTracking,
    InitStorageMinMaxFuture,
    LocalTrickleTier,
    NetworkTrickleTier,
    ReversePassHydro,
    ReversePassPeak,
    SetupPrechargePools,
    SetupStorageDonors,
    STALL_PATIENCE,
    TricklePeak,
    UpdateDynamics,
    UpdateHydroMinFuture,
    UpdateRollingDeficits,
    UpdateStorageMinMaxFuture,
    WriteOffStalledHydroNodes,
)
from firm_ce.tensor.simulation import Simulate


def test_future_soc_envelope_tracking(make_solution):
    """
    Verifies backward minimum/maximum SOC envelope tracking:
    - When rolling_deficits > 0, storage_max_future tracks the running max over [t, t_def].
    - When rolling_deficits == 0, storage_max_future resets to Mstorage[t] so post-deficit
      full-storage periods do not block earlier deficit blocks.
    """
    sol = make_solution(intervals=4, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.storage_charge_eff[:] = 0.8

    a.CstorageE[0, 3] = 10.0
    a.CstorageP[0, 3] = 5.0
    o.Mstorage[3, 0, 3] = 10.0  # Full at t=3 (after the deficit at t=2)
    o.Mstorage[2, 0, 3] = 4.0   # Deficit occurs at t=2
    o.Mstorage[1, 0, 3] = 8.4
    o.Mstorage[0, 0, 3] = 2.0

    InitStorageMinMaxFuture(sol, 3)
    assert o.storage_min_future[0, 3] == pytest.approx(10.0, abs=1e-5)
    assert o.storage_max_future[0, 3] == pytest.approx(10.0, abs=1e-5)

    # At t=2, rolling_deficits is still 0 upon entering UpdateStorageMinMaxFuture, so storage_max_future resets to 4.0
    o.rolling_deficits[0] = 0.0
    UpdateStorageMinMaxFuture(sol, 2)
    assert o.storage_min_future[0, 3] == pytest.approx(4.0, abs=1e-5)
    assert o.storage_max_future[0, 3] == pytest.approx(4.0, abs=1e-5)

    # Now deficit at t=2 activates rolling_deficits > 0 for t=1 and t=0
    o.rolling_deficits[0] = 2.0
    UpdateStorageMinMaxFuture(sol, 1)
    assert o.storage_min_future[0, 3] == pytest.approx(4.0, abs=1e-5)
    assert o.storage_max_future[0, 3] == pytest.approx(8.4, abs=1e-5)

    UpdateStorageMinMaxFuture(sol, 0)
    assert o.storage_min_future[0, 3] == pytest.approx(2.0, abs=1e-5)
    assert o.storage_max_future[0, 3] == pytest.approx(8.4, abs=1e-5)

    # At t=0, future max SOC over [0, 2] is 8.4, so max energy headroom is (10.0 - 8.4) / 0.8 = 2.0 GW
    assert GetReverseStorageHeadroom(sol, 0, 0, 3) == pytest.approx(2.0, abs=1e-5)

    # Also check hydro min future envelope
    o.Mreservoir[2, 0, 1] = 7.0
    o.Mreservoir[1, 0, 1] = 3.5
    InitHydroMinFuture(sol, 2)
    UpdateHydroMinFuture(sol, 1)
    assert o.hydro_min_future[0, 1] == pytest.approx(3.5, abs=1e-5)


def test_update_rolling_deficits_hybrid_power_and_energy_caps(make_solution):
    """
    Verifies UpdateRollingDeficits enforces:
    1. Paradigm B (Power Cap): New deficit at t is capped by unused storage discharge power (CstorageP - Mdischarge).
    2. Paradigm A (Energy Cap): Rolling deficit is clamped to deliverable future energy headroom
       ((CstorageE - storage_max_future) * dis_eff / res), dropping immediately to 0 when storage saturates.
    """
    sol = make_solution(intervals=3, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.storage_discha_eff[:] = 0.8

    # Node 0 has only B2 (s=3): P = 3.0 GW, E = 5.0 GWh
    a.CstorageP[0, 3] = 3.0
    a.CstorageE[0, 3] = 5.0

    # Step t=2: Mdeficit = 10.0 GW, but B2 was already discharging 1.0 GW -> unused_dis_p = 2.0 GW (Paradigm B)
    # storage_max_future = 0.0 -> max_deliv_p = 5.0 * 0.8 = 4.0 GW
    o.Mdeficit[2, 0] = 10.0
    o.Mdischarge[2, 0, 3] = 1.0
    o.storage_max_future[0, 3] = 0.0

    assert bool(UpdateRollingDeficits(sol, 2)) is True
    assert o.rolling_deficits[0] == pytest.approx(2.0, abs=1e-5)

    # Step t=1: Mdeficit = 3.0 GW, Mdischarge = 0.0 -> unused_dis_p = 3.0 GW -> uncapped sum = 2.0 + 3.0 = 5.0 GW
    # But storage_max_future = 1.0 GWh -> remaining E = 4.0 GWh -> max_deliv_p = 4.0 * 0.8 = 3.2 GW (Paradigm A)
    o.Mdeficit[1, 0] = 3.0
    o.Mdischarge[1, 0, 3] = 0.0
    o.storage_max_future[0, 3] = 1.0

    assert bool(UpdateRollingDeficits(sol, 1)) is True
    assert o.rolling_deficits[0] == pytest.approx(3.2, abs=1e-5)

    # Step t=0: Battery was already 100% full at t=0 (storage_max_future = 5.0 GWh == CstorageE)
    # Paradigm A immediately zeroes rolling_deficits in 1 step!
    o.Mdeficit[0, 0] = 0.0
    o.storage_max_future[0, 3] = 5.0

    assert bool(UpdateRollingDeficits(sol, 0)) is False
    assert o.rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)


def test_setup_precharge_pools_and_fill_prechargers(make_solution):
    """
    Verifies SetupPrechargePools grosses up charge_max_t by 1 / rt_eff and
    FillPrechargers decrements rolling_deficits by post-loss deliverable power (allocated * rt_eff).
    """
    sol = make_solution(intervals=1, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.storage_charge_eff[3] = 0.8
    s.storage_discha_eff[3] = 0.8  # rt_eff = 0.64

    a.CstorageP[0, 3] = 5.0
    a.CstorageE[0, 3] = 10.0
    o.storage_max_future[0, 3] = 0.0
    o.rolling_deficits[0] = 1.6  # needs 1.6 / 0.64 = 2.5 GW of charging power

    has_fill = SetupPrechargePools(sol, 0)
    assert bool(has_fill) is True
    assert bool(o.precharge_flag[0, 3]) is True
    assert o.charge_max_t[0, 3] == pytest.approx(2.5, abs=1e-5)
    assert o.fill_buffer[0] == pytest.approx(2.5, abs=1e-5)

    # Supplying 2.5 GW of pre-charge power should reduce rolling_deficits by 2.5 * 0.64 = 1.6 to 0.0
    rem = FillPrechargers(sol, 0, 0, 2.5)
    assert rem == pytest.approx(0.0, abs=1e-5)
    assert o.Mcharge[0, 0, 3] == pytest.approx(2.5, abs=1e-5)
    assert o.rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)


def test_setup_storage_donors_intranode_and_internode(make_solution):
    """
    Verifies SetupStorageDonors allows strictly longer-duration storage (s < s_pre)
    to act as an intra-node donor at a deficient node, while allowing all storage
    tiers with future energy headroom to act as inter-node donors at non-deficient nodes.
    """
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 1.0, 10.0)])
    s, a, o = sol.static, sol.assets, sol.operations
    s.storage_discha_eff[:] = 1.0

    for n in (0, 1):
        for tier in range(4):
            a.CstorageP[n, tier] = 2.0
            a.CstorageE[n, tier] = 10.0
            o.storage_min_future[n, tier] = 5.0

    # Node 0 has a rolling deficit and is pre-charging s=2 (bess4h)
    o.rolling_deficits[0] = 1.0
    o.precharge_flag[0, 2] = True

    # Node 1 has no rolling deficit
    o.rolling_deficits[1] = 0.0

    SetupStorageDonors(sol, 0)

    # At deficient Node 0: s=0 (olphes) and s=1 (clphes) can donate (s < 2), but s=2 and s=3 cannot
    assert list(o.trickling_flag[0]) == [True, True, False, False]
    # At non-deficient Node 1: all tiers s=0..3 can donate
    assert list(o.trickling_flag[1]) == [True, True, True, True]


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
    s.storage_charge_eff[:] = 1.0
    s.storage_discha_eff[:] = 1.0

    a.ChydP[0, 1], a.ChydE[0, 1], o.Mreservoir_init[0, 1] = 2.0, 20.0, 10.0
    a.CstorageP[0, 3], a.CstorageE[0, 3], o.Mstorage_init[0, 3] = 2.0, 2.0, 0.0

    o.Mnetload[0, 0] = 0.0
    o.Mnetload[1, 0] = 3.5
    o.Mnetload[2, 0] = -2.0

    ForwardPassRenewables(sol)
    assert o.Mdeficit[1, 0] == pytest.approx(1.5, abs=1e-5)
    assert o.Mstorage[2, 0, 3] == pytest.approx(2.0, abs=1e-5)  # Full at t=2

    ReversePassHydro(sol)
    UpdateDynamics(sol)

    assert o.Mhydro[0, 0, 1] == pytest.approx(1.5, abs=1e-5)
    assert o.Mcharge[0, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.Mdischarge[1, 0, 3] == pytest.approx(1.5, abs=1e-5)
    assert o.Mdeficit[1, 0] == pytest.approx(0.0, abs=1e-5)


def test_stall_detection_write_off(make_solution):
    """Verifies WriteOffStalledHydroNodes resets a stalled node's rolling deficit after STALL_PATIENCE checks."""
    sol = make_solution(intervals=1, nodes=1, lines=[])
    o = sol.operations

    InitStallTracking(sol)
    o.rolling_deficits[0] = 5.0

    # First check establishes the baseline checkpoint from STALL_CHECKPOINT_SENTINEL (counter remains 0)
    WriteOffStalledHydroNodes(sol)
    assert o.stall_checkpoint[0] == pytest.approx(5.0, abs=1e-5)
    assert o.stall_counter[0] == 0

    for step in range(STALL_PATIENCE - 1):
        WriteOffStalledHydroNodes(sol)
        assert o.rolling_deficits[0] == pytest.approx(5.0, abs=1e-5)
        assert o.stall_counter[0] == step + 1

    # On the STALL_PATIENCE-th consecutive check without shrinkage >= STALL_MIN_DELTA, backlog is written off
    WriteOffStalledHydroNodes(sol)
    assert o.rolling_deficits[0] == pytest.approx(0.0, abs=1e-5)
    assert o.stall_counter[0] == 0


def test_local_and_network_trickle_tier_and_trickle_peak(make_solution):
    """
    Directly tests LocalTrickleTier, NetworkTrickleTier, and TricklePeak:
    Verifies the 6-step merit order (local biom -> net biom -> local biog -> net biog -> local gas -> net gas),
    annual fuel budget constraints, and transmission losses when pre-charging storage.
    """
    # 2 nodes connected by line 0->1 with eff = 0.8, cap = 20.0
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.8, 20.0)], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.storage_charge_eff[:] = 1.0
    s.storage_discha_eff[:] = 1.0

    # Node 1 has a 2h battery (s=3) with P = 10.0 GW, E = 20.0 GWh, storage_max_future = 0.0
    a.CstorageP[1, 3] = 10.0
    a.CstorageE[1, 3] = 20.0
    o.storage_max_future[1, 3] = 0.0

    # Give each of the 6 flexible tiers 1.0 GW capacity at Node 1 (local) and Node 0 (neighbour),
    # except limit biomass annual fuel budget to 1.5 GWh total (so local biom uses 1.0, neighbour biom only has 0.5 budget!)
    for k in range(3):
        a.Cpeak[1, k] = 1.0
        a.Cpeak[0, k] = 1.0
    s.Bpeak[0, 0] = 1.5   # Biomass budget = 1.5 GWh
    s.Bpeak[0, 1] = 10.0  # Biogas budget = 10.0 GWh
    ResetAnnualBudgets(sol)

    # Node 1 needs 4.6 GW of pre-charge power:
    # 1. Local biomass (N1, k=0): dispatches 1.0 GW -> delivers 1.0 GW (rem = 3.6, biom budget left = 0.5)
    # 2. Network biomass (N0, k=0): budget-capped to 0.5 GW -> N1 receives 0.5 * 0.8 = 0.4 GW (rem = 3.2, biom budget = 0)
    # 3. Local biogas (N1, k=1): dispatches 1.0 GW -> delivers 1.0 GW (rem = 2.2)
    # 4. Network biogas (N0, k=1): dispatches 1.0 GW -> N1 receives 1.0 * 0.8 = 0.8 GW (rem = 1.4)
    # 5. Local OCGT (N1, k=2): dispatches 1.0 GW -> delivers 1.0 GW (rem = 0.4)
    # 6. Network OCGT (N0, k=2): N1 needs 0.4 GW -> N0 dispatches 0.4 / 0.8 = 0.5 GW (rem = 0.0)
    o.rolling_deficits[1] = 4.6
    assert bool(SetupPrechargePools(sol, 0)) is True
    TricklePeak(sol, 0)

    assert o.Mpeak[0, 1, 0] == pytest.approx(1.0, abs=1e-5)
    assert o.Mpeak[0, 0, 0] == pytest.approx(0.5, abs=1e-5)
    assert o.remaining_peak_budget[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert o.Mpeak[0, 1, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.Mpeak[0, 0, 1] == pytest.approx(1.0, abs=1e-5)
    assert o.Mpeak[0, 1, 2] == pytest.approx(1.0, abs=1e-5)
    assert o.Mpeak[0, 0, 2] == pytest.approx(0.5, abs=1e-5)
    assert o.Mcharge[0, 1, 3] == pytest.approx(4.6, abs=1e-5)
    assert o.rolling_deficits[1] == pytest.approx(0.0, abs=1e-5)

    # Also verify LocalTrickleTier and NetworkTrickleTier can be invoked individually
    o.rolling_deficits[1] = 0.4
    SetupPrechargePools(sol, 0)
    LocalTrickleTier(sol, 0, 2)  # N1 local gas already at 1.0 GW cap -> 0 transfer
    assert o.rolling_deficits[1] == pytest.approx(0.4, abs=1e-5)
    NetworkTrickleTier(sol, 0, 2)  # N0 gas has 0.5 GW left -> sends 0.5 * 0.8 = 0.4 GW to N1
    assert o.Mpeak[0, 0, 2] == pytest.approx(1.0, abs=1e-5)
    assert o.rolling_deficits[1] == pytest.approx(0.0, abs=1e-5)


def test_reverse_pass_peak_direct_and_simulate(make_solution):
    """
    Directly tests ReversePassPeak + UpdateDynamics with round-trip storage efficiency < 1.0:
    Verifies ReversePassPeak grosses up t=0 peak generation by 1 / rt_eff to pre-charge
    a battery ahead of a t=1 demand spike, and UpdateDynamics discharges it to eliminate Mdeficit.
    """
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    s, a, o = sol.static, sol.assets, sol.operations
    s.storage_charge_eff[:] = 0.8
    s.storage_discha_eff[:] = 0.8  # rt_eff = 0.64

    # Node 0 has 3.0 GW OCGT (k=2) and a 2h battery (s=3, P=2.0 GW, E=4.0 GWh, init=0.0)
    a.Cpeak[0, 2] = 3.0
    a.CstorageP[0, 3], a.CstorageE[0, 3], o.Mstorage_init[0, 3] = 2.0, 4.0, 0.0

    # t=0: netload = 0.5 GW (OCGT dispatches 0.5 GW in ForwardPassPeak, leaving 2.5 GW spare)
    # t=1: netload = 4.28 GW (OCGT dispatches 3.0 GW in ForwardPassPeak, leaving 1.28 GW deficit)
    o.Mnetload[0, 0] = 0.5
    o.Mnetload[1, 0] = 4.28

    ForwardPassRenewables(sol)
    ForwardPassPeak(sol)
    assert o.Mdeficit[1, 0] == pytest.approx(1.28, abs=1e-5)

    # Direct call to ReversePassPeak: meeting 1.28 GW deficit with rt_eff=0.64 requires 1.28 / 0.64 = 2.0 GW charge at t=0
    ReversePassPeak(sol)
    UpdateDynamics(sol)

    assert o.Mpeak[0, 0, 2] == pytest.approx(2.5, abs=1e-5)  # 0.5 + 2.0 pre-charge
    assert o.Mcharge[0, 0, 3] == pytest.approx(2.0, abs=1e-5)
    assert o.Mdischarge[1, 0, 3] == pytest.approx(1.28, abs=1e-5)
    assert o.Mdeficit[1, 0] == pytest.approx(0.0, abs=1e-5)


def test_simulate_early_exits_and_infeasibility_bound(make_solution):
    """Verifies Simulate early-exit feasibility and the 90% peak headroom infeasibility pre-check."""
    # Case 1: Deficit exceeds 0.9 * total_peak_headroom -> rejected immediately without ReversePassPeak
    sol = make_solution(intervals=2, nodes=1, lines=[], resolution=1.0)
    a, o = sol.assets, sol.operations
    a.Cpeak[0, 2] = 1.0  # Max 1.0 GW per interval
    a.CstorageP[0, 3], a.CstorageE[0, 3] = 2.0, 4.0
    o.Mnetload[0, 0] = 0.0   # 1.0 GWh spare peak headroom at t=0
    o.Mnetload[1, 0] = 3.0   # After 1.0 GW peak at t=1, 2.0 GWh deficit > 0.9 * 1.0 GWh remaining headroom

    Simulate(sol)
    assert sol.feasible is False
    assert sol.simulated is True
    # ReversePassPeak was skipped, so no pre-charging occurred at t=0
    assert o.Mcharge[0, 0, 3] == pytest.approx(0.0, abs=1e-5)
