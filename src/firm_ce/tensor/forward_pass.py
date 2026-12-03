# type: ignore
"""
Chronological forward passes (`ForwardPassRenewables` and `ForwardPassPeak`).
Multi-node, multi-tier generalisation of `APSRC/Simulation.py` (`Reliability`).
"""

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.common.jit_overload import njit
from firm_ce.common.typing import npfloat
from firm_ce.tensor.dynamics import (
    DispatchBaseload,
    DispatchPeak,
    GetBaseloadHeadroom,
    GetLongDurSurplust,
    GetNaiveCurtailDeficit,
    GetPeakHeadroom,
    GetShortDurSurplust,
    UpdateLocalCharge,
    UpdateLocalChargeDischarge,
    UpdateLocalDischarge,
    UpdateSOCt,
    UpdateUnbalancedt,
    any_gt_1d,
)
from firm_ce.tensor.interconnection import Interconnection


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def _route_and_update_unbalanced(solution, t, fill_vec, surplus_vec):
    """Routes `surplus_vec` to `fill_vec` via `Interconnection` and updates nodal `P_unbalanced[t]`."""
    Interconnection(
        solution,
        fill_vec,
        surplus_vec,
        solution.operations.P_netflow[t],
        solution.operations.P_import[t],
    )
    UpdateUnbalancedt(solution, t)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ForwardPassRenewables(solution):
    """
    Pass 1 (Chronological Forward Sweep, t = 0 .. N_intervals-1):
      Stage 1: Apply must-run hydro/open-loop PHES overflow floors and compute initial deficits/curtailment.
      Stage 2: Transmit concurrent VRE surpluses directly to deficit nodes before local battery cycling.
      Stage 3: Charge local storage from remaining surplus (shortest duration first) or discharge local reserves.
      Stage 4: Transmit spare short-duration network reserves (pondage, B2, B4) to remaining deficit nodes.
      Stage 5: Transmit spare long-duration network reserves (seasonal hydro, PHES) to remaining deficit nodes.
      Stage 6: Export any remaining curtailment across the grid to charge spare network storage headroom.
      Stage 7: Commit end-of-interval storage/reservoir SOC and spillages (`UpdateSOCt`).
    """
    working_buffer = solution.operations.W_surplus
    working_buffer.fill(0.0)
    nodes = solution.static.N_nodes

    for t in range(solution.static.N_intervals):
        # Stage 1: Initial unbalanced load and must-run overflow floors
        UpdateUnbalancedt(solution, t)
        GetNaiveCurtailDeficit(solution, t)

        # Stage 2: Direct VRE surplus-to-deficit transmission
        if solution.operations.W_has_deficit and solution.operations.W_has_curtail:
            _route_and_update_unbalanced(
                solution, t, solution.operations.P_deficit[t], solution.operations.P_curtail[t]
            )

        # Stage 3: Local storage charging and local reserve discharging
        UpdateLocalChargeDischarge(solution, t)

        # Stage 4: Network sharing of short-duration reserves (pondage, bess2h, bess4h)
        if solution.operations.W_has_deficit and GetShortDurSurplust(solution, t, working_buffer):
            _route_and_update_unbalanced(solution, t, solution.operations.P_deficit[t], working_buffer)
            UpdateLocalDischarge(solution, t)

        # Stage 5: Network sharing of long-duration reserves (seasonal reservoir, clphes, olphes)
        if solution.operations.W_has_deficit and GetLongDurSurplust(solution, t, working_buffer):
            _route_and_update_unbalanced(solution, t, solution.operations.P_deficit[t], working_buffer)
            UpdateLocalDischarge(solution, t)

        # Stage 6: Export remaining curtailment to charge spare storage headroom at other nodes
        if solution.operations.W_has_curtail:
            has_headroom = False
            for n in range(nodes):
                hr = GetForwardStorageHeadroom(solution, t, n)
                working_buffer[n] = hr
                if hr > TOLERANCE:
                    has_headroom = True

            if has_headroom:
                _route_and_update_unbalanced(solution, t, working_buffer, solution.operations.P_curtail[t])
                UpdateLocalCharge(solution, t)

        # Stage 7: Commit end-of-interval SOC
        UpdateSOCt(solution, t)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ForwardPassBaseload(solution):
    """
    Pass 3a (Chronological Forward Sweep, t = 0 .. N_intervals-1):
    Dispatches flexible baseload tiers (`m = 0 .. N_baseload-1`, local -> network) against remaining deficits.
    """
    for t in range(solution.static.N_intervals):
        if not any_gt_1d(solution.operations.P_deficit[t], TOLERANCE):
            continue
        for m in range(solution.static.N_baseload):
            if not LocalDispatchBaseloadTier(solution, t, m):
                break
            NetworkDispatchBaseloadTier(solution, t, m)
            if not any_gt_1d(solution.operations.P_deficit[t], TOLERANCE):
                break
        UpdateUnbalancedt(solution, t)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ForwardPassPeak(solution):
    """
    Pass 4a (Chronological Forward Sweep, t = 0 .. N_intervals-1):
    Dispatches flexible peaking generators in 6-step merit order against remaining deficits:
      k=0 (biomass): local -> network
      k=1 (biogas) : local -> network
      k=2 (ocgt)   : local -> network
    """
    for t in range(solution.static.N_intervals):
        if not any_gt_1d(solution.operations.P_deficit[t], TOLERANCE):
            continue
        for k in range(solution.static.N_peak):
            if not LocalDispatchPeakTier(solution, t, k):
                break
            NetworkDispatchPeakTier(solution, t, k)
            if not any_gt_1d(solution.operations.P_deficit[t], TOLERANCE):
                break
        UpdateUnbalancedt(solution, t)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def GetForwardStorageHeadroom(solution, t, n):
    """Total remaining storage charging headroom (GW) at node `n` during the forward pass."""
    zero = npfloat(0.0)
    tol = npfloat(TOLERANCE)
    headroom = zero
    res = solution.static.resolution
    for s in range(solution.static.N_stor):
        prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
        if s == 0:
            prev_soc += solution.static.Infl_phes[t, n]
        current_energy_change = res * (
            solution.operations.P_charge[t, n, s] * solution.static.Eff_stor_chg[s]
        )
        max_e_power = (
            (solution.assets.C_stor_E[n, s] - (prev_soc + current_energy_change))
            / solution.static.Eff_stor_chg[s]
            / res
        )
        available_power = solution.assets.C_stor_P[n, s] - solution.operations.P_charge[t, n, s]
        cap = available_power if available_power < max_e_power else max_e_power
        if cap > zero and solution.operations.P_discharge[t, n, s] <= tol:
            headroom += cap
    if solution.operations.P_deficit[t, n] > tol:
        return zero
    return headroom


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def LocalDispatchBaseloadTier(solution, t, m):
    """Dispatches local flexible baseload capacity of tier `m` against nodal deficits; returns True if any deficit remains."""
    nodes = solution.static.N_nodes
    still_has_deficit = False
    for n in range(nodes):
        def_n = solution.operations.P_deficit[t, n]
        if def_n > TOLERANCE:
            avail = GetBaseloadHeadroom(solution, t, n, m)
            dispatched = min(def_n, avail)
            if dispatched > TOLERANCE:
                DispatchBaseload(solution, t, n, m, dispatched)
                def_n -= dispatched
                solution.operations.P_deficit[t, n] = def_n
            if def_n > TOLERANCE:
                still_has_deficit = True
    return still_has_deficit


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def NetworkDispatchBaseloadTier(solution, t, m):
    """Routes spare flexible baseload capacity of tier `m` from neighbouring nodes across `Interconnection` to deficit nodes."""
    nodes = solution.static.N_nodes
    working_buffer = solution.operations.W_surplus
    working_buffer_orig = solution.operations.W_surplus_orig

    has_headroom = False
    for n in range(nodes):
        hr = GetBaseloadHeadroom(solution, t, n, m)
        working_buffer[n] = hr
        if hr > TOLERANCE:
            has_headroom = True

    if has_headroom:
        working_buffer_orig[:] = working_buffer
        Interconnection(
            solution,
            solution.operations.P_deficit[t],
            working_buffer,
            solution.operations.P_netflow[t],
            solution.operations.P_import[t],
        )
        for n in range(nodes):
            dispatched = working_buffer_orig[n] - working_buffer[n]
            if dispatched > TOLERANCE:
                DispatchBaseload(solution, t, n, m, dispatched)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def LocalDispatchPeakTier(solution, t, k):
    """Dispatches local flexible capacity of tier `k` against nodal deficits; returns True if any deficit remains."""
    nodes = solution.static.N_nodes
    still_has_deficit = False
    for n in range(nodes):
        def_n = solution.operations.P_deficit[t, n]
        if def_n > TOLERANCE:
            avail = GetPeakHeadroom(solution, t, n, k)
            dispatched = min(def_n, avail)
            if dispatched > TOLERANCE:
                DispatchPeak(solution, t, n, k, dispatched)
                def_n -= dispatched
                solution.operations.P_deficit[t, n] = def_n
            if def_n > TOLERANCE:
                still_has_deficit = True
    return still_has_deficit


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def NetworkDispatchPeakTier(solution, t, k):
    """Routes spare flexible capacity of tier `k` from neighbouring nodes across `Interconnection` to deficit nodes."""
    nodes = solution.static.N_nodes
    working_buffer = solution.operations.W_surplus
    working_buffer_orig = solution.operations.W_surplus_orig

    rem_budget_p = (
        1e18
        if k == 2
        else max(
            0.0,
            solution.operations.W_rem_peak_budget[solution.static.year_of_interval[t], k]
            / solution.static.resolution,
        )
    )
    has_headroom = False
    for n in range(nodes):
        hr = min(GetPeakHeadroom(solution, t, n, k), rem_budget_p)
        working_buffer[n] = hr
        rem_budget_p -= hr
        if hr > TOLERANCE:
            has_headroom = True

    if has_headroom:
        working_buffer_orig[:] = working_buffer
        Interconnection(
            solution,
            solution.operations.P_deficit[t],
            working_buffer,
            solution.operations.P_netflow[t],
            solution.operations.P_import[t],
        )
        for n in range(nodes):
            dispatched = working_buffer_orig[n] - working_buffer[n]
            if dispatched > TOLERANCE:
                DispatchPeak(solution, t, n, k, dispatched)
