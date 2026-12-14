"""
Reverse-time storage pre-charging passes (`ReversePassHydro` and `ReversePassPeak`)
and forward post-precharge trajectory reconciliation (`UpdateDynamics`).

Multi-node, multi-tier generalisation of `APSRC/Fill.py`:
At each backward step `t = N_intervals-1 .. 0`:
  1. `UpdateStorageMinMaxFuture` & `UpdateRollingDeficits`:
     Accrues unresolved deficits into `W_rolling_deficits[n]` (capped by unused discharge power)
     and clamps the backlog to remaining future storage energy headroom `(C_stor_E - W_stor_max_future)`.
  2. `SetupPrechargePools`:
     Allocates `W_rolling_deficits[n]` across local storage charging headroom (`s = 3 -> 0`),
     grossing up required charging power by `1 / (Eff_stor_chg * Eff_stor_dis)`.
  3. `TrickleStorageHydro` (Pass 2) or `TricklePeak` (Pass 4):
     Meets pre-charge demand `W_fill[n]` first from local donor headroom (`min(surplus[n], fill[n])`)
     and then from neighbouring donor headroom via `Interconnection(fill, surplus)`.
"""

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.common.jit_overload import njit
from firm_ce.common.typing import npfloat
from firm_ce.tensor.dynamics import (
    CommitTrickle,
    DispatchBaseload,
    DispatchPeak,
    GetBaseloadHeadroom,
    GetPeakHeadroom,
    UpdateSOCt,
    UpdateUnbalancedt,
    any_gt_1d,
)
from firm_ce.tensor.interconnection import Interconnection

MAX_ELIGIBLE_STALL_STEPS = 48  # consecutive eligible non-deficit steps with zero transfer before write-off


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def _bfs_expand_reachability(solution):
    """Expands `W_reachable` over all lines with `C_lines[l] > TOLERANCE` using `W_path_nodes` as BFS queue."""
    nodes = solution.static.N_nodes
    reachable = solution.operations.W_reachable
    queue = solution.operations.W_path_nodes
    head = 0
    tail = 0

    for n in range(nodes):
        if reachable[n]:
            queue[tail] = n
            tail += 1

    while head < tail:
        u = queue[head]
        head += 1
        start_e = solution.static.neigh_offsets[u]
        end_e = solution.static.neigh_offsets[u + 1]
        for e in range(start_e, end_e):
            line = solution.static.neigh_lines[e]
            if solution.assets.C_lines[line] > TOLERANCE:
                v = solution.static.neigh_neighbors[e]
                if not reachable[v]:
                    reachable[v] = True
                    queue[tail] = v
                    tail += 1


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ComputeHydroDonorReachability(solution):
    """Populates `W_reachable[n]` for nodes reachable from any hydro or storage donor via active lines."""
    nodes = solution.static.N_nodes
    reachable = solution.operations.W_reachable
    reachable.fill(False)

    for n in range(nodes):
        has_donor = False
        for h in range(solution.static.N_hyd):
            if solution.assets.C_hyd_P[n, h] > TOLERANCE and solution.assets.C_hyd_E[n, h] > TOLERANCE:
                has_donor = True
                break
        if not has_donor:
            for s in range(solution.static.N_stor):
                if solution.assets.C_stor_P[n, s] > TOLERANCE and solution.assets.C_stor_E[n, s] > TOLERANCE:
                    has_donor = True
                    break
        reachable[n] = has_donor

    _bfs_expand_reachability(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ComputeBaseloadDonorReachability(solution):
    """Populates `W_reachable[n]` for nodes reachable from any flexible baseload donor (`m = 0..N_baseload-1`) via active lines."""
    nodes = solution.static.N_nodes
    reachable = solution.operations.W_reachable
    reachable.fill(False)

    for n in range(nodes):
        has_donor = False
        for m in range(solution.static.N_baseload):
            if solution.assets.C_base_flex[n, m] > TOLERANCE:
                has_donor = True
                break
        reachable[n] = has_donor

    _bfs_expand_reachability(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ComputePeakDonorReachability(solution):
    """Populates `W_reachable[n]` for nodes reachable from any flexible peaking donor (`k = 0..N_peak-1`) via active lines."""
    nodes = solution.static.N_nodes
    reachable = solution.operations.W_reachable
    reachable.fill(False)

    for n in range(nodes):
        has_donor = False
        for k in range(solution.static.N_peak):
            if solution.assets.C_peak[n, k] * solution.static.Avail_peak[n, k] > TOLERANCE:
                has_donor = True
                break
        reachable[n] = has_donor

    _bfs_expand_reachability(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ReversePassHydro(solution):
    """
    Pass 2 (Backward Sweep, t = N_intervals-1 .. 0):
    Pre-charges storage ahead of deficit events using spare longer-duration storage and hydro headroom.
    """
    solution.operations.W_rolling_deficits.fill(0.0)
    ComputeHydroDonorReachability(solution)
    InitStallTracking(solution)

    t_1 = solution.static.N_intervals - 1
    InitHydroMinFuture(solution, t_1)
    InitStorageMinMaxFuture(solution, t_1)

    for t in range(t_1, -1, -1):
        UpdateHydroMinFuture(solution, t)
        UpdateStorageMinMaxFuture(solution, t)

        if UpdateRollingDeficits(solution, t):
            has_fill = SetupPrechargePools(solution, t)
            SetupStorageDonors(solution, t)

            if has_fill:
                solution.operations.W_stall_fill_init[:] = solution.operations.W_fill
                TrickleStorageHydro(solution, t)
                UpdateEligibleStalls(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ReversePassBaseload(solution):
    """
    Pass 3b (Backward Sweep, t = N_intervals-1 .. 0):
    Pre-charges storage ahead of remaining deficit events using spare flexible baseload tiers (`m = 0..N_baseload-1`).
    """
    solution.operations.W_rolling_deficits.fill(0.0)
    ComputeBaseloadDonorReachability(solution)
    InitStallTracking(solution)

    t_1 = solution.static.N_intervals - 1
    InitStorageMinMaxFuture(solution, t_1)

    for t in range(t_1, -1, -1):
        UpdateStorageMinMaxFuture(solution, t)

        if UpdateRollingDeficits(solution, t):
            if SetupPrechargePools(solution, t):
                solution.operations.W_stall_fill_init[:] = solution.operations.W_fill
                TrickleBaseload(solution, t)
                UpdateEligibleStalls(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ReversePassPeak(solution):
    """
    Pass 4b (Backward Sweep, t = N_intervals-1 .. 0):
    Pre-charges storage ahead of remaining deficit events using spare flexible peaking tiers (`k = 0..N_peak-1`).
    """
    solution.operations.W_rolling_deficits.fill(0.0)
    ComputePeakDonorReachability(solution)
    InitStallTracking(solution)

    t_1 = solution.static.N_intervals - 1
    InitStorageMinMaxFuture(solution, t_1)

    for t in range(t_1, -1, -1):
        UpdateStorageMinMaxFuture(solution, t)

        if UpdateRollingDeficits(solution, t):
            if SetupPrechargePools(solution, t):
                solution.operations.W_stall_fill_init[:] = solution.operations.W_fill
                TricklePeak(solution, t)
                UpdateEligibleStalls(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def InitHydroMinFuture(solution, t):
    for n in range(solution.static.N_nodes):
        for h in range(solution.static.N_hyd):
            solution.operations.W_hyd_min_future[n, h] = solution.operations.Soc_hyd[t, n, h]


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def InitStorageMinMaxFuture(solution, t):
    for n in range(solution.static.N_nodes):
        for s in range(solution.static.N_stor):
            soc = solution.operations.Soc_stor[t, n, s]
            solution.operations.W_stor_min_future[n, s] = soc
            solution.operations.W_stor_max_future[n, s] = soc


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateHydroMinFuture(solution, t):
    for n in range(solution.static.N_nodes):
        for h in range(solution.static.N_hyd):
            solution.operations.W_hyd_min_future[n, h] = min(
                solution.operations.W_hyd_min_future[n, h], solution.operations.Soc_hyd[t, n, h]
            )


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateStorageMinMaxFuture(solution, t):
    """
    Updates future minimum SOC (over `[t, N_intervals-1]` to protect donor discharging) and
    future maximum SOC (scoped to `[t, t_def]` while `W_rolling_deficits[n] > 0` to bound pre-charging).
    """
    for n in range(solution.static.N_nodes):
        has_active_def = solution.operations.W_rolling_deficits[n] > TOLERANCE
        for s in range(solution.static.N_stor):
            soc = solution.operations.Soc_stor[t, n, s]
            solution.operations.W_stor_min_future[n, s] = min(
                solution.operations.W_stor_min_future[n, s], soc
            )
            if has_active_def:
                solution.operations.W_stor_max_future[n, s] = max(
                    solution.operations.W_stor_max_future[n, s], soc
                )
            else:
                solution.operations.W_stor_max_future[n, s] = soc


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def UpdateRollingDeficits(solution, t):
    """
    Accrues nodal deficits into `W_rolling_deficits[n]` with two exact physical caps
    (generalising `fill = min(fill, (CPHS - GStorage) / res / eff)` from `APSRC/Fill.py`):
      1. Power Cap: New deficit at `t` is bounded by unused storage discharge power at `t`.
      2. Energy Envelope Cap: Total rolling deficit is clamped to remaining future deliverable
         storage energy headroom `sum_s((C_stor_E - W_stor_max_future) * Eff_stor_dis) / res`.
    """
    nodes = solution.static.N_nodes
    nstor = solution.static.N_stor
    res = solution.static.resolution
    zero = npfloat(0.0)
    rolling_deficits = solution.operations.W_rolling_deficits
    has_rolling_def = False

    for n in range(nodes):
        if not solution.operations.W_reachable[n]:
            rolling_deficits[n] = zero
            continue
        def_t = solution.operations.P_deficit[t, n]
        if def_t > TOLERANCE:
            unused_dis_p = zero
            for s in range(nstor):
                rem_p = solution.assets.C_stor_P[n, s] - solution.operations.P_discharge[t, n, s]
                if rem_p < zero:
                    rem_p = zero
                rem_e_p = (
                    (solution.assets.C_stor_E[n, s] - solution.operations.W_stor_max_future[n, s])
                    * solution.static.Eff_stor_dis[s]
                    / res
                )
                if rem_e_p < zero:
                    rem_e_p = zero
                unused_dis_p += rem_p if rem_p < rem_e_p else rem_e_p
            rolling_deficits[n] += def_t if def_t < unused_dis_p else unused_dis_p

        if rolling_deficits[n] > TOLERANCE:
            max_deliv_e = 0.0
            for s in range(nstor):
                rem_e = max(0.0, solution.assets.C_stor_E[n, s] - solution.operations.W_stor_max_future[n, s])
                max_deliv_e += rem_e * solution.static.Eff_stor_dis[s]
            rolling_deficits[n] = min(rolling_deficits[n], max_deliv_e / res)

            if rolling_deficits[n] > TOLERANCE:
                has_rolling_def = True
            else:
                rolling_deficits[n] = 0.0

    return has_rolling_def


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def SetupPrechargePools(solution, t):
    """Allocates each node's `W_rolling_deficits[n]` across available storage charging headroom (`s = 3 -> 0`)."""
    nodes = solution.static.N_nodes
    rolling_deficits = solution.operations.W_rolling_deficits
    node_precharge_fill = solution.operations.W_fill

    node_precharge_fill.fill(0.0)
    has_fill = False

    for n in range(nodes):
        for s in range(solution.static.N_stor):
            solution.operations.W_precharge_flag[n, s] = False
            solution.operations.W_charge_max[n, s] = 0.0

        if rolling_deficits[n] > TOLERANCE and solution.operations.P_deficit[t, n] <= TOLERANCE:
            remaining_fill = rolling_deficits[n]
            for s in range(solution.static.N_stor - 1, -1, -1):  # Shortest duration first
                if remaining_fill <= TOLERANCE:
                    break
                headroom = GetReverseStorageHeadroom(solution, t, n, s)

                if headroom > TOLERANCE:
                    solution.operations.W_precharge_flag[n, s] = True

                    rt_eff = solution.static.Eff_stor_chg[s] * solution.static.Eff_stor_dis[s]
                    allocated_deficit = min(remaining_fill, headroom * rt_eff)
                    required_generation = allocated_deficit / rt_eff

                    solution.operations.W_charge_max[n, s] = required_generation
                    node_precharge_fill[n] += required_generation
                    remaining_fill -= allocated_deficit
            if node_precharge_fill[n] > TOLERANCE:
                has_fill = True
    return has_fill


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def SetupStorageDonors(solution, t):
    """
    Identifies storage tiers with spare discharge power and future minimum SOC headroom (`W_stor_min_future > 0`)
    that can act as donors (`W_trickling_flag[n, s] = True`) at timestep `t`.
    At a deficient node, only strictly longer-duration storage tiers (`s < min_precharge_s`) may donate locally.
    """
    for n in range(solution.static.N_nodes):
        for s in range(solution.static.N_stor):
            solution.operations.W_trickling_flag[n, s] = False
            solution.operations.W_discharge_max[n, s] = 0.0

        has_def = solution.operations.W_rolling_deficits[n] > TOLERANCE
        min_precharge_s = -1
        if has_def:
            for s in range(solution.static.N_stor):
                if solution.operations.W_precharge_flag[n, s]:
                    min_precharge_s = s
                    break

        for s in range(solution.static.N_stor):
            if has_def and (solution.operations.W_precharge_flag[n, s] or s >= min_precharge_s):
                continue
            if solution.operations.P_charge[t, n, s] > TOLERANCE:
                continue

            available_e_power = (
                solution.operations.W_stor_min_future[n, s]
                * solution.static.Eff_stor_dis[s]
                / solution.static.resolution
            )
            available_p_power = solution.assets.C_stor_P[n, s] - solution.operations.P_discharge[t, n, s]

            max_d = max(0.0, min(available_p_power, available_e_power))
            if max_d > TOLERANCE:
                solution.operations.W_trickling_flag[n, s] = True
                solution.operations.W_discharge_max[n, s] = max_d


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def FillPrechargers(solution, t, n, transfer_amount):
    """Commits `transfer_amount` (GW) of charging power to flagged pre-chargers at `(t, n)` (`s = 3 -> 0`)."""
    res = solution.static.resolution
    rolling_deficits = solution.operations.W_rolling_deficits

    for s in range(solution.static.N_stor - 1, -1, -1):
        if solution.operations.W_precharge_flag[n, s] and transfer_amount > TOLERANCE:
            allocated = min(transfer_amount, solution.operations.W_charge_max[n, s])
            solution.operations.P_charge[t, n, s] += allocated
            solution.operations.W_charge_max[n, s] -= allocated
            transfer_amount -= allocated

            energy_added = allocated * solution.static.Eff_stor_chg[s] * res
            solution.operations.W_stor_max_future[n, s] += energy_added

            rt_eff = solution.static.Eff_stor_chg[s] * solution.static.Eff_stor_dis[s]
            rolling_deficits[n] = max(0.0, rolling_deficits[n] - allocated * rt_eff)
    return transfer_amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def DrainHydroDonors(solution, t, n, transfer_amount):
    """Commits `transfer_amount` (GW) of donor discharge across hydro tiers (`h = 0, 1`) at `(t, n)`."""
    res = solution.static.resolution
    hydro_headroom = solution.operations.W_hyd_headroom

    for h in range(solution.static.N_hyd):
        allocated = min(transfer_amount, hydro_headroom[n, h])
        solution.operations.P_hyd[t, n, h] += allocated
        hydro_headroom[n, h] -= allocated
        transfer_amount -= allocated
        solution.operations.W_hyd_min_future[n, h] -= allocated / solution.static.Eff_hyd_dis[h] * res
    return transfer_amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def DrainStorageDonors(solution, t, n, transfer_amount):
    """Commits `transfer_amount` (GW) of donor discharge across storage tiers (`s = 0 -> 3`, longest duration first)."""
    res = solution.static.resolution
    for s in range(solution.static.N_stor):
        if solution.operations.W_trickling_flag[n, s] and transfer_amount > TOLERANCE:
            allocated = min(transfer_amount, solution.operations.W_discharge_max[n, s])
            solution.operations.P_discharge[t, n, s] += allocated
            solution.operations.W_discharge_max[n, s] -= allocated
            transfer_amount -= allocated

            energy_removed = allocated / solution.static.Eff_stor_dis[s] * res
            solution.operations.W_stor_max_future[n, s] -= energy_removed
            solution.operations.W_stor_min_future[n, s] -= energy_removed
    return transfer_amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def TrickleStorageHydro(solution, t):  # noqa: C901
    """
    Supplies pre-charge demand `W_fill` at timestep `t` from storage and hydro donors:
      1. Intranode transfer: drain local storage/hydro donors into local pre-chargers.
      2. Internode transfer: route remaining donor surplus across `Interconnection` to remaining pre-charge demand.
    """
    nodes = solution.static.N_nodes
    res = solution.static.resolution

    surplus = solution.operations.W_surplus
    surplus_orig = solution.operations.W_surplus_orig
    hydro_headroom = solution.operations.W_hyd_headroom
    node_precharge_fill = solution.operations.W_fill
    precharge_fill_orig = solution.operations.W_fill_orig

    surplus.fill(0.0)
    hydro_headroom.fill(0.0)

    # Aggregate available hydro and storage donor headroom at each node
    for n in range(nodes):
        for h in range(solution.static.N_hyd):
            energy_headroom = solution.operations.W_hyd_min_future[n, h] * solution.static.Eff_hyd_dis[h] / res
            power_headroom = solution.assets.C_hyd_P[n, h] - solution.operations.P_hyd[t, n, h]
            available = max(0.0, min(energy_headroom, power_headroom))

            hydro_headroom[n, h] = available
            surplus[n] += available

        for s in range(solution.static.N_stor):
            if solution.operations.W_trickling_flag[n, s]:
                surplus[n] += solution.operations.W_discharge_max[n, s]

    # Step 1: Intranode donor -> pre-charger transfers
    has_surplus = False
    has_fill = False
    for n in range(nodes):
        transfer = min(surplus[n], node_precharge_fill[n])
        if transfer > TOLERANCE:
            surplus[n] -= transfer
            node_precharge_fill[n] -= transfer

            rem_transfer = DrainStorageDonors(solution, t, n, transfer)
            DrainHydroDonors(solution, t, n, rem_transfer)
            FillPrechargers(solution, t, n, transfer)

        if surplus[n] > TOLERANCE:
            has_surplus = True
        if node_precharge_fill[n] > TOLERANCE:
            has_fill = True

    # Step 2: Internode donor -> pre-charger transfers via Interconnection
    if has_surplus and has_fill:
        precharge_fill_orig[:] = node_precharge_fill
        surplus_orig[:] = surplus

        Interconnection(
            solution,
            node_precharge_fill,
            surplus,
            solution.operations.P_netflow[t],
            solution.operations.P_import[t],
        )

        for n in range(nodes):
            exports = surplus_orig[n] - surplus[n]
            if exports > TOLERANCE:
                rem_exports = DrainStorageDonors(solution, t, n, exports)
                DrainHydroDonors(solution, t, n, rem_exports)

            imports = precharge_fill_orig[n] - node_precharge_fill[n]
            if imports > TOLERANCE:
                FillPrechargers(solution, t, n, imports)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def TrickleBaseload(solution, t):
    """Supplies pre-charge demand `W_fill` at timestep `t` from flexible baseload tiers (`m = 0..N_baseload-1`)."""
    for m in range(solution.static.N_baseload):
        if not any_gt_1d(solution.operations.W_fill, TOLERANCE):
            break
        LocalTrickleBaseloadTier(solution, t, m)
        NetworkTrickleBaseloadTier(solution, t, m)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def TricklePeak(solution, t):
    """Supplies pre-charge demand `W_fill` at timestep `t` from flexible peaking tiers (`k = 0..N_peak-1`)."""
    for k in range(solution.static.N_peak):
        if not any_gt_1d(solution.operations.W_fill, TOLERANCE):
            break
        LocalTrickleTier(solution, t, k)
        NetworkTrickleTier(solution, t, k)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetReverseStorageHeadroom(solution, t, n, s):
    """Available charging power headroom (GW) for storage tier `s` during backward sweeps."""
    if solution.operations.P_discharge[t, n, s] > TOLERANCE:
        return 0.0
    max_e_power = (
        (solution.assets.C_stor_E[n, s] - solution.operations.W_stor_max_future[n, s])
        / solution.static.Eff_stor_chg[s]
        / solution.static.resolution
    )
    available_power = solution.assets.C_stor_P[n, s] - solution.operations.P_charge[t, n, s]
    return max(0.0, min(available_power, max_e_power))


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def InitStallTracking(solution):
    solution.operations.W_stall_fill_init.fill(0.0)
    solution.operations.W_stall_counter.fill(0)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateEligibleStalls(solution):
    """
    Tracks consecutive eligible pre-charge steps with zero transfer per node.
    Resets a node's stall counter on any positive transfer or cleared rolling deficit;
    writes off `W_rolling_deficits[n]` after `MAX_ELIGIBLE_STALL_STEPS` consecutive stalled steps.
    """
    rolling_deficits = solution.operations.W_rolling_deficits
    fill_init = solution.operations.W_stall_fill_init
    fill_rem = solution.operations.W_fill
    counter = solution.operations.W_stall_counter

    for n in range(solution.static.N_nodes):
        if rolling_deficits[n] <= TOLERANCE:
            counter[n] = 0
            continue

        req = fill_init[n]
        if req <= TOLERANCE:
            continue

        if req - fill_rem[n] > TOLERANCE:
            counter[n] = 0
        else:
            counter[n] += 1
            if counter[n] >= MAX_ELIGIBLE_STALL_STEPS:
                rolling_deficits[n] = 0.0
                counter[n] = 0


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def UpdateDynamics(solution):
    """
    Chronological forward sweep (`t = 0 .. N_intervals-1`) after a reverse pre-charging pass
    (analogue of re-running `Reliability` in `APSRC/Fill.py`).
    """
    for t in range(solution.static.N_intervals):
        UpdateUnbalancedt(solution, t)
        CommitTrickle(solution, t)
        UpdateSOCt(solution, t)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def LocalTrickleBaseloadTier(solution, t, m):
    """Intranode pre-charging of local storage using local flexible baseload tier `m`."""
    nodes = solution.static.N_nodes
    node_precharge_fill = solution.operations.W_fill

    for n in range(nodes):
        if node_precharge_fill[n] > TOLERANCE:
            avail = GetBaseloadHeadroom(solution, t, n, m)
            transfer = min(avail, node_precharge_fill[n])
            if transfer > TOLERANCE:
                node_precharge_fill[n] -= transfer
                DispatchBaseload(solution, t, n, m, transfer)
                FillPrechargers(solution, t, n, transfer)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def NetworkTrickleBaseloadTier(solution, t, m):
    """Internode pre-charging of storage by transmitting spare flexible baseload tier `m` across `Interconnection`."""
    nodes = solution.static.N_nodes
    surplus = solution.operations.W_surplus
    surplus_orig = solution.operations.W_surplus_orig
    node_precharge_fill = solution.operations.W_fill
    precharge_fill_orig = solution.operations.W_fill_orig

    if not any_gt_1d(node_precharge_fill, TOLERANCE):
        return

    has_surplus = False
    for n in range(nodes):
        hr = GetBaseloadHeadroom(solution, t, n, m)
        surplus[n] = hr
        if hr > TOLERANCE:
            has_surplus = True

    if not has_surplus:
        return

    surplus_orig[:] = surplus
    precharge_fill_orig[:] = node_precharge_fill

    Interconnection(
        solution,
        node_precharge_fill,
        surplus,
        solution.operations.P_netflow[t],
        solution.operations.P_import[t],
    )

    for n in range(nodes):
        exports = surplus_orig[n] - surplus[n]
        if exports > TOLERANCE:
            DispatchBaseload(solution, t, n, m, exports)

        imports = precharge_fill_orig[n] - node_precharge_fill[n]
        if imports > TOLERANCE:
            FillPrechargers(solution, t, n, imports)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def LocalTrickleTier(solution, t, k):
    """Intranode pre-charging of local storage using local flexible generator tier `k`."""
    nodes = solution.static.N_nodes
    node_precharge_fill = solution.operations.W_fill

    for n in range(nodes):
        if node_precharge_fill[n] > TOLERANCE:
            avail = GetPeakHeadroom(solution, t, n, k)
            transfer = min(avail, node_precharge_fill[n])
            if transfer > TOLERANCE:
                node_precharge_fill[n] -= transfer
                DispatchPeak(solution, t, n, k, transfer)
                FillPrechargers(solution, t, n, transfer)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def NetworkTrickleTier(solution, t, k):
    """Internode pre-charging of storage by transmitting spare flexible generator tier `k` across `Interconnection`."""
    nodes = solution.static.N_nodes
    surplus = solution.operations.W_surplus
    surplus_orig = solution.operations.W_surplus_orig
    node_precharge_fill = solution.operations.W_fill
    precharge_fill_orig = solution.operations.W_fill_orig

    if not any_gt_1d(node_precharge_fill, TOLERANCE):
        return

    rem_budget_p = (
        1e18
        if k == 2
        else max(
            0.0,
            solution.operations.W_rem_peak_budget[solution.static.year_of_interval[t], k]
            / solution.static.resolution,
        )
    )
    has_surplus = False
    for n in range(nodes):
        hr = min(GetPeakHeadroom(solution, t, n, k), rem_budget_p)
        surplus[n] = hr
        rem_budget_p -= hr
        if hr > TOLERANCE:
            has_surplus = True

    if not has_surplus:
        return

    surplus_orig[:] = surplus
    precharge_fill_orig[:] = node_precharge_fill

    Interconnection(
        solution,
        node_precharge_fill,
        surplus,
        solution.operations.P_netflow[t],
        solution.operations.P_import[t],
    )

    for n in range(nodes):
        exports = surplus_orig[n] - surplus[n]
        if exports > TOLERANCE:
            DispatchPeak(solution, t, n, k, exports)

        imports = precharge_fill_orig[n] - node_precharge_fill[n]
        if imports > TOLERANCE:
            FillPrechargers(solution, t, n, imports)
