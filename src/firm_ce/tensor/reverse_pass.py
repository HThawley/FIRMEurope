from numba import njit  # type: ignore

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.tensor.dynamics import (
    CommitTrickle,
    DispatchPeak,
    GetPeakHeadroom,
    UpdateSOCt,
    UpdateUnbalancedt,
    any_gt_1d,
)
from firm_ce.tensor.interconnection import Interconnection

STALL_WINDOW = 24  # daily
STALL_MIN_DELTA = 0.1  # 100 MW
STALL_PATIENCE = 14  # consecutive stalled windows to count as 'stalled'
STALL_CHECKPOINT_SENTINEL = 1e18  # approx inf


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ReversePassHydro(solution):
    solution.operations.rolling_deficits.fill(0.0)
    InitStallTracking(solution)
    intervals_since_stall_check = 0

    t_1 = solution.static.intervals - 1
    InitHydroMinFuture(solution, t_1)
    InitStorageMinMaxFuture(solution, t_1)

    for t in range(t_1, -1, -1):
        UpdateHydroMinFuture(solution, t)
        UpdateStorageMinMaxFuture(solution, t)

        if UpdateRollingDeficits(solution, t):
            has_fill = SetupPrechargePools(solution, t)
            SetupStorageDonors(solution, t)

            if has_fill:
                TrickleStorageHydro(solution, t)

        intervals_since_stall_check += 1
        if intervals_since_stall_check >= STALL_WINDOW:
            intervals_since_stall_check = 0
            WriteOffStalledHydroNodes(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ReversePassPeak(solution):
    solution.operations.rolling_deficits.fill(0.0)
    InitStallTracking(solution)
    intervals_since_stall_check = 0

    t_1 = solution.static.intervals - 1
    InitStorageMinMaxFuture(solution, t_1)

    for t in range(t_1, -1, -1):
        UpdateStorageMinMaxFuture(solution, t)

        if UpdateRollingDeficits(solution, t):
            if SetupPrechargePools(solution, t):
                TricklePeak(solution, t)

        intervals_since_stall_check += 1
        if intervals_since_stall_check >= STALL_WINDOW:
            intervals_since_stall_check = 0
            WriteOffStalledHydroNodes(solution)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def InitHydroMinFuture(solution, t):
    for n in range(solution.static.nodes):
        for h in range(solution.static.nhyd):
            solution.operations.hydro_min_future[n, h] = solution.operations.Mreservoir[t, n, h]


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def InitStorageMinMaxFuture(solution, t):
    for n in range(solution.static.nodes):
        for s in range(solution.static.nstor):
            soc = solution.operations.Mstorage[t, n, s]
            solution.operations.storage_min_future[n, s] = soc
            solution.operations.storage_max_future[n, s] = soc


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateHydroMinFuture(solution, t):
    for n in range(solution.static.nodes):
        for h in range(solution.static.nhyd):
            solution.operations.hydro_min_future[n, h] = min(
                solution.operations.hydro_min_future[n, h], solution.operations.Mreservoir[t, n, h]
            )


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateStorageMinMaxFuture(solution, t):
    for n in range(solution.static.nodes):
        has_active_def = solution.operations.rolling_deficits[n] > TOLERANCE
        for s in range(solution.static.nstor):
            soc = solution.operations.Mstorage[t, n, s]
            solution.operations.storage_min_future[n, s] = min(
                solution.operations.storage_min_future[n, s], soc
            )
            if has_active_def:
                solution.operations.storage_max_future[n, s] = max(
                    solution.operations.storage_max_future[n, s], soc
                )
            else:
                solution.operations.storage_max_future[n, s] = soc


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateRollingDeficits(solution, t):
    """
    Accrues nodal deficits into rolling_deficits with two exact physical caps:
    1. Paradigm B (Power Cap): New deficit accrued at step t is bounded by the node's
       unused storage discharge power capacity at step t.
    2. Paradigm A (Energy Envelope Cap): Total rolling deficit is bounded by the node's
       remaining future deliverable storage energy headroom (CstorageE - storage_max_future).
    """
    nodes = solution.static.nodes
    nstor = solution.static.nstor
    res = solution.static.resolution
    rolling_deficits = solution.operations.rolling_deficits
    has_rolling_def = False

    for n in range(nodes):
        def_t = solution.operations.Mdeficit[t, n]
        if def_t > TOLERANCE:
            unused_dis_p = 0.0
            for s in range(nstor):
                unused_dis_p += max(0.0, solution.assets.CstorageP[n, s] - solution.operations.Mdischarge[t, n, s])
            rolling_deficits[n] += min(def_t, unused_dis_p)

        if rolling_deficits[n] > TOLERANCE:
            max_deliv_e = 0.0
            for s in range(nstor):
                rem_e = max(0.0, solution.assets.CstorageE[n, s] - solution.operations.storage_max_future[n, s])
                max_deliv_e += rem_e * solution.static.storage_discha_eff[s]
            rolling_deficits[n] = min(rolling_deficits[n], max_deliv_e / res)

            if rolling_deficits[n] > TOLERANCE:
                has_rolling_def = True
            else:
                rolling_deficits[n] = 0.0

    return has_rolling_def


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def SetupPrechargePools(solution, t):
    nodes = solution.static.nodes
    rolling_deficits = solution.operations.rolling_deficits
    node_precharge_fill = solution.operations.fill_buffer

    node_precharge_fill.fill(0.0)
    has_fill = False

    for n in range(nodes):
        for s in range(solution.static.nstor):
            solution.operations.precharge_flag[n, s] = False
            solution.operations.charge_max_t[n, s] = 0.0

        if rolling_deficits[n] > TOLERANCE and solution.operations.Mdeficit[t, n] <= TOLERANCE:
            remaining_fill = rolling_deficits[n]
            for s in range(solution.static.nstor - 1, -1, -1):  # Shortest duration first
                headroom = GetReverseStorageHeadroom(solution, t, n, s)

                if headroom > TOLERANCE:
                    solution.operations.precharge_flag[n, s] = True

                    rt_eff = solution.static.storage_charge_eff[s] * solution.static.storage_discha_eff[s]
                    allocated_deficit = min(remaining_fill, headroom * rt_eff)
                    required_generation = allocated_deficit / rt_eff

                    solution.operations.charge_max_t[n, s] = required_generation
                    node_precharge_fill[n] += required_generation
                    remaining_fill -= allocated_deficit
            if node_precharge_fill[n] > TOLERANCE:
                has_fill = True
    return has_fill


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def SetupStorageDonors(solution, t):
    for n in range(solution.static.nodes):
        for s in range(solution.static.nstor):
            solution.operations.trickling_flag[n, s] = False
            solution.operations.discharge_max_t[n, s] = 0.0

        has_def = solution.operations.rolling_deficits[n] > TOLERANCE
        max_precharge_s = -1
        if has_def:
            for s in range(solution.static.nstor - 1, -1, -1):
                if solution.operations.precharge_flag[n, s]:
                    max_precharge_s = s
                    break

        for s in range(solution.static.nstor):
            if has_def and (solution.operations.precharge_flag[n, s] or s >= max_precharge_s):
                continue
            if solution.operations.Mcharge[t, n, s] > TOLERANCE:
                continue

            available_e_power = (
                solution.operations.storage_min_future[n, s]
                * solution.static.storage_discha_eff[s]
                / solution.static.resolution
            )
            available_p_power = solution.assets.CstorageP[n, s] - solution.operations.Mdischarge[t, n, s]

            max_d = max(0.0, min(available_p_power, available_e_power))
            if max_d > TOLERANCE:
                solution.operations.trickling_flag[n, s] = True
                solution.operations.discharge_max_t[n, s] = max_d


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def FillPrechargers(solution, t, n, transfer_amount):
    res = solution.static.resolution
    rolling_deficits = solution.operations.rolling_deficits

    for s in range(solution.static.nstor - 1, -1, -1):
        if solution.operations.precharge_flag[n, s] and transfer_amount > TOLERANCE:
            allocated = min(transfer_amount, solution.operations.charge_max_t[n, s])
            solution.operations.Mcharge[t, n, s] += allocated
            solution.operations.charge_max_t[n, s] -= allocated
            transfer_amount -= allocated

            energy_added = allocated * solution.static.storage_charge_eff[s] * res
            solution.operations.storage_max_future[n, s] += energy_added
            solution.operations.storage_min_future[n, s] += energy_added

            rt_eff = solution.static.storage_charge_eff[s] * solution.static.storage_discha_eff[s]
            rolling_deficits[n] = max(0.0, rolling_deficits[n] - allocated * rt_eff)
    return transfer_amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def DrainHydroDonors(solution, t, n, transfer_amount):
    res = solution.static.resolution
    hydro_headroom = solution.operations.hydro_headroom

    for h in range(solution.static.nhyd):
        allocated = min(transfer_amount, hydro_headroom[n, h])
        solution.operations.Mhydro[t, n, h] += allocated
        hydro_headroom[n, h] -= allocated
        transfer_amount -= allocated
        solution.operations.hydro_min_future[n, h] -= allocated * res
    return transfer_amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def DrainStorageDonors(solution, t, n, transfer_amount):
    res = solution.static.resolution
    for s in range(solution.static.nstor):
        if solution.operations.trickling_flag[n, s] and transfer_amount > TOLERANCE:
            allocated = min(transfer_amount, solution.operations.discharge_max_t[n, s])
            solution.operations.Mdischarge[t, n, s] += allocated
            solution.operations.discharge_max_t[n, s] -= allocated
            transfer_amount -= allocated

            energy_removed = allocated / solution.static.storage_discha_eff[s] * res
            solution.operations.storage_max_future[n, s] -= energy_removed
            solution.operations.storage_min_future[n, s] -= energy_removed
    return transfer_amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def TrickleStorageHydro(solution, t):  # noqa: C901
    nodes = solution.static.nodes
    res = solution.static.resolution

    surplus = solution.operations.surplus_buffer
    surplus_orig = solution.operations.surplus_orig
    hydro_headroom = solution.operations.hydro_headroom
    node_precharge_fill = solution.operations.fill_buffer
    precharge_fill_orig = solution.operations.fill_orig

    surplus.fill(0.0)
    hydro_headroom.fill(0.0)

    for n in range(nodes):
        for h in range(solution.static.nhyd):
            energy_headroom = solution.operations.hydro_min_future[n, h] / res
            power_headroom = solution.assets.ChydP[n, h] - solution.operations.Mhydro[t, n, h]
            available = max(0.0, min(energy_headroom, power_headroom))

            hydro_headroom[n, h] = available
            surplus[n] += available

        for s in range(solution.static.nstor):
            if solution.operations.trickling_flag[n, s]:
                surplus[n] += solution.operations.discharge_max_t[n, s]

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

    if has_surplus and has_fill:
        precharge_fill_orig[:] = node_precharge_fill
        surplus_orig[:] = surplus

        Interconnection(
            solution,
            node_precharge_fill,
            surplus,
            solution.operations.Tnetflow[t],
            solution.operations.Mimport[t],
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
def TricklePeak(solution, t):
    for k in range(solution.static.npeak):
        if not any_gt_1d(solution.operations.fill_buffer, TOLERANCE):
            break
        LocalTrickleTier(solution, t, k)
        NetworkTrickleTier(solution, t, k)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetReverseStorageHeadroom(solution, t, n, s):
    """Calculates headroom during Backward Sweeps based on tracked future bounds"""
    if solution.operations.Mdischarge[t, n, s] > TOLERANCE:
        return 0.0
    max_e_power = (
        (solution.assets.CstorageE[n, s] - solution.operations.storage_max_future[n, s])
        / solution.static.storage_charge_eff[s]
        / solution.static.resolution
    )

    available_power = solution.assets.CstorageP[n, s] - solution.operations.Mcharge[t, n, s]
    return max(0.0, min(available_power, max_e_power))


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def InitStallTracking(solution):
    solution.operations.stall_checkpoint.fill(STALL_CHECKPOINT_SENTINEL)
    solution.operations.stall_counter.fill(0)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def WriteOffStalledHydroNodes(solution):
    rolling_deficits = solution.operations.rolling_deficits
    checkpoint = solution.operations.stall_checkpoint
    counter = solution.operations.stall_counter

    for n in range(solution.static.nodes):
        if rolling_deficits[n] <= TOLERANCE:
            counter[n] = 0
            checkpoint[n] = STALL_CHECKPOINT_SENTINEL
            continue

        if rolling_deficits[n] <= checkpoint[n] - STALL_MIN_DELTA:
            counter[n] = 0
        else:
            counter[n] += 1

        checkpoint[n] = rolling_deficits[n]

        if counter[n] >= STALL_PATIENCE:
            rolling_deficits[n] = 0.0
            counter[n] = 0
            checkpoint[n] = STALL_CHECKPOINT_SENTINEL


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateDynamics(solution):
    for t in range(solution.static.intervals):
        UpdateUnbalancedt(solution, t)
        CommitTrickle(solution, t)
        UpdateSOCt(solution, t)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def LocalTrickleTier(solution, t, k):
    nodes = solution.static.nodes
    node_precharge_fill = solution.operations.fill_buffer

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
    nodes = solution.static.nodes
    surplus = solution.operations.surplus_buffer
    surplus_orig = solution.operations.surplus_orig
    node_precharge_fill = solution.operations.fill_buffer
    precharge_fill_orig = solution.operations.fill_orig

    if not any_gt_1d(node_precharge_fill, TOLERANCE):
        return

    rem_budget_p = (
        1e18
        if k == 2
        else max(
            0.0,
            solution.operations.remaining_peak_budget[solution.static.year_of_interval[t], k]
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
        solution.operations.Tnetflow[t],
        solution.operations.Mimport[t],
    )

    for n in range(nodes):
        exports = surplus_orig[n] - surplus[n]
        if exports > TOLERANCE:
            DispatchPeak(solution, t, n, k, exports)

        imports = precharge_fill_orig[n] - node_precharge_fill[n]
        if imports > TOLERANCE:
            FillPrechargers(solution, t, n, imports)
