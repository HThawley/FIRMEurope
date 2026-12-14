"""
Atomic nodal energy balance, storage/hydro dispatch, and state-of-charge (SOC) kernels.

At any timestep `t` and node `n`, the nodal power balance invariant is:
    P_unbalanced[t, n] = P_netload[t, n] - P_import[t, n]
    Residual           = P_unbalanced[t, n] + sum_s(P_charge - P_discharge) - sum_h(P_hyd) - sum_k(P_peak)
where `Residual > 0` is unserved power (`P_deficit[t, n]`) and `Residual < 0` is surplus (`-P_curtail[t, n]`).
"""

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.common.jit_overload import njit
from firm_ce.common.typing import npfloat


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def any_gt_1d(arr, tol):
    for i in range(arr.shape[0]):
        if arr[i] > tol:
            return True
    return False


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def any_gt_2d(arr, tol):
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if arr[i, j] > tol:
                return True
    return False


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateUnbalancedt(solution, t):
    """Updates nodal netload after accounting for net transmission imports at timestep `t`."""
    for n in range(solution.static.N_nodes):
        solution.operations.P_unbalanced[t, n] = solution.operations.P_netload[t, n] - solution.operations.P_import[t, n]


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetHydroMinGen(solution, t, n, h):
    """Must-run power floor (GW) for hydro asset `h` when natural inflow exceeds remaining reservoir capacity."""
    prev_soc = solution.operations.Soc0_hyd[n, h] if t == 0 else solution.operations.Soc_hyd[t - 1, n, h]
    excess_e = prev_soc + solution.static.Infl_hyd[t, n, h] - solution.assets.C_hyd_E[n, h]
    excess_p = excess_e * solution.static.Eff_hyd_dis[h] / solution.static.resolution
    return max(0.0, min(solution.assets.C_hyd_P[n, h], excess_p))


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetPhesMinGen(solution, t, n):
    """Must-run power floor (GW) for open-loop PHES (`s=0`) when natural inflow exceeds remaining storage capacity."""
    prev_soc = solution.operations.Soc0_stor[n, 0] if t == 0 else solution.operations.Soc_stor[t - 1, n, 0]
    excess_e = prev_soc + solution.static.Infl_phes[t, n] - solution.assets.C_stor_E[n, 0]
    excess_p = excess_e * solution.static.Eff_stor_dis[0] / solution.static.resolution
    return max(0.0, min(solution.assets.C_stor_P[n, 0], excess_p))


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetNaiveCurtailDeficit(solution, t):
    """
    Step 1 of ForwardPassRenewables: locks in must-run hydro and open-loop PHES spill-prevention floors,
    resets step `t` storage charge/discharge arrays, and partitions remaining load into `P_deficit` vs `P_curtail`.
    """
    has_deficit = False
    has_curtail = False
    for n in range(solution.static.N_nodes):
        unbal = solution.operations.P_unbalanced[t, n]

        for h in range(solution.static.N_hyd):
            min_hyd = GetHydroMinGen(solution, t, n, h)
            solution.operations.P_hyd[t, n, h] = min_hyd
            unbal -= min_hyd

        min_phes = GetPhesMinGen(solution, t, n)
        solution.operations.P_discharge[t, n, 0] = min_phes
        solution.operations.P_charge[t, n, 0] = 0.0
        for s in range(1, solution.static.N_stor):
            solution.operations.P_discharge[t, n, s] = 0.0
            solution.operations.P_charge[t, n, s] = 0.0
        unbal -= min_phes

        if unbal > TOLERANCE:
            solution.operations.P_deficit[t, n] = unbal
            solution.operations.P_curtail[t, n] = 0.0
            has_deficit = True
        elif unbal < -TOLERANCE:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = -unbal
            has_curtail = True
        else:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = 0.0

    solution.operations.W_has_deficit = has_deficit
    solution.operations.W_has_curtail = has_curtail


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def _charge_local_node(solution, t, n, unbal):
    """Charges local storage from shortest to longest duration (`s = 3 -> 0`) when `unbal < 0`."""
    res = solution.static.resolution
    zero = npfloat(0.0)
    for s in range(solution.static.N_stor - 1, -1, -1):
        prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
        if s == 0:
            prev_soc += solution.static.Infl_phes[t, n]
        charge_cap = (solution.assets.C_stor_E[n, s] - prev_soc) / solution.static.Eff_stor_chg[s] / res
        charge_amt = -unbal
        p_cap = solution.assets.C_stor_P[n, s]
        if p_cap < charge_amt:
            charge_amt = p_cap
        if charge_cap < charge_amt:
            charge_amt = charge_cap
        if charge_amt < zero or solution.operations.P_discharge[t, n, s] > TOLERANCE:
            charge_amt = zero
        solution.operations.P_charge[t, n, s] = charge_amt
        unbal += charge_amt
    return unbal


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def _discharge_local_storage_tiers(solution, t, n, unbal):
    """Discharges local storage from shortest to longest duration (`s = 3 -> 0`) when `unbal > 0`."""
    res = solution.static.resolution
    for s in range(solution.static.N_stor - 1, -1, -1):
        if solution.operations.P_charge[t, n, s] > TOLERANCE:
            continue
        prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
        if s == 0:
            prev_soc += solution.static.Infl_phes[t, n]
        rem_p = solution.assets.C_stor_P[n, s] - solution.operations.P_discharge[t, n, s]
        rem_e = prev_soc * solution.static.Eff_stor_dis[s] / res - solution.operations.P_discharge[t, n, s]
        discharge_amt = max(0.0, min(unbal, rem_p, rem_e))
        solution.operations.P_discharge[t, n, s] += discharge_amt
        unbal -= discharge_amt
    return unbal


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def _discharge_local_hydro_tier(solution, t, n, h, unbal):
    """Discharges local hydro asset `h` against remaining positive `unbal`."""
    res = solution.static.resolution
    prev_soc = solution.operations.Soc0_hyd[n, h] if t == 0 else solution.operations.Soc_hyd[t - 1, n, h]
    rem_p = solution.assets.C_hyd_P[n, h] - solution.operations.P_hyd[t, n, h]
    rem_e = (
        (prev_soc + solution.static.Infl_hyd[t, n, h]) * solution.static.Eff_hyd_dis[h] / res
        - solution.operations.P_hyd[t, n, h]
    )
    discharge_amt = max(0.0, min(unbal, rem_p, rem_e))
    solution.operations.P_hyd[t, n, h] += discharge_amt
    return unbal - discharge_amt


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def _discharge_local_node(solution, t, n, unbal):
    """Local reserve discharge merit order: pondage (h=0) -> storage (s=3..0) -> seasonal reservoir (h=1)."""
    unbal = _discharge_local_hydro_tier(solution, t, n, 0, unbal)
    unbal = _discharge_local_storage_tiers(solution, t, n, unbal)
    unbal = _discharge_local_hydro_tier(solution, t, n, 1, unbal)
    return unbal


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateLocalChargeDischarge(solution, t):
    """
    Fused local storage charge/discharge pass after initial network curtailment balancing.
    Uses must-run hydro/PHES floors already populated by `GetNaiveCurtailDeficit`.
    """
    has_deficit = False
    has_curtail = False

    for n in range(solution.static.N_nodes):
        unbal = (
            solution.operations.P_unbalanced[t, n]
            - solution.operations.P_hyd[t, n, 0]
            - solution.operations.P_hyd[t, n, 1]
            - solution.operations.P_discharge[t, n, 0]
        )

        if unbal < -TOLERANCE:
            unbal = _charge_local_node(solution, t, n, unbal)
            solution.operations.P_deficit[t, n] = 0.0
            if unbal < -TOLERANCE:
                solution.operations.P_curtail[t, n] = -unbal
                has_curtail = True
            else:
                solution.operations.P_curtail[t, n] = 0.0

        elif unbal > TOLERANCE:
            unbal = _discharge_local_node(solution, t, n, unbal)
            solution.operations.P_curtail[t, n] = 0.0
            if unbal > TOLERANCE:
                solution.operations.P_deficit[t, n] = unbal
                has_deficit = True
            else:
                solution.operations.P_deficit[t, n] = 0.0
        else:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = 0.0

    solution.operations.W_has_deficit = has_deficit
    solution.operations.W_has_curtail = has_curtail


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateLocalCharge(solution, t):
    """Recalculates local storage charging after importing surplus power from other nodes."""
    has_deficit = False
    has_curtail = False

    for n in range(solution.static.N_nodes):
        unbal = solution.operations.P_unbalanced[t, n]

        for h in range(solution.static.N_hyd):
            unbal -= solution.operations.P_hyd[t, n, h]
        for s in range(solution.static.N_stor):
            unbal -= solution.operations.P_discharge[t, n, s]
            solution.operations.P_charge[t, n, s] = 0.0

        solution.operations.P_deficit[t, n] = 0.0
        solution.operations.P_curtail[t, n] = 0.0

        if unbal < -TOLERANCE:
            unbal = _charge_local_node(solution, t, n, unbal)
            if unbal < -TOLERANCE:
                solution.operations.P_curtail[t, n] = -unbal
                has_curtail = True
        elif unbal > TOLERANCE:
            solution.operations.P_deficit[t, n] = unbal
            has_deficit = True

    solution.operations.W_has_curtail = has_curtail
    solution.operations.W_has_deficit = has_deficit


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateLocalDischarge(solution, t):
    """Recalculates local reserve discharging after committing reserve exports to other nodes."""
    has_deficit = False
    has_curtail = False

    for n in range(solution.static.N_nodes):
        unbal = solution.operations.P_unbalanced[t, n]

        for s in range(solution.static.N_stor):
            unbal += solution.operations.P_charge[t, n, s]

        min_phes = GetPhesMinGen(solution, t, n)
        solution.operations.P_discharge[t, n, 0] = min_phes
        unbal -= min_phes
        for s in range(1, solution.static.N_stor):
            solution.operations.P_discharge[t, n, s] = 0.0

        for h in range(solution.static.N_hyd):
            min_hyd = GetHydroMinGen(solution, t, n, h)
            solution.operations.P_hyd[t, n, h] = min_hyd
            unbal -= min_hyd

        if unbal > TOLERANCE:
            unbal = _discharge_local_node(solution, t, n, unbal)
            if unbal > TOLERANCE:
                solution.operations.P_deficit[t, n] = unbal
                solution.operations.P_curtail[t, n] = 0.0
                has_deficit = True
            else:
                solution.operations.P_deficit[t, n] = 0.0
                solution.operations.P_curtail[t, n] = 0.0
        elif unbal < -TOLERANCE:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = -unbal
            has_curtail = True
        else:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = 0.0

    solution.operations.W_has_deficit = has_deficit
    solution.operations.W_has_curtail = has_curtail


@njit(fastmath=False, boundscheck=BOUNDSCHECK)  # llvm compiler bug on linux with fastmath=True
def GetLongDurSurplust(solution, t, Msurplust):
    """Populates `Msurplust[n]` with remaining discharge headroom from seasonal hydro (`h=1`) and PHES (`s=1, 0`)."""
    res = solution.static.resolution
    zero = npfloat(0.0)
    has_surplus = False
    for n in range(solution.static.N_nodes):
        prev_hyd = solution.operations.Soc0_hyd[n, 1] if t == 0 else solution.operations.Soc_hyd[t - 1, n, 1]
        discharge_cap_hyd = (prev_hyd + solution.static.Infl_hyd[t, n, 1]) * solution.static.Eff_hyd_dis[1] / res
        hyd_cap = solution.assets.C_hyd_P[n, 1]
        if discharge_cap_hyd < hyd_cap:
            hyd_cap = discharge_cap_hyd
        surplus = hyd_cap - solution.operations.P_hyd[t, n, 1]
        if surplus < zero:
            surplus = zero

        for s in (1, 0):
            prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
            if s == 0:
                prev_soc += solution.static.Infl_phes[t, n]
            discharge_cap_sto = prev_soc * solution.static.Eff_stor_dis[s] / res
            sto_cap = solution.assets.C_stor_P[n, s]
            if discharge_cap_sto < sto_cap:
                sto_cap = discharge_cap_sto
            add_s = sto_cap - solution.operations.P_discharge[t, n, s]
            if add_s > zero and solution.operations.P_charge[t, n, s] <= TOLERANCE:
                surplus += add_s

        Msurplust[n] = surplus
        if surplus > TOLERANCE:
            has_surplus = True
    return has_surplus


@njit(fastmath=False, boundscheck=BOUNDSCHECK)  # llvm compiler bug on linux with fastmath=True
def GetShortDurSurplust(solution, t, Msurplust):
    """Populates `Msurplust[n]` with remaining discharge headroom from pondage (`h=0`) and batteries (`s=3, 2`)."""
    res = solution.static.resolution
    zero = npfloat(0.0)
    has_surplus = False
    for n in range(solution.static.N_nodes):
        prev_hyd = solution.operations.Soc0_hyd[n, 0] if t == 0 else solution.operations.Soc_hyd[t - 1, n, 0]
        discharge_cap_hyd = (prev_hyd + solution.static.Infl_hyd[t, n, 0]) * solution.static.Eff_hyd_dis[0] / res
        hyd_cap = solution.assets.C_hyd_P[n, 0]
        if discharge_cap_hyd < hyd_cap:
            hyd_cap = discharge_cap_hyd
        surplus = hyd_cap - solution.operations.P_hyd[t, n, 0]
        if surplus < zero:
            surplus = zero

        for s in range(solution.static.N_stor - 1, 1, -1):
            prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
            discharge_cap_sto = prev_soc * solution.static.Eff_stor_dis[s] / res
            sto_cap = solution.assets.C_stor_P[n, s]
            if discharge_cap_sto < sto_cap:
                sto_cap = discharge_cap_sto
            add_s = sto_cap - solution.operations.P_discharge[t, n, s]
            if add_s > zero and solution.operations.P_charge[t, n, s] <= TOLERANCE:
                surplus += add_s

        Msurplust[n] = surplus
        if surplus > TOLERANCE:
            has_surplus = True
    return has_surplus


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def CommitTrickle(solution, t):
    """
    Forward ledger update during `UpdateDynamics` (after a reverse pre-charging pass):
    clamps reverse-pass charge/discharge/hydro allocations to physical energy bounds,
    and discharges newly pre-charged storage energy into any remaining nodal deficits (`unbal > TOLERANCE`).
    """
    res = solution.static.resolution
    zero = npfloat(0.0)
    has_deficit = False
    has_curtail = False
    for n in range(solution.static.N_nodes):
        unbal = solution.operations.P_unbalanced[t, n]

        for s in range(solution.static.N_stor):
            prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
            if s == 0:
                prev_soc += solution.static.Infl_phes[t, n]

            max_chg = (solution.assets.C_stor_E[n, s] - prev_soc) / solution.static.Eff_stor_chg[s] / res
            if max_chg < zero:
                max_chg = zero
            if solution.operations.P_charge[t, n, s] > max_chg:
                solution.operations.P_charge[t, n, s] = max_chg

            max_dis = prev_soc * solution.static.Eff_stor_dis[s] / res
            if max_dis < zero:
                max_dis = zero
            if solution.operations.P_discharge[t, n, s] > max_dis:
                solution.operations.P_discharge[t, n, s] = max_dis

            unbal += solution.operations.P_charge[t, n, s] - solution.operations.P_discharge[t, n, s]
        for h in range(solution.static.N_hyd):
            prev_hyd = solution.operations.Soc0_hyd[n, h] if t == 0 else solution.operations.Soc_hyd[t - 1, n, h]
            max_hyd = (prev_hyd + solution.static.Infl_hyd[t, n, h]) * solution.static.Eff_hyd_dis[h] / res
            if max_hyd < zero:
                max_hyd = zero
            if solution.operations.P_hyd[t, n, h] > max_hyd:
                solution.operations.P_hyd[t, n, h] = max_hyd
            unbal -= solution.operations.P_hyd[t, n, h]
        for m in range(solution.static.N_baseload):
            unbal -= solution.operations.P_base_flex[t, n, m]
        for k in range(solution.static.N_peak):
            unbal -= solution.operations.P_peak[t, n, k]

        if unbal > TOLERANCE:
            unbal = _discharge_local_storage_tiers(solution, t, n, unbal)

        if unbal > TOLERANCE:
            solution.operations.P_deficit[t, n] = unbal
            solution.operations.P_curtail[t, n] = 0.0
            has_deficit = True
        elif unbal < -TOLERANCE:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = -unbal
            has_curtail = True
        else:
            solution.operations.P_deficit[t, n] = 0.0
            solution.operations.P_curtail[t, n] = 0.0

    solution.operations.W_has_deficit = has_deficit
    solution.operations.W_has_curtail = has_curtail


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def UpdateSOCt(solution, t):
    """Commits end-of-interval storage and hydro reservoir states of charge and overflow spillages at step `t`."""
    res = solution.static.resolution
    for n in range(solution.static.N_nodes):
        for h in range(solution.static.N_hyd):
            prev_hyd = (
                solution.operations.Soc0_hyd[n, h] if t == 0 else solution.operations.Soc_hyd[t - 1, n, h]
            )
            theoretical_soc = (
                prev_hyd
                + solution.static.Infl_hyd[t, n, h]
                - (solution.operations.P_hyd[t, n, h] / solution.static.Eff_hyd_dis[h] * res)
            )
            solution.operations.Spill_hyd[t, n, h] = max(0.0, theoretical_soc - solution.assets.C_hyd_E[n, h])
            solution.operations.Soc_hyd[t, n, h] = min(solution.assets.C_hyd_E[n, h], theoretical_soc)

        for s in range(solution.static.N_stor):
            prev_soc = solution.operations.Soc0_stor[n, s] if t == 0 else solution.operations.Soc_stor[t - 1, n, s]
            net_charge = res * (
                solution.operations.P_charge[t, n, s] * solution.static.Eff_stor_chg[s]
                - solution.operations.P_discharge[t, n, s] / solution.static.Eff_stor_dis[s]
            )
            theoretical_soc = prev_soc + net_charge
            if s == 0:
                theoretical_soc += solution.static.Infl_phes[t, n]
                solution.operations.Spill_phes[t, n] = max(0.0, theoretical_soc - solution.assets.C_stor_E[n, 0])

            solution.operations.Soc_stor[t, n, s] = min(solution.assets.C_stor_E[n, s], theoretical_soc)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ResetAnnualBudgets(solution):
    solution.operations.W_rem_peak_budget[:, :] = solution.static.B_peak


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetBaseloadHeadroom(solution, t, n, m):
    """Available flexible baseload power headroom (GW) for tier `m` at `(t, n)`."""
    return max(0.0, solution.assets.C_base_flex[n, m] - solution.operations.P_base_flex[t, n, m])


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def DispatchBaseload(solution, t, n, m, amount):
    """Commits `amount` (GW) to flexible baseload tier `m` at `(t, n)`."""
    solution.operations.P_base_flex[t, n, m] += amount


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def GetTotalBaseloadHeadroomBound(solution):
    """Sound upper bound on total remaining deliverable flexible baseload energy (GWh) across the horizon."""
    intervals = solution.static.N_intervals
    res = solution.static.resolution
    total = 0.0
    for m in range(solution.static.N_baseload):
        rem = (solution.assets.C_base_flex[:, m].sum() * intervals - solution.operations.P_base_flex[:, :, m].sum()) * res
        if rem > 0.0:
            total += rem
    return total


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def GetPeakHeadroom(solution, t, n, k):
    """Available power headroom (GW) for flexible tier `k` at `(t, n)`, capped by annual fuel budget for `k in {0, 1}`."""
    power_headroom = (
        solution.assets.C_peak[n, k] * solution.static.Avail_peak[n, k]
        - solution.operations.P_peak[t, n, k]
    )
    if k == 2:
        return max(0.0, power_headroom)

    year = solution.static.year_of_interval[t]
    budget_headroom = solution.operations.W_rem_peak_budget[year, k] / solution.static.resolution
    return max(0.0, min(power_headroom, budget_headroom))


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def DispatchPeak(solution, t, n, k, amount):
    """Commits `amount` (GW) to flexible generator `k` and depletes the shared annual fuel budget (GWh) if `k != 2`."""
    solution.operations.P_peak[t, n, k] += amount
    if k != 2:
        year = solution.static.year_of_interval[t]
        solution.operations.W_rem_peak_budget[year, k] -= amount * solution.static.resolution


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def GetTotalPeakHeadroomBound(solution):
    """Sound upper bound on total remaining deliverable peaking energy (GWh) across the horizon (`k = 0..2`)."""
    intervals = solution.static.N_intervals
    res = solution.static.resolution

    gas_cap = (solution.assets.C_peak[:, 2] * solution.static.Avail_peak[:, 2]).sum()
    gas_headroom = (gas_cap * intervals - solution.operations.P_peak[:, :, 2].sum()) * res

    biomass_cap = (solution.assets.C_peak[:, 0] * solution.static.Avail_peak[:, 0]).sum()
    biomass_power = (biomass_cap * intervals - solution.operations.P_peak[:, :, 0].sum()) * res
    biomass_budget = solution.operations.W_rem_peak_budget[:, 0].sum()
    biomass_headroom = min(biomass_power, biomass_budget)

    biogas_cap = (solution.assets.C_peak[:, 1] * solution.static.Avail_peak[:, 1]).sum()
    biogas_power = (biogas_cap * intervals - solution.operations.P_peak[:, :, 1].sum()) * res
    biogas_budget = solution.operations.W_rem_peak_budget[:, 1].sum()
    biogas_headroom = min(biogas_power, biogas_budget)

    return max(0.0, gas_headroom) + max(0.0, biomass_headroom) + max(0.0, biogas_headroom)
