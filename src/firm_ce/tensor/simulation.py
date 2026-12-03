# type: ignore
"""
Horizon-wide chronological dispatch orchestrator for the Tensor Backend.
See `docs/tensor/README.md` and `firm_ce.tensor.entities` (`static.py`, `assets.py`, `operations.py`, `costs.py`)
for tensor prefix/suffix (`N_*`, `Ex_*`, `C_*`, `Cnew_*`, `F_*`, `V_*`, `Cf_*`, `Infl_*`, `B_*`, `P_*`,
`Soc_*`, `Soc0_*`, `Spill_*`, `Eff_*`, `X_*`, `W_*`) and technology index conventions.
"""

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.common.jit_overload import njit
from firm_ce.tensor.dynamics import (
    GetTotalBaseloadHeadroomBound,
    GetTotalPeakHeadroomBound,
    ResetAnnualBudgets,
    any_gt_2d,
)
from firm_ce.tensor.forward_pass import ForwardPassBaseload, ForwardPassPeak, ForwardPassRenewables
from firm_ce.tensor.reverse_pass import ReversePassBaseload, ReversePassHydro, ReversePassPeak, UpdateDynamics


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def Simulate(solution):
    """
    Executes the 6-pass chronological energy balance across the modelling horizon:
      Pass 1a  (Forward) : VRE, must-run baseload floor, transmission, storage, and hydro (`ForwardPassRenewables`).
      Pass 1b  (Reverse) : Pre-charge storage ahead of deficits using spare hydro/storage (`ReversePassHydro`),
                          followed by a forward state-of-charge & discharge update (`UpdateDynamics`).
      Pass 2a (Forward) : Dispatch flexible portion of baseload tiers (`m = 0..N_baseload-1`: nuclear)
                          against remaining deficits (`ForwardPassBaseload`).
      Pass 2b (Reverse) : Pre-charge storage ahead of remaining deficits using spare flexible baseload
                          (`ReversePassBaseload`), followed by `UpdateDynamics`.
      Pass 3a (Forward) : Dispatch flexible peaking tiers (`k = 0..2`: biomass, biogas, OCGT)
                          against remaining deficits (`ForwardPassPeak`).
      Pass 3b (Reverse) : Pre-charge storage ahead of remaining deficits using spare flexible peaking
                          (`ReversePassPeak`), followed by a final `UpdateDynamics`.
    """
    ResetAnnualBudgets(solution)

    # Pass 1 & Pass 2: Zero-marginal-cost renewables, must-run baseload floor, storage, hydro, and reverse hydro pre-charging
    ForwardPassRenewables(solution)
    ReversePassHydro(solution)
    UpdateDynamics(solution)

    has_deficit = any_gt_2d(solution.operations.P_deficit, TOLERANCE)
    if feasible_early_exit(solution, not has_deficit):
        return

    res = solution.static.resolution
    has_baseload_flex = any_gt_2d(solution.assets.C_base_flex, TOLERANCE)

    # Pass 3a & 3b: Dedicated flexible baseload (m = 0..N_baseload-1) forward + reverse pre-charging loop
    if has_baseload_flex:
        ForwardPassBaseload(solution)
        total_deficit = solution.operations.P_deficit.sum() * res
        if feasible_early_exit(solution, total_deficit <= solution.static.allowance):
            return

        # Cheap upper-bound pruning before ReversePassBaseload: reject if deficit > 90% of all remaining baseload + peak headroom
        total_headroom = GetTotalBaseloadHeadroomBound(solution) + GetTotalPeakHeadroomBound(solution)
        if total_deficit > total_headroom * 0.9:
            solution.feasible = False
            solution.estimated_deficit = total_deficit - total_headroom * 0.8
            solution.simulated = True
            return

        ReversePassBaseload(solution)
        UpdateDynamics(solution)
        total_deficit = solution.operations.P_deficit.sum() * res
        if feasible_early_exit(solution, total_deficit <= solution.static.allowance):
            return

    # Pass 4a: Contemporaneous flexible peaking dispatch (Biomass k=0 -> Biogas k=1 -> OCGT k=2)
    ForwardPassPeak(solution)
    total_deficit = solution.operations.P_deficit.sum() * res

    if feasible_early_exit(solution, total_deficit <= solution.static.allowance):
        return

    # Cheap upper-bound pruning before ReversePassPeak: reject if deficit > 90% of remaining peaking headroom (k=0..2)
    total_peak_headroom = GetTotalPeakHeadroomBound(solution)
    if total_deficit > total_peak_headroom * 0.9:
        solution.feasible = False
        solution.estimated_deficit = total_deficit - total_peak_headroom * 0.8
        solution.simulated = True
        return

    # Pass 4b: Reverse flexible-peaking pre-charging of storage ahead of remaining deficit blocks
    ReversePassPeak(solution)
    UpdateDynamics(solution)

    final_deficit = solution.operations.P_deficit.sum() * res
    solution.estimated_deficit = final_deficit
    solution.feasible = final_deficit <= solution.static.allowance
    solution.simulated = True
    return


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def feasible_early_exit(solution, condition):
    if condition:
        solution.feasible = True
        solution.estimated_deficit = 0.0
        solution.simulated = True
        return True
    return False
