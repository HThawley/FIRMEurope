# type: ignore
"""
Horizon-wide chronological dispatch orchestrator for the Tensor Backend.
See `docs/tensor/README.md` and `firm_ce.tensor.entities` (`static.py`, `assets.py`, `operations.py`, `costs.py`)
for tensor prefix/suffix (`N_*`, `Ex_*`, `C_*`, `Cnew_*`, `F_*`, `V_*`, `Cf_*`, `Infl_*`, `B_*`, `P_*`,
`Soc_*`, `Soc0_*`, `Spill_*`, `Eff_*`, `X_*`, `W_*`) and technology index conventions.
"""

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.common.jit_overload import njit
from firm_ce.tensor.dynamics import GetTotalPeakHeadroomBound, ResetAnnualBudgets, any_gt_2d
from firm_ce.tensor.forward_pass import ForwardPassPeak, ForwardPassRenewables
from firm_ce.tensor.reverse_pass import ReversePassHydro, ReversePassPeak, UpdateDynamics


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def Simulate(solution):
    """
    Executes the 4-pass chronological energy balance across the modelling horizon:
      Pass 1 (Forward) : VRE, transmission, storage, and hydro (`ForwardPassRenewables`).
      Pass 2 (Reverse) : Pre-charge storage ahead of deficits using spare hydro/storage (`ReversePassHydro`),
                         followed by a forward state-of-charge & discharge update (`UpdateDynamics`).
      Pass 3 (Forward) : Dispatch flexible generators (biomass, biogas, OCGT) against remaining deficits (`ForwardPassPeak`).
      Pass 4 (Reverse) : Pre-charge storage ahead of remaining deficits using spare flexible generation (`ReversePassPeak`),
                         followed by a final forward update (`UpdateDynamics`).
    """
    ResetAnnualBudgets(solution)

    # Pass 1 & Pass 2: Zero-marginal-cost renewables, storage, hydro, and reverse hydro/storage pre-charging
    ForwardPassRenewables(solution)
    ReversePassHydro(solution)
    UpdateDynamics(solution)

    has_deficit = any_gt_2d(solution.operations.P_deficit, TOLERANCE)
    if feasible_early_exit(solution, not has_deficit):
        return

    # Pass 3: Contemporaneous flexible generator dispatch (Biomass -> Biogas -> OCGT)
    ForwardPassPeak(solution)
    res = solution.static.resolution
    total_deficit = solution.operations.P_deficit.sum() * res

    if feasible_early_exit(solution, total_deficit <= solution.static.allowance):
        return

    # Cheap upper-bound pruning: reject immediately if remaining deficit exceeds 90% of all remaining peak headroom
    total_peak_headroom = GetTotalPeakHeadroomBound(solution)
    if total_deficit > total_peak_headroom * 0.9:
        solution.feasible = False
        solution.estimated_deficit = total_deficit - total_peak_headroom * 0.8
        solution.simulated = True
        return

    # Pass 4: Reverse flexible-generator pre-charging of storage ahead of remaining deficit blocks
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
