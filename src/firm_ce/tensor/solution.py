# type: ignore
import numpy as np

from firm_ce.common.constants import JIT_ENABLED, NUM_THREADS, FASTMATH, BOUNDSCHECK
from firm_ce.common.jit_overload import jitclass, njit, prange
from firm_ce.common.typing import boolean, nbfloat, npfloat, TypedDict, nbintp, npintp
from firm_ce.system.costs_common import apportion_new_phes, compute_soc_cost_multiplier
from firm_ce.tensor.entities.assets import AssetTensor, AssetTensorType, reset_assets
from firm_ce.tensor.entities.operations import OperationTensor, OperationTensorType, reset_operations
from firm_ce.tensor.entities.static import StaticTensorType
from firm_ce.tensor.simulation import Simulate

# Column indices in SolutionTensor.nodal_energy (shape: N_nodes x 14)
# 0: pfix, 1: psat, 2: offw, 3: onsw, 4: nuke, 5: nlte,
# 6: biom, 7: biog, 8: ocgt, 9: phes_dis, 10: b4_dis, 11: b2_dis, 12: curtail, 13: transmission
N_ENERGY_COMPONENTS = 14

# Column indices in MGA energy space (projected by ExtractEnergySpaceTensor; 10 components)
# 0: pv (pfix + psat), 1: offw, 2: onsw, 3: nuke (nuke + nlte), 4: bioe (biom + biog),
# 5: ocgt, 6: phes_dis, 7: bess_dis (b4_dis + b2_dis), 8: curtail, 9: transmission
N_MGA_ENERGY_COMPONENTS = 10

# Integer codes for Numba energy-space extraction
NORM_RELATIVE = npintp(0)
NORM_ABSOLUTE = npintp(1)

AGG_NONE = npintp(0)
AGG_UNIT_TYPE = npintp(1)
AGG_NODE = npintp(2)
AGG_TECH_GROUP = npintp(3)

if JIT_ENABLED:
    from numba import set_num_threads

    set_num_threads(int(NUM_THREADS))

    solution_spec = [
        # -- Solution Specification --
        ("x", nbfloat[:]),
        # -- Objects --
        ("static", StaticTensorType),
        ("assets", AssetTensorType),
        ("operations", OperationTensorType),
        # -- Pre-allocated Nodal Operational Summary --
        ("nodal_energy", nbfloat[:, :]),
        ("nodal_aaph_gen", nbfloat[:]),
        ("nodal_eph_gen", nbfloat[:]),
        # -- State variables --
        ("simulated", boolean),
        ("evaluated", boolean),
        ("prepped_for_post", boolean),
        # -- Computed Stats --
        ("estimated_deficit", nbfloat),
        ("penalties", nbfloat),
        ("feasible", boolean),
        ("net_soc_delta_gwh", nbfloat),
        ("soc_cost_multiplier", nbfloat),
        ("total_annual_cost", nbfloat),
        ("lcoe", nbfloat),
    ]
else:
    solution_spec = []


@jitclass(solution_spec)
class SolutionTensor:
    def __init__(
        self,
        x: np.ndarray[npfloat],
        static: StaticTensorType,
    ):
        self.x = x
        self.static = static
        self.assets = AssetTensor(x, self.static)
        self.operations = OperationTensor(self.static, self.assets)

        self.nodal_energy = np.zeros((self.static.N_nodes, N_ENERGY_COMPONENTS), dtype=npfloat)
        self.nodal_aaph_gen = np.zeros(self.static.N_nodes, dtype=npfloat)
        self.nodal_eph_gen = np.zeros(self.static.N_nodes, dtype=npfloat)

        self.simulated = False
        self.evaluated = False
        self.prepped_for_post = False

        self.estimated_deficit = -1.0
        self.penalties = -1.0
        self.feasible = True
        self.net_soc_delta_gwh = 0.0
        self.soc_cost_multiplier = 1.0
        self.total_annual_cost = -1.0
        self.lcoe = -1.0


if JIT_ENABLED:
    SolutionTensorType = SolutionTensor.class_type.instance_type
else:
    SolutionTensorType = SolutionTensor


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ResetSolution(solution: SolutionTensor, x: np.ndarray[npfloat]) -> None:
    solution.x = x
    reset_assets(solution.assets, x, solution.static)
    reset_operations(solution.operations, solution.static, solution.assets)
    solution.nodal_energy[:, :] = npfloat(0.0)
    solution.nodal_aaph_gen[:] = npfloat(0.0)
    solution.nodal_eph_gen[:] = npfloat(0.0)
    solution.simulated = False
    solution.evaluated = False
    solution.feasible = True
    solution.estimated_deficit = npfloat(-1.0)
    solution.penalties = npfloat(-1.0)
    solution.net_soc_delta_gwh = npfloat(0.0)
    solution.soc_cost_multiplier = npfloat(1.0)
    solution.total_annual_cost = npfloat(-1.0)
    solution.lcoe = npfloat(-1.0)


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def CalculateCost(
    solution: SolutionTensorType,
):
    a = solution.assets
    o = solution.operations
    s = solution.static
    c = s.costs
    E = solution.nodal_energy

    E[:, :] = npfloat(0.0)
    solution.nodal_aaph_gen[:] = npfloat(0.0)
    solution.nodal_eph_gen[:] = npfloat(0.0)

    # Single-pass time accumulation over intervals into nodal_energy (shape: N_nodes x 14)
    for t in range(s.N_intervals):
        for n in range(s.N_nodes):
            E[n, 4] += o.P_base_flex[t, n, 0]  # Flexible nuclear (m=0), temporarily accumulated in E[n, 4]
            E[n, 6] += o.P_peak[t, n, 0]  # Biomass (k=0)
            E[n, 7] += o.P_peak[t, n, 1]  # Biogas (k=1)
            E[n, 8] += o.P_peak[t, n, 2]  # OCGT (k=2)
            E[n, 9] += o.P_discharge[t, n, 0] + o.P_discharge[t, n, 1]  # All PHES for MGA energy space
            E[n, 10] += o.P_discharge[t, n, 2]  # B4 (s=2)
            E[n, 11] += o.P_discharge[t, n, 3]  # B2 (s=3)
            E[n, 12] += np.abs(o.P_curtail[t, n])
            E[n, 13] += 0.5 * np.abs(o.P_import[t, n])
            solution.nodal_aaph_gen[n] += o.P_discharge[t, n, 1]

    cost = s.legacy_costs

    for n in range(s.N_nodes):
        # Convert pre-summed VRE capacity factors into gross energy
        E[n, 0] = s.Cf_pfix_sum[n] * a.C_pfix[n]
        E[n, 1] = s.Cf_psat_sum[n] * a.C_psat[n]
        E[n, 2] = s.Cf_offw_sum[n] * a.C_offw[n]
        E[n, 3] = s.Cf_onsw_sum[n] * a.C_onsw[n]

        # Apportion total nuclear generation (must-run floor + flexible m=0) between new nuke and LTE nuke
        if a.C_nuke[n] > npfloat(0.0):
            nuke_tot = npfloat(s.N_intervals) * a.C_base_floor[n, 0] + E[n, 4]
            nlte_share = a.C_nlte[n] / a.C_nuke[n]
            E[n, 4] = nuke_tot * (npfloat(1.0) - nlte_share)
            E[n, 5] = nuke_tot * nlte_share
        else:
            E[n, 4] = npfloat(0.0)
            E[n, 5] = npfloat(0.0)

        # Apportion new-build PHES into AA and E
        p_aa, e_aa, p_e, e_e = apportion_new_phes(a.Cnew_phes_P[n], a.Cnew_phes_E[n], c.E_aa_max[n])

        # Apportion closed-loop PHES discharge (s=1) across clphes, aa_phes, and e_phes by power capacity
        tot_s1_dis = solution.nodal_aaph_gen[n]
        s1_ratio = tot_s1_dis / a.C_stor_P[n, 1] if a.C_stor_P[n, 1] > 0.0 else npfloat(0.0)
        solution.nodal_aaph_gen[n] = s1_ratio * p_aa
        solution.nodal_eph_gen[n] = s1_ratio * p_e

        # Fixed Costs
        cost += a.C_pfix[n] * c.F_pfix[n]
        cost += a.C_psat[n] * c.F_psat[n]
        cost += a.C_offw[n] * c.F_offw[n]
        cost += a.C_onsw[n] * c.F_onsw[n]
        cost += a.C_peak[n, 1] * c.F_biog[n]
        cost += a.C_peak[n, 0] * c.F_biom[n]
        cost += a.C_peak[n, 2] * c.F_ocgt[n]
        cost += (a.C_nuke[n] - a.C_nlte[n]) * c.F_nuke[n]
        cost += a.C_nlte[n] * c.F_nlte[n]
        cost += p_aa * c.F_aa_phes_P[n] + e_aa * c.F_aa_phes_E[n]
        cost += p_e * c.F_e_phes_P[n] + e_e * c.F_e_phes_E[n]
        cost += a.C_stor_P[n, 2] * c.F_b4_P[n]
        cost += a.C_stor_P[n, 3] * c.F_b2_P[n]

        # Variable Costs (using pre-summed nodal totals)
        cost += E[n, 4] * c.V_nuke[n]
        cost += E[n, 5] * c.V_nlte[n]
        cost += (solution.nodal_aaph_gen[n] + solution.nodal_eph_gen[n]) * c.V_phes[n]
        cost += E[n, 6] * c.V_biom[n]
        cost += E[n, 7] * c.V_biog[n]
        cost += E[n, 8] * c.V_ocgt[n]

    for n in range(s.N_hvi):
        cost += a.C_lines[n] * c.F_lines[n]

    net_soc_delta_gwh = npfloat(0.0)
    if s.N_intervals > 0:
        t_last = s.N_intervals - 1
        for n in range(s.N_nodes):
            for st in range(s.N_stor):
                net_soc_delta_gwh += (o.Soc_stor[t_last, n, st] - o.Soc0_stor[n, st]) * s.Eff_stor_dis[st]
            for h in range(s.N_hyd):
                net_soc_delta_gwh += (o.Soc_hyd[t_last, n, h] - o.Soc0_hyd[n, h]) * s.Eff_hyd_dis[h]

    solution.net_soc_delta_gwh = net_soc_delta_gwh
    soc_mult = compute_soc_cost_multiplier(net_soc_delta_gwh, s.mean_annual_demand_mwh * s.years_float)
    solution.soc_cost_multiplier = soc_mult
    cost *= soc_mult

    solution.total_annual_cost = cost
    solution.lcoe = cost / s.mean_annual_demand_mwh


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ExtractDetailsTensor(
    solution: SolutionTensorType,
    details_slice: nbfloat[:],
) -> None:
    """
    O(N_nodes) extraction of system-wide unit-type operational totals from `solution.nodal_energy`.
    Zero time-series iteration required.
    """
    E = solution.nodal_energy
    aaph_gen = solution.nodal_aaph_gen
    eph_gen = solution.nodal_eph_gen
    n_nodes = solution.static.N_nodes

    details_slice[:] = npfloat(0.0)
    details_slice[0] = solution.lcoe
    details_slice[1] = solution.penalties

    for n in range(n_nodes):
        details_slice[2] += E[n, 4]  # nuclear
        details_slice[3] += E[n, 5]  # nuclear_lte
        details_slice[4] += aaph_gen[n]  # aa_phes
        details_slice[5] += eph_gen[n]  # e_phes
        details_slice[6] += E[n, 6]  # biomass
        details_slice[7] += E[n, 7]  # biogas
        details_slice[8] += E[n, 8]  # ocgt (gas)

    if details_slice.shape[0] > 9:
        details_slice[9] = solution.net_soc_delta_gwh


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def ExtractEnergySpaceTensor(
    solution: SolutionTensorType,
    nodal_demand_totals: nbfloat[:],
    norm_mode: nbintp,
    agg_mode: nbintp,
    scaled_slice: nbfloat[:],
) -> None:
    """
    O(N_nodes) projection of `solution.nodal_energy` (gross generation + storage discharge
    + curtailment + transmission) into the MGA fitness space (`scaled_slice`):
      - AGG_TECH_GROUP (10 components):
          0: pv (pfix + psat), 1: offw, 2: onsw, 3: nuke (nuke + nlte), 4: bioe (biom + biog),
          5: ocgt, 6: phes_dis, 7: bess_dis (b4_dis + b2_dis), 8: curtail, 9: transmission.
      - AGG_UNIT_TYPE (14 components):
          0: pfix, 1: psat, 2: offw, 3: onsw, 4: nuke, 5: nlte, 6: biom, 7: biog,
          8: ocgt, 9: phes_dis, 10: b4_dis, 11: b2_dis, 12: curtail, 13: transmission.
      - AGG_NODE (N_nodes components): nodal total across all 14 components.
      - AGG_NONE (N_nodes * 14 components): unaggregated per-node, per-unit-type components.
    """
    E = solution.nodal_energy
    n_nodes = solution.static.N_nodes
    scaled_slice[:] = npfloat(0.0)

    sys_demand_total = npfloat(0.0)
    for n in range(n_nodes):
        sys_demand_total += nodal_demand_totals[n]

    inv_sys_demand = npfloat(1.0) / sys_demand_total if sys_demand_total > 0.0 else npfloat(1.0)

    if agg_mode == AGG_TECH_GROUP:
        inv_nodes = npfloat(1.0) / npfloat(n_nodes)
        for n in range(n_nodes):
            weight = (inv_nodes / nodal_demand_totals[n]) if norm_mode == NORM_RELATIVE else inv_sys_demand
            scaled_slice[0] += (E[n, 0] + E[n, 1]) * weight      # pv (pfix + psat)
            scaled_slice[1] += E[n, 2] * weight                  # offw
            scaled_slice[2] += E[n, 3] * weight                  # onsw
            scaled_slice[3] += (E[n, 4] + E[n, 5]) * weight      # nuke (nuke + nlte)
            scaled_slice[4] += (E[n, 6] + E[n, 7]) * weight      # bioe (biom + biog)
            scaled_slice[5] += E[n, 8] * weight                  # ocgt
            scaled_slice[6] += E[n, 9] * weight                  # phes_dis
            scaled_slice[7] += (E[n, 10] + E[n, 11]) * weight    # bess_dis (b4_dis + b2_dis)
            scaled_slice[8] += E[n, 12] * weight                 # curtail
            scaled_slice[9] += E[n, 13] * weight                 # transmission

    elif agg_mode == AGG_UNIT_TYPE:
        inv_nodes = npfloat(1.0) / npfloat(n_nodes)
        for n in range(n_nodes):
            weight = (inv_nodes / nodal_demand_totals[n]) if norm_mode == NORM_RELATIVE else inv_sys_demand
            for k in range(N_ENERGY_COMPONENTS):
                scaled_slice[k] += E[n, k] * weight

    elif agg_mode == AGG_NODE:
        for n in range(n_nodes):
            weight = (npfloat(1.0) / nodal_demand_totals[n]) if norm_mode == NORM_RELATIVE else inv_sys_demand
            node_sum = npfloat(0.0)
            for k in range(N_ENERGY_COMPONENTS):
                node_sum += E[n, k]
            scaled_slice[n] = node_sum * weight

    else:  # AGG_NONE
        idx = 0
        for n in range(n_nodes):
            weight = (npfloat(1.0) / nodal_demand_totals[n]) if norm_mode == NORM_RELATIVE else inv_sys_demand
            for k in range(N_ENERGY_COMPONENTS):
                scaled_slice[idx + k] = E[n, k] * weight
            idx += N_ENERGY_COMPONENTS


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def EvaluateTensorFromDetails(
    x: nbfloat[:],
    static: StaticTensorType,
    details_slice: nbfloat[:],
) -> tuple[nbfloat, nbfloat]:
    """
    Reconstructs total annual cost and LCOE from decision vector `x`, `static`, and
    `details_slice` WITHOUT allocating SolutionTensor or OperationTensor.
    """
    a = AssetTensor(x, static)
    c = static.costs
    cost = static.legacy_costs

    for n in range(static.N_nodes):
        p_aa, e_aa, p_e, e_e = apportion_new_phes(
            a.Cnew_phes_P[n], a.Cnew_phes_E[n], c.E_aa_max[n]
        )

        cost += a.C_pfix[n] * c.F_pfix[n]
        cost += a.C_psat[n] * c.F_psat[n]
        cost += a.C_offw[n] * c.F_offw[n]
        cost += a.C_onsw[n] * c.F_onsw[n]
        cost += a.C_peak[n, 1] * c.F_biog[n]
        cost += a.C_peak[n, 0] * c.F_biom[n]
        cost += a.C_peak[n, 2] * c.F_ocgt[n]
        cost += (a.C_nuke[n] - a.C_nlte[n]) * c.F_nuke[n]
        cost += a.C_nlte[n] * c.F_nlte[n]
        cost += p_aa * c.F_aa_phes_P[n] + e_aa * c.F_aa_phes_E[n]
        cost += p_e * c.F_e_phes_P[n] + e_e * c.F_e_phes_E[n]
        cost += a.C_stor_P[n, 2] * c.F_b4_P[n]
        cost += a.C_stor_P[n, 3] * c.F_b2_P[n]

    for n in range(static.N_hvi):
        cost += a.C_lines[n] * c.F_lines[n]

    cost += details_slice[2] * c.V_nuke[0]
    cost += details_slice[3] * c.V_nlte[0]
    cost += (details_slice[4] + details_slice[5]) * c.V_phes[0]
    cost += details_slice[6] * c.V_biom[0]
    cost += details_slice[7] * c.V_biog[0]
    cost += details_slice[8] * c.V_ocgt[0]

    if details_slice.shape[0] > 9:
        soc_mult = compute_soc_cost_multiplier(details_slice[9], static.mean_annual_demand_mwh * static.years_float)
        cost *= soc_mult

    lcoe = cost / static.mean_annual_demand_mwh
    penalties = details_slice[1]
    return lcoe, penalties


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def EvaluateTensor(
    solution: SolutionTensorType,
):
    Simulate(solution)
    if solution.feasible:
        solution.penalties = 0.0
        solution.estimated_deficit = 0.0
    else:
        solution.penalties = solution.estimated_deficit
    CalculateCost(solution)
    solution.evaluated = True


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def prep_solution_for_postprocessing(
    solution: SolutionTensorType,
) -> None:
    if not solution.evaluated:
        raise Exception
    if solution.prepped_for_post:
        return

    o = solution.operations
    s = solution.static
    a = solution.assets

    o.P_pfix = s.Cf_pfix * a.C_pfix
    o.P_psat = s.Cf_psat * a.C_psat
    o.P_offw = s.Cf_offw * a.C_offw
    o.P_onsw = s.Cf_onsw * a.C_onsw
    o.P_nuke = np.empty((s.N_intervals, s.N_nodes), dtype=npfloat)
    for t in range(s.N_intervals):
        for n in range(s.N_nodes):
            o.P_nuke[t, n] = a.C_base_floor[n, 0] + o.P_base_flex[t, n, 0]

    solution.prepped_for_post = True

    return None


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, parallel=True)
def build_eval_and_return_solutions(
    xs: nbfloat[:, :],
    static: StaticTensorType,
) -> TypedDict[nbintp, SolutionTensorType]:
    xs = xs.astype(nbfloat)
    n_points = xs.shape[0]
    solutions = TypedDict()

    for j in range(n_points):
        j_ = npintp(j)
        solutions[j_] = SolutionTensor(xs[j_], static)

    for j in prange(n_points):
        EvaluateTensor(solutions[npintp(j)])

    return solutions
