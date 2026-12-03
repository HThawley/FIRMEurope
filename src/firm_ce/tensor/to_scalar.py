# type: ignore
import numpy as np

from firm_ce.common.constants import TOLERANCE
from firm_ce.common.typing import npfloat
from firm_ce.scalar.methods import fuel_m, generator_m, storage_m
from firm_ce.scalar.solution import Solution, Solution_InstanceType
from firm_ce.system.costs_common import (
    apportion_new_phes,
    get_generator_costs,
    get_line_costs,
    get_storage_costs,
)
from firm_ce.tensor.solution import SolutionTensorType, prep_solution_for_postprocessing


def map_tensor_to_scalar(
    scenario,
    solutionTensor: SolutionTensorType,
) -> Solution_InstanceType:
    if not np.any(solutionTensor.operations.P_pfix) and not np.any(solutionTensor.operations.P_nuke):
        if solutionTensor.evaluated:
            prep_solution_for_postprocessing(solutionTensor)

    assets = solutionTensor.assets
    ops = solutionTensor.operations
    res = solutionTensor.static.resolution
    years_float = solutionTensor.static.years_float

    if scenario.config.parameterisation == "relative":
        x_abs = scenario.convert_x_to_abs(solutionTensor.x)
    else:
        x_abs = solutionTensor.x.copy()

    solution = Solution(
        solutionTensor.x.copy(),
        scenario.static,
        scenario.fleet,
        scenario.network,
        scenario.config.balancing_type,
        scenario.config.fixed_costs_threshold,
    )

    for gen in solution.fleet.generators.values():
        n = gen.node.order
        x_idx = gen.candidate_x_idx

        gen.new_build = x_abs[x_idx] if x_idx != -1 else 0.0
        gen.capacity = npfloat(gen.initial_capacity) + npfloat(gen.new_build)

        if gen.unit_type == "pv_fixed":
            agg_cap, agg_dispatch = assets.C_pfix[n], ops.P_pfix[:, n]
        elif gen.unit_type == "pv_track":
            agg_cap, agg_dispatch = assets.C_psat[n], ops.P_psat[:, n]
        elif gen.unit_type == "offw":
            agg_cap, agg_dispatch = assets.C_offw[n], ops.P_offw[:, n]
        elif gen.unit_type == "onsw":
            agg_cap, agg_dispatch = assets.C_onsw[n], ops.P_onsw[:, n]
        elif gen.unit_type == "biomass":
            agg_cap, agg_dispatch = assets.C_peak[n, 1], ops.P_peak[:, n, 1]
        elif gen.unit_type == "biogas":
            agg_cap, agg_dispatch = assets.C_peak[n, 2], ops.P_peak[:, n, 2]
        elif gen.unit_type == "ocgt":
            agg_cap, agg_dispatch = assets.C_peak[n, 3], ops.P_peak[:, n, 3]
        elif gen.unit_type in ("nuclear", "nuclear_lte", "nuclear_LTE"):
            agg_cap, agg_dispatch = assets.C_nuke[n], ops.P_nuke[:, n]
        elif gen.unit_type == "ror":
            agg_cap, agg_dispatch = solutionTensor.static.Ex_ror[n], solutionTensor.static.P_ror[:, n]
        else:
            continue

        ratio = npfloat(gen.capacity) / agg_cap if agg_cap > TOLERANCE else 0.0

        if gen.is_flexible:
            generator_m.allocate_memory(gen, solution.static.intervals_count)

        gen.dispatch_power = agg_dispatch * ratio

        if gen.is_flexible:
            generator_m.calculate_lt_generation(gen, res)
            power_trace = gen.dispatch_power
        else:
            generator_m.update_lt_generation(gen, gen.dispatch_power, res)
            power_trace = (
                gen.dispatch_power
                if gen.is_baseload or gen.unit_type in ("nuclear", "nuclear_lte", "nuclear_LTE")
                else gen.data * gen.capacity
            )

        ann_build, fom, vom, fuel = get_generator_costs(gen, res, years_float)
        gen.lt_costs.annualised_build_p = ann_build * gen.capacity
        gen.lt_costs.fom = fom * gen.capacity
        gen.lt_costs.vom = vom * power_trace.sum()
        gen.lt_costs.fuel = fuel * power_trace.sum()

    # Update Storages
    c = solutionTensor.static.costs
    for sto in solution.fleet.storages.values():
        n = sto.node.order

        if sto.unit_type in ("aa_phes", "e_phes"):
            p_aa, e_aa, p_e, e_e = apportion_new_phes(assets.Cnew_phes_P[n], assets.Cnew_phes_E[n], c.E_aa_max[n])
            if sto.unit_type == "aa_phes":
                sto.new_build_p = p_aa
                sto.new_build_e = e_aa
            else:
                sto.new_build_p = p_e
                sto.new_build_e = e_e
        else:
            p_idx = sto.candidate_p_x_idx
            e_idx = sto.candidate_e_x_idx
            sto.new_build_p = npfloat(x_abs[p_idx]) if p_idx != -1 else npfloat(0.0)
            if sto.duration > 0:
                sto.new_build_e = sto.new_build_p * npfloat(sto.duration)
                sto.min_build_e = sto.min_build_p * npfloat(sto.duration)
                sto.max_build_e = sto.max_build_p * npfloat(sto.duration)
            else:
                sto.new_build_e = npfloat(x_abs[e_idx]) if e_idx != -1 else npfloat(0.0)

        sto.power_capacity = sto.initial_power_capacity + sto.new_build_p
        sto.energy_capacity = sto.initial_energy_capacity + sto.new_build_e

        if sto.unit_type == "olphes":
            agg_cap_p, agg_cap_e = assets.C_stor_P[n, 0], assets.C_stor_E[n, 0]
            agg_dispatch = ops.P_discharge[:, n, 0] - ops.P_charge[:, n, 0]
            agg_soc = ops.Soc_stor[:, n, 0]
        elif sto.unit_type in ("clphes", "aa_phes", "e_phes"):
            agg_cap_p, agg_cap_e = assets.C_stor_P[n, 1], assets.C_stor_E[n, 1]
            agg_dispatch = ops.P_discharge[:, n, 1] - ops.P_charge[:, n, 1]
            agg_soc = ops.Soc_stor[:, n, 1]
        elif sto.unit_type == "bess4h":
            agg_cap_p, agg_cap_e = assets.C_stor_P[n, 2], assets.C_stor_E[n, 2]
            agg_dispatch = ops.P_discharge[:, n, 2] - ops.P_charge[:, n, 2]
            agg_soc = ops.Soc_stor[:, n, 2]
        elif sto.unit_type == "bess2h":
            agg_cap_p, agg_cap_e = assets.C_stor_P[n, 3], assets.C_stor_E[n, 3]
            agg_dispatch = ops.P_discharge[:, n, 3] - ops.P_charge[:, n, 3]
            agg_soc = ops.Soc_stor[:, n, 3]
        elif sto.unit_type == "pond":
            agg_cap_p, agg_cap_e = assets.C_hyd_P[n, 0], assets.C_hyd_E[n, 0]
            agg_dispatch = ops.P_hyd[:, n, 0]
            agg_soc = ops.Soc_hyd[:, n, 0]
        elif sto.unit_type == "hydro":
            agg_cap_p, agg_cap_e = assets.C_hyd_P[n, 1], assets.C_hyd_E[n, 1]
            agg_dispatch = ops.P_hyd[:, n, 1]
            agg_soc = ops.Soc_hyd[:, n, 1]
        else:
            continue

        ratio_p = sto.power_capacity / agg_cap_p if agg_cap_p > 1e-9 else 0.0
        ratio_e = sto.energy_capacity / agg_cap_e if agg_cap_e > 1e-9 else 0.0

        storage_m.allocate_memory(sto, solution.static.intervals_count)

        sto.dispatch_power = agg_dispatch * ratio_p
        sto.stored_energy = agg_soc * ratio_e

        storage_m.calculate_lt_generation(sto, res)

        ann_build_p, ann_build_e, fom, vom = get_storage_costs(sto, res, years_float)
        sto.lt_costs.annualised_build_p = ann_build_p * sto.power_capacity
        sto.lt_costs.annualised_build_e = ann_build_e * sto.energy_capacity
        sto.lt_costs.fom = fom * sto.power_capacity
        sto.lt_costs.vom = vom * np.maximum(0, sto.dispatch_power).sum()

    # Update Major Lines
    for line in solution.network.major_lines.values():
        idx = line.order
        x_idx = line.candidate_x_idx

        line.new_build = x_abs[x_idx] if x_idx != -1 else 0.0
        line.capacity = line.initial_capacity + line.new_build
        line.flows = ops.P_netflow[:, idx].copy()
        line.lt_flows = np.sum(np.abs(line.flows)) * res

        ann_build, fom, vom = get_line_costs(line, res, years_float)
        line.lt_costs.annualised_build_p = ann_build * line.capacity
        line.lt_costs.fom = fom * line.capacity
        line.lt_costs.vom = vom * np.abs(line.flows).sum()

    # Update Nodes
    for node in solution.network.nodes.values():
        n = node.order
        node.deficits = ops.P_deficit[:, n].copy()
        node.curtail = -ops.P_curtail[:, n].copy()
        node.imports_exports = ops.P_import[:, n]

    # Update Fuels (remaining_energy trajectory per year)
    s = solutionTensor.static
    year_first_t = np.asarray(solution.static.year_first_t, dtype=int)
    n_intervals = int(solution.static.intervals_count)
    for fuel in solution.fleet.fuels.values():
        if len(fuel.annual_limit) == 0:
            continue
        fuel_m.allocate_memory(fuel, n_intervals)
        fname = fuel.name.lower()
        if fname == "biomass":
            peak_trace = ops.P_peak[:, :, 1].sum(axis=1)
        elif fname == "biogas":
            peak_trace = ops.P_peak[:, :, 2].sum(axis=1)
        else:
            peak_trace = None

        for y_idx, start_t in enumerate(year_first_t):
            end_t = int(year_first_t[y_idx + 1]) if (y_idx + 1 < len(year_first_t)) else n_intervals
            start_t, end_t = int(start_t), min(end_t, n_intervals)
            if start_t >= end_t:
                continue
            budget_y = float(fuel.annual_limit[y_idx])
            if peak_trace is not None and not np.isinf(budget_y):
                cum_used = np.cumsum(peak_trace[start_t:end_t]) * res
                fuel.remaining_energy[start_t:end_t] = budget_y - cum_used
            else:
                fuel.remaining_energy[start_t:end_t] = budget_y

    solution.evaluated = solutionTensor.evaluated
    solution.penalties = solutionTensor.penalties
    return solution
