# type: ignore
from typing import Any

import numpy as np
from numpy.typing import NDArray

from firm_ce.common.constants import TOLERANCE
from firm_ce.common.helpers import safe_divide_array
from firm_ce.common.typing import npfloat
from firm_ce.system.costs_common import (
    apportion_new_phes,
    get_generator_costs,
    get_line_costs,
    get_storage_costs,
)

_DYNAMIC_TRACE_ATTRS = frozenset(
    {
        "dispatch_power",
        "stored_energy",
        "flows",
        "deficits",
        "curtail",
        "imports_exports",
        "remaining_energy",
    }
)


class LTCostsSummary:
    __slots__ = ("annualised_build_p", "annualised_build_e", "fom", "vom", "fuel")

    def __init__(
        self,
        annualised_build_p: float = 0.0,
        annualised_build_e: float = 0.0,
        fom: float = 0.0,
        vom: float = 0.0,
        fuel: float = 0.0,
    ) -> None:
        self.annualised_build_p = float(annualised_build_p)
        self.annualised_build_e = float(annualised_build_e)
        self.fom = float(fom)
        self.vom = float(vom)
        self.fuel = float(fuel)


class AssetSummary:
    """
    Lightweight read-only proxy over a static Scenario entity (`Generator`, `Storage`,
    `Line`, `Node`, or `Fuel`) that overrides only solution-specific scalar capacities,
    costs, and topology links without duplicating length-T time-series buffers.
    """

    __slots__ = ("_static", "_overrides")

    def __init__(self, static_asset: Any, **overrides: Any) -> None:
        object.__setattr__(self, "_static", static_asset)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str) -> Any:
        overrides = object.__getattribute__(self, "_overrides")
        if name in overrides:
            return overrides[name]
        if name in _DYNAMIC_TRACE_ATTRS:
            raise AttributeError(
                f"AssetSummary '{getattr(self, 'name', '?')}' does not retain raw '{name}' time-series arrays. "
                "Use `Accessor(solution).get_trace(...)` or `solution.to_scalar()` to materialize traces on demand."
            )
        return getattr(object.__getattribute__(self, "_static"), name)

    def __repr__(self) -> str:
        cls = getattr(self, "object_class", "asset")
        name = getattr(self, "name", "?")
        return f"AssetSummary({cls}:{name})"


class FleetSummary:
    __slots__ = ("static_instance", "generators", "storages", "fuels")

    def __init__(
        self,
        generators: dict[int, AssetSummary],
        storages: dict[int, AssetSummary],
        fuels: dict[int, AssetSummary],
    ) -> None:
        self.static_instance = False
        self.generators = generators
        self.storages = storages
        self.fuels = fuels


class NetworkSummary:
    __slots__ = ("static_instance", "nodes", "major_lines", "minor_lines")

    def __init__(
        self,
        nodes: dict[int, AssetSummary],
        major_lines: dict[int, AssetSummary],
        minor_lines: dict[int, AssetSummary],
    ) -> None:
        self.static_instance = False
        self.nodes = nodes
        self.major_lines = major_lines
        self.minor_lines = minor_lines


class SolutionSummary:
    """
    Low-memory (~30 KB) evaluated solution representation for visualization and ensemble
    post-processing.

    Retains decision vector `x`, scalar objective/cost statistics, per-asset capacities
    and `lt_costs`, pre-integrated horizon gross totals for all `Accessor` metrics, and
    (on the tensor backend) the `cost_uncertainty` summary dictionary. If a consumer asks
    for interval-level time-series traces (e.g. `Behaviour`, `Statistics`, `Validation`,
    `MGA4AllExporter`, or `Accessor.get_trace`), `to_scalar()` transparently materializes
    a full `Solution` from `x` on demand.
    """

    is_summary: bool = True

    def __init__(
        self,
        *,
        scenario: Any,
        x: NDArray[npfloat],
        static: Any,
        fleet: FleetSummary,
        network: NetworkSummary,
        gross_by_asset: dict[tuple[str, int], dict[str, float]],
        lcoe: float,
        penalties: float,
        annual_cost: float,
        feasible: bool = True,
        net_soc_delta_gwh: float = 0.0,
        soc_cost_multiplier: float = 1.0,
        mc_summary: dict | None = None,
    ) -> None:
        self._scenario = scenario
        self.x = np.asarray(x, dtype=npfloat).reshape(-1).copy()
        self.evaluated = True
        self.feasible = bool(feasible)
        self.lcoe = float(lcoe)
        self.penalties = float(penalties)
        self.annual_cost = float(annual_cost)
        self.total_annual_cost = float(annual_cost)
        self.net_soc_delta_gwh = float(net_soc_delta_gwh)
        self.soc_cost_multiplier = float(soc_cost_multiplier)
        self.static = static
        self.fleet = fleet
        self.network = network
        self._gross_by_asset = gross_by_asset
        self.mc_summary = mc_summary

    def get_entity_gross(self, metric: str, asset: Any) -> float:
        """
        Returns the pre-integrated horizon gross energy (in base model units, i.e. GWh
        when `units=1.0`) for a single entity (`generator`, `storage`, `line`, or `node`).
        """
        obj_cls = getattr(asset, "object_class", None)
        key = (obj_cls, int(asset.id))
        rec = self._gross_by_asset.get(key)
        if rec is None:
            raise ValueError(f"Asset '{getattr(asset, 'name', asset)}' ({obj_cls}) not found in SolutionSummary.")

        if obj_cls == "generator":
            if metric in ("power", "dispatch", "generation"):
                return rec["dispatch"]
            if metric in (
                "nominal_curtailment",
                "expected_curtailment",
                "post_curtailment_power",
                "local_consumption",
            ):
                return rec[metric]
            raise ValueError(f"Asset {asset.name} ({obj_cls}) does not support '{metric}' gross metric.")

        if obj_cls == "storage":
            if metric == "power":
                return rec["discharge"] + rec["charge"]
            if metric in ("dispatch", "discharge"):
                return rec["discharge"]
            if metric == "charge":
                return rec["charge"]
            if metric == "charge_loss":
                return (1.0 - float(asset.charge_efficiency)) * abs(rec["charge"])
            if metric == "discharge_loss":
                return (1.0 / float(asset.discharge_efficiency) - 1.0) * rec["discharge"]
            if metric == "storage_loss":
                eff_c = float(asset.charge_efficiency)
                eff_d = float(asset.discharge_efficiency)
                return (1.0 - eff_c) * abs(rec["charge"]) + (1.0 / eff_d - 1.0) * rec["discharge"]
            if metric in (
                "inflow",
                "spillage",
                "nominal_curtailment",
                "expected_curtailment",
                "post_curtailment_power",
                "local_consumption",
            ):
                return rec[metric]
            raise ValueError(f"Asset {asset.name} ({obj_cls}) does not support '{metric}' gross metric.")

        if obj_cls == "line":
            if metric in ("power", "transmission"):
                return rec["transmission"]
            if metric == "line_use":
                return rec["line_use"]
            if metric == "line_loss":
                return rec["line_use"] * (1.0 - float(asset.efficiency))
            raise ValueError(f"Asset {asset.name} ({obj_cls}) does not support '{metric}' gross metric.")

        if obj_cls == "node":
            if metric in ("demand", "deficit", "curtail", "net_flow", "import", "export"):
                return rec[metric]
            raise ValueError(f"Asset {asset.name} ({obj_cls}) does not support '{metric}' gross metric.")

        raise ValueError(f"Asset {getattr(asset, 'name', asset)} ({obj_cls}) does not support '{metric}'.")

    def to_scalar(self, scenario: Any = None):
        """
        Materializes a full scalar `Solution` with interval-level traces on demand.
        Reuses `scenario.solution` or `scenario.solutionTensor` without re-simulating
        whenever `self.x` matches an already-retained full solution on the scenario.
        """
        scen = scenario if scenario is not None else self._scenario
        if scen is None:
            raise RuntimeError(
                "Cannot materialize full traces from SolutionSummary because no Scenario reference is attached."
            )

        scen_sol = getattr(scen, "solution", None)
        if (
            scen_sol is not None
            and not isinstance(scen_sol, SolutionSummary)
            and getattr(scen_sol, "evaluated", False)
            and hasattr(scen_sol, "x")
            and np.array_equal(scen_sol.x, self.x)
        ):
            return scen_sol

        scen_tensor = getattr(scen, "solutionTensor", None)
        if (
            scen_tensor is not None
            and getattr(scen_tensor, "evaluated", False)
            and hasattr(scen_tensor, "x")
            and np.array_equal(scen_tensor.x, self.x)
        ):
            from firm_ce.tensor.to_scalar import map_tensor_to_scalar

            return map_tensor_to_scalar(scen, scen_tensor)

        nopt_tensors = getattr(scen, "noptimaTensors", None)
        if nopt_tensors:
            for sol_t in nopt_tensors:
                if (
                    sol_t is not None
                    and getattr(sol_t, "evaluated", False)
                    and hasattr(sol_t, "x")
                    and np.array_equal(sol_t.x, self.x)
                ):
                    from firm_ce.tensor.to_scalar import map_tensor_to_scalar

                    return map_tensor_to_scalar(scen, sol_t)

        sol, _ = scen.build_and_evaluate_solution(self.x, retain=False, output="scalar")
        return sol


def _is_baseload_gen(gen: Any) -> bool:
    return bool(getattr(gen, "is_baseload", False)) or getattr(gen, "unit_type", None) in (
        "baseload",
        "nuclear",
        "nuclear_lte",
        "nuclear_LTE",
    )


def _asset_curtailment_tier(asset: Any) -> int:
    obj_cls = getattr(asset, "object_class", None)
    if obj_cls == "storage" or getattr(asset, "is_flexible", False):
        return 1
    ut = getattr(asset, "unit_type", None)
    if ut in ("pv_track", "pv_fixed", "onsw", "offw", "ror"):
        return 2
    return 4


def _copy_lt_costs(asset: Any) -> LTCostsSummary:
    lt = getattr(asset, "lt_costs", None)
    if lt is None:
        return LTCostsSummary()
    return LTCostsSummary(
        annualised_build_p=getattr(lt, "annualised_build_p", 0.0),
        annualised_build_e=getattr(lt, "annualised_build_e", 0.0),
        fom=getattr(lt, "fom", 0.0),
        vom=getattr(lt, "vom", 0.0),
        fuel=getattr(lt, "fuel", 0.0),
    )


def summarize_scalar_solution(
    scenario: Any,
    solution: Any,
    *,
    mc_summary: dict | None = None,
) -> SolutionSummary:
    """
    Extracts a ~30 KB `SolutionSummary` from an evaluated scalar `Solution`,
    releasing all references to dynamic length-T trace buffers.
    """
    from firm_ce.analysis.accessor import Accessor
    from firm_ce.scalar.solution import evaluate

    if not getattr(solution, "evaluated", False):
        evaluate(solution)

    acc = Accessor(solution, units=1.0)
    static_net = scenario.network if scenario is not None and hasattr(scenario, "network") else solution.network
    static_fleet = scenario.fleet if scenario is not None and hasattr(scenario, "fleet") else solution.fleet

    nodes_map: dict[int, AssetSummary] = {}
    minor_lines_map: dict[int, AssetSummary] = {}
    major_lines_map: dict[int, AssetSummary] = {}
    fuels_map: dict[int, AssetSummary] = {}
    gens_map: dict[int, AssetSummary] = {}
    stos_map: dict[int, AssetSummary] = {}
    gross_by_asset: dict[tuple[str, int], dict[str, float]] = {}

    for order, dyn_node in solution.network.nodes.items():
        st_node = static_net.nodes[order]
        nodes_map[order] = AssetSummary(st_node)
        gross_by_asset[("node", int(dyn_node.id))] = {
            "demand": float(acc.get_demand_gross(dyn_node)),
            "deficit": float(acc.get_deficit_gross(dyn_node)),
            "curtail": float(acc.get_curtail_gross(dyn_node)),
            "net_flow": float(acc.get_net_flow_gross(dyn_node)),
            "import": float(acc.get_import_gross(dyn_node)),
            "export": float(acc.get_export_gross(dyn_node)),
        }

    for order, dyn_line in solution.network.minor_lines.items():
        st_line = static_net.minor_lines[order]
        minor_lines_map[order] = AssetSummary(
            st_line,
            capacity=float(dyn_line.capacity),
            new_build=float(dyn_line.new_build),
            lt_costs=_copy_lt_costs(dyn_line),
            node_start=nodes_map.get(dyn_line.node_start.order, dyn_line.node_start),
            node_end=nodes_map.get(dyn_line.node_end.order, dyn_line.node_end),
        )
        flows_len = len(dyn_line.flows) if hasattr(dyn_line, "flows") else 0
        gross_by_asset[("line", int(dyn_line.id))] = {
            "transmission": float(acc.get_transmission_gross(dyn_line)) if flows_len > 0 else 0.0,
            "line_use": float(acc.get_line_use_gross(dyn_line)) if flows_len > 0 else 0.0,
        }

    for order, dyn_line in solution.network.major_lines.items():
        st_line = static_net.major_lines[order]
        major_lines_map[order] = AssetSummary(
            st_line,
            capacity=float(dyn_line.capacity),
            new_build=float(dyn_line.new_build),
            lt_costs=_copy_lt_costs(dyn_line),
            node_start=nodes_map[dyn_line.node_start.order],
            node_end=nodes_map[dyn_line.node_end.order],
        )
        gross_by_asset[("line", int(dyn_line.id))] = {
            "transmission": float(acc.get_transmission_gross(dyn_line)),
            "line_use": float(acc.get_line_use_gross(dyn_line)),
        }

    for order, dyn_fuel in solution.fleet.fuels.items():
        st_fuel = static_fleet.fuels[order]
        fuels_map[order] = AssetSummary(st_fuel)

    for order, dyn_gen in solution.fleet.generators.items():
        st_gen = static_fleet.generators[order]
        gens_map[order] = AssetSummary(
            st_gen,
            capacity=float(dyn_gen.capacity),
            new_build=float(dyn_gen.new_build),
            lt_costs=_copy_lt_costs(dyn_gen),
            node=nodes_map[dyn_gen.node.order],
            line=minor_lines_map[dyn_gen.line.order],
            fuel=fuels_map[dyn_gen.fuel.id] if dyn_gen.fuel.id in fuels_map else dyn_gen.fuel,
        )
        gross_by_asset[("generator", int(dyn_gen.id))] = {
            "dispatch": float(acc.get_dispatch_gross(dyn_gen)),
            "nominal_curtailment": float(acc.get_nominal_curtailment_gross(dyn_gen)),
            "expected_curtailment": float(acc.get_expected_curtailment_gross(dyn_gen)),
            "post_curtailment_power": float(acc.get_post_curtailment_power_gross(dyn_gen)),
            "local_consumption": float(acc.get_local_consumption_gross(dyn_gen)),
        }

    for order, dyn_sto in solution.fleet.storages.items():
        st_sto = static_fleet.storages[order]
        stos_map[order] = AssetSummary(
            st_sto,
            power_capacity=float(dyn_sto.power_capacity),
            energy_capacity=float(dyn_sto.energy_capacity),
            new_build_p=float(dyn_sto.new_build_p),
            new_build_e=float(dyn_sto.new_build_e),
            min_build_e=float(dyn_sto.min_build_e),
            max_build_e=float(dyn_sto.max_build_e),
            duration=float(dyn_sto.duration),
            lt_costs=_copy_lt_costs(dyn_sto),
            node=nodes_map[dyn_sto.node.order],
            line=minor_lines_map[dyn_sto.line.order],
        )
        gross_by_asset[("storage", int(dyn_sto.id))] = {
            "discharge": float(acc.get_discharge_gross(dyn_sto)),
            "charge": float(acc.get_charge_gross(dyn_sto)),
            "inflow": float(acc.get_inflow_gross(dyn_sto)),
            "spillage": float(acc.get_spillage_gross(dyn_sto)),
            "nominal_curtailment": float(acc.get_nominal_curtailment_gross(dyn_sto)),
            "expected_curtailment": float(acc.get_expected_curtailment_gross(dyn_sto)),
            "post_curtailment_power": float(acc.get_post_curtailment_power_gross(dyn_sto)),
            "local_consumption": float(acc.get_local_consumption_gross(dyn_sto)),
        }

    return SolutionSummary(
        scenario=scenario,
        x=solution.x,
        static=scenario.static if scenario is not None and hasattr(scenario, "static") else solution.static,
        fleet=FleetSummary(gens_map, stos_map, fuels_map),
        network=NetworkSummary(nodes_map, major_lines_map, minor_lines_map),
        gross_by_asset=gross_by_asset,
        lcoe=float(solution.lcoe),
        penalties=float(solution.penalties),
        annual_cost=float(solution.annual_cost),
        feasible=bool(float(solution.penalties) <= float(TOLERANCE)),
        net_soc_delta_gwh=float(getattr(solution, "net_soc_delta_gwh", 0.0)),
        soc_cost_multiplier=float(getattr(solution, "soc_cost_multiplier", 1.0)),
        mc_summary=mc_summary,
    )


def summarize_tensor_solution(
    scenario: Any,
    solutionTensor: Any,
) -> SolutionSummary:
    """
    Directly extracts a ~30 KB `SolutionSummary` from an evaluated `SolutionTensor`
    node-by-node, without allocating a ~1.5 GB scalar `Solution` via `map_tensor_to_scalar`.
    """
    from firm_ce.analysis.cost_uncertainty import _summarise as _summarise_mc
    from firm_ce.tensor.solution import EvaluateTensor

    if not getattr(solutionTensor, "evaluated", False):
        EvaluateTensor(solutionTensor)

    mc_summary = _summarise_mc(solutionTensor)

    static_t = solutionTensor.static
    assets_t = solutionTensor.assets
    ops = solutionTensor.operations
    c = static_t.costs
    res = float(static_t.resolution)
    years_float = float(static_t.years_float)
    n_intervals = int(static_t.N_intervals)

    if scenario.config.parameterisation == "relative":
        x_abs = scenario.convert_x_to_abs(solutionTensor.x)
    else:
        x_abs = np.asarray(solutionTensor.x, dtype=npfloat).copy()

    nodes_map: dict[int, AssetSummary] = {}
    minor_lines_map: dict[int, AssetSummary] = {}
    major_lines_map: dict[int, AssetSummary] = {}
    fuels_map: dict[int, AssetSummary] = {}
    gens_map: dict[int, AssetSummary] = {}
    stos_map: dict[int, AssetSummary] = {}
    gross_by_asset: dict[tuple[str, int], dict[str, float]] = {}

    # 1. Nodes
    for order, st_node in scenario.network.nodes.items():
        nodes_map[order] = AssetSummary(st_node)

    # 2. Minor Lines (accumulate new_build from attached generators & storages below)
    minor_new_build: dict[int, float] = {order: 0.0 for order in scenario.network.minor_lines}

    # 3. Major Lines
    for order, st_line in scenario.network.major_lines.items():
        idx = st_line.order
        x_idx = st_line.candidate_x_idx
        new_b = float(x_abs[x_idx]) if x_idx != -1 else 0.0
        cap = float(st_line.initial_capacity) + new_b
        flows = ops.P_netflow[:, idx]
        abs_flows_sum = float(np.sum(np.abs(flows)))
        flows_sum = float(np.sum(flows))

        if float(st_line.cost.annuity_factor) > 0.0:
            ann_build, fom, vom = get_line_costs(st_line, res, years_float)
            lt = LTCostsSummary(
                annualised_build_p=ann_build * cap,
                annualised_build_e=0.0,
                fom=fom * cap,
                vom=vom * abs_flows_sum,
                fuel=0.0,
            )
        else:
            lt = _copy_lt_costs(st_line)
        major_lines_map[order] = AssetSummary(
            st_line,
            capacity=cap,
            new_build=new_b,
            lt_costs=lt,
            node_start=nodes_map[st_line.node_start.order],
            node_end=nodes_map[st_line.node_end.order],
        )
        gross_by_asset[("line", int(st_line.id))] = {
            "transmission": flows_sum * res,
            "line_use": abs_flows_sum * res,
        }

    # 4. Fuels
    for order, st_fuel in scenario.fleet.fuels.items():
        fuels_map[order] = AssetSummary(st_fuel)

    # Group generators and storages by node order for single-node cache-local trace integration
    gens_by_node: dict[int, list[tuple[int, Any]]] = {}
    for order, st_gen in scenario.fleet.generators.items():
        gens_by_node.setdefault(st_gen.node.order, []).append((order, st_gen))

    stos_by_node: dict[int, list[tuple[int, Any]]] = {}
    for order, st_sto in scenario.fleet.storages.items():
        stos_by_node.setdefault(st_sto.node.order, []).append((order, st_sto))

    gen_specs_all: dict[int, tuple[Any, float, float, LTCostsSummary]] = {}
    sto_specs_all: dict[int, tuple[Any, float, float, float, float, float, float, float, LTCostsSummary]] = {}

    zeros_1d = np.zeros(n_intervals, dtype=npfloat)

    # 5. Node-by-node operational integration (~15 MB transient scratch vs ~1.5 GB full scalar copy)
    for n_order, st_node in scenario.network.nodes.items():
        n = st_node.order
        dem_gross = (
            float(np.sum(st_node.data)) * res
            if (getattr(st_node, "data_status", False) and len(st_node.data) > 0)
            else 0.0
        )
        def_trace = ops.P_deficit[:, n]
        curt_trace = np.abs(ops.P_curtail[:, n])
        imp_exp = ops.P_import[:, n]
        imp_trace = np.maximum(npfloat(0.0), imp_exp)
        exp_trace = np.maximum(npfloat(0.0), -imp_exp)

        gross_by_asset[("node", int(st_node.id))] = {
            "demand": dem_gross,
            "deficit": float(np.sum(def_trace)) * res,
            "curtail": float(np.sum(curt_trace)) * res,
            "net_flow": float(np.sum(imp_exp)) * res,
            "import": float(np.sum(imp_trace)) * res,
            "export": float(np.sum(exp_trace)) * res,
        }

        tier_gen = {
            1: zeros_1d.copy(),
            2: zeros_1d.copy(),
            3: zeros_1d.copy(),
            4: zeros_1d.copy(),
        }
        nodal_dispatch = zeros_1d.copy()

        node_gen_traces: list[tuple[Any, NDArray[npfloat], int]] = []
        node_sto_traces: list[tuple[Any, NDArray[npfloat], float, float, float, int]] = []

        # 5a. Generators at node n
        for order, st_gen in gens_by_node.get(n_order, ()):
            x_idx = st_gen.candidate_x_idx
            new_b = float(x_abs[x_idx]) if x_idx != -1 else 0.0
            cap = float(st_gen.initial_capacity) + new_b
            minor_new_build[st_gen.line.order] = minor_new_build.get(st_gen.line.order, 0.0) + new_b

            ut = st_gen.unit_type
            agg_cap = 0.0
            agg_dispatch = None
            if ut == "pv_fixed":
                agg_cap = float(assets_t.C_pfix[n])
                agg_dispatch = static_t.Cf_pfix[:, n] * assets_t.C_pfix[n]
            elif ut == "pv_track":
                agg_cap = float(assets_t.C_psat[n])
                agg_dispatch = static_t.Cf_psat[:, n] * assets_t.C_psat[n]
            elif ut == "offw":
                agg_cap = float(assets_t.C_offw[n])
                agg_dispatch = static_t.Cf_offw[:, n] * assets_t.C_offw[n]
            elif ut == "onsw":
                agg_cap = float(assets_t.C_onsw[n])
                agg_dispatch = static_t.Cf_onsw[:, n] * assets_t.C_onsw[n]
            elif ut == "biomass":
                agg_cap = float(assets_t.C_peak[n, 0])
                agg_dispatch = ops.P_peak[:, n, 0]
            elif ut == "biogas":
                agg_cap = float(assets_t.C_peak[n, 1])
                agg_dispatch = ops.P_peak[:, n, 1]
            elif ut == "ocgt":
                agg_cap = float(assets_t.C_peak[n, 2])
                agg_dispatch = ops.P_peak[:, n, 2]
            elif ut in ("nuclear", "nuclear_lte", "nuclear_LTE"):
                agg_cap = float(assets_t.C_nuke[n])
                agg_dispatch = assets_t.C_base_floor[n, 0] + ops.P_base_flex[:, n, 0]
            elif ut == "ror":
                agg_cap = float(static_t.Ex_ror[n])
                agg_dispatch = static_t.P_ror[:, n]

            if agg_dispatch is not None:
                ratio = npfloat(cap) / npfloat(agg_cap) if agg_cap > TOLERANCE else npfloat(0.0)
                mapped_dispatch = agg_dispatch * ratio

                has_static_data = getattr(st_gen, "data_status", False) and len(st_gen.data) == n_intervals
                if st_gen.is_flexible or _is_baseload_gen(st_gen) or not has_static_data:
                    cost_trace = mapped_dispatch
                    acc_power_trace = mapped_dispatch
                else:
                    data_power = st_gen.data * npfloat(cap)
                    cost_trace = data_power
                    acc_power_trace = data_power

                power_sum = float(np.sum(cost_trace))
                if float(st_gen.cost.annuity_factor) > 0.0:
                    ann_build, fom, vom, fuel = get_generator_costs(st_gen, res, years_float)
                    lt = LTCostsSummary(
                        annualised_build_p=ann_build * cap,
                        annualised_build_e=0.0,
                        fom=fom * cap,
                        vom=vom * power_sum,
                        fuel=fuel * power_sum,
                    )
                else:
                    lt = _copy_lt_costs(st_gen)
                disp_trace = np.maximum(npfloat(0.0), acc_power_trace)
            else:
                lt = _copy_lt_costs(st_gen)
                has_static_data = getattr(st_gen, "data_status", False) and len(st_gen.data) == n_intervals
                disp_trace = (
                    np.maximum(npfloat(0.0), st_gen.data * npfloat(cap)) if has_static_data else zeros_1d
                )

            gen_specs_all[order] = (st_gen, cap, new_b, lt)
            tier = _asset_curtailment_tier(st_gen)
            tier_gen[tier] += disp_trace
            nodal_dispatch += disp_trace
            node_gen_traces.append((st_gen, disp_trace, tier))

        # 5b. Storages at node n
        for order, st_sto in stos_by_node.get(n_order, ()):
            ut = st_sto.unit_type
            min_b_e = float(st_sto.min_build_e)
            max_b_e = float(st_sto.max_build_e)
            dur = float(st_sto.duration)

            if ut in ("aa_phes", "e_phes"):
                p_aa, e_aa, p_e, e_e = apportion_new_phes(
                    assets_t.Cnew_phes_P[n], assets_t.Cnew_phes_E[n], c.E_aa_max[n]
                )
                if ut == "aa_phes":
                    new_p, new_e = float(p_aa), float(e_aa)
                else:
                    new_p, new_e = float(p_e), float(e_e)
            else:
                p_idx = st_sto.candidate_p_x_idx
                e_idx = st_sto.candidate_e_x_idx
                new_p = float(x_abs[p_idx]) if p_idx != -1 else 0.0
                if st_sto.duration > 0:
                    new_e = new_p * dur
                    min_b_e = float(st_sto.min_build_p) * dur
                    max_b_e = float(st_sto.max_build_p) * dur
                else:
                    new_e = float(x_abs[e_idx]) if e_idx != -1 else 0.0

            cap_p = float(st_sto.initial_power_capacity) + new_p
            cap_e = float(st_sto.initial_energy_capacity) + new_e
            minor_new_build[st_sto.line.order] = minor_new_build.get(st_sto.line.order, 0.0) + new_p

            agg_dispatch = None
            agg_soc = None
            agg_cap_p, agg_cap_e = 0.0, 0.0
            if ut == "olphes":
                agg_cap_p, agg_cap_e = float(assets_t.C_stor_P[n, 0]), float(assets_t.C_stor_E[n, 0])
                agg_dispatch = ops.P_discharge[:, n, 0] - ops.P_charge[:, n, 0]
                agg_soc = ops.Soc_stor[:, n, 0]
            elif ut in ("clphes", "aa_phes", "e_phes"):
                agg_cap_p, agg_cap_e = float(assets_t.C_stor_P[n, 1]), float(assets_t.C_stor_E[n, 1])
                agg_dispatch = ops.P_discharge[:, n, 1] - ops.P_charge[:, n, 1]
                agg_soc = ops.Soc_stor[:, n, 1]
            elif ut == "bess4h":
                agg_cap_p, agg_cap_e = float(assets_t.C_stor_P[n, 2]), float(assets_t.C_stor_E[n, 2])
                agg_dispatch = ops.P_discharge[:, n, 2] - ops.P_charge[:, n, 2]
                agg_soc = ops.Soc_stor[:, n, 2]
            elif ut == "bess2h":
                agg_cap_p, agg_cap_e = float(assets_t.C_stor_P[n, 3]), float(assets_t.C_stor_E[n, 3])
                agg_dispatch = ops.P_discharge[:, n, 3] - ops.P_charge[:, n, 3]
                agg_soc = ops.Soc_stor[:, n, 3]
            elif ut == "pond":
                agg_cap_p, agg_cap_e = float(assets_t.C_hyd_P[n, 0]), float(assets_t.C_hyd_E[n, 0])
                agg_dispatch = ops.P_hyd[:, n, 0]
                agg_soc = ops.Soc_hyd[:, n, 0]
            elif ut == "hydro":
                agg_cap_p, agg_cap_e = float(assets_t.C_hyd_P[n, 1]), float(assets_t.C_hyd_E[n, 1])
                agg_dispatch = ops.P_hyd[:, n, 1]
                agg_soc = ops.Soc_hyd[:, n, 1]

            if agg_dispatch is not None:
                ratio_p = npfloat(cap_p / agg_cap_p) if agg_cap_p > 1e-9 else npfloat(0.0)
                ratio_e = npfloat(cap_e / agg_cap_e) if agg_cap_e > 1e-9 else npfloat(0.0)
                p_trace = agg_dispatch * ratio_p
                soc_trace = agg_soc * ratio_e

                dis_trace = np.maximum(npfloat(0.0), p_trace)
                chg_trace = np.minimum(npfloat(0.0), p_trace)

                if float(st_sto.cost.annuity_factor) > 0.0:
                    ann_build_p, ann_build_e, fom, vom = get_storage_costs(st_sto, res, years_float)
                    lt = LTCostsSummary(
                        annualised_build_p=ann_build_p * cap_p,
                        annualised_build_e=ann_build_e * cap_e,
                        fom=fom * cap_p,
                        vom=vom * float(np.sum(dis_trace)),
                        fuel=0.0,
                    )
                else:
                    lt = _copy_lt_costs(st_sto)

                if getattr(st_sto, "inflows", False) and getattr(st_sto, "data_status", False) and len(st_sto.data) > 0:
                    inflows_gwh = st_sto.data
                    inflow_gross = float(np.sum(inflows_gwh))
                    if n_intervals > 0:
                        delta_e = np.empty_like(soc_trace)
                        initial_soc = float(getattr(st_sto, "initial_soc", 0.5)) * cap_e
                        delta_e[0] = soc_trace[0] - npfloat(initial_soc)
                        delta_e[1:] = np.diff(soc_trace)
                        eff_c = npfloat(st_sto.charge_efficiency)
                        eff_d = npfloat(st_sto.discharge_efficiency)
                        chg_int = np.abs(chg_trace) * npfloat(res) * eff_c
                        dis_int = (dis_trace * npfloat(res)) / eff_d
                        spill_gwh = np.maximum(npfloat(0.0), inflows_gwh + chg_int - dis_int - delta_e)
                        spillage_gross = float(np.sum(spill_gwh))
                    else:
                        spillage_gross = 0.0
                else:
                    inflow_gross = 0.0
                    spillage_gross = 0.0

                charge_gross = float(np.sum(chg_trace)) * res
            else:
                lt = _copy_lt_costs(st_sto)
                dis_trace = zeros_1d
                charge_gross = 0.0
                inflow_gross = 0.0
                spillage_gross = 0.0

            sto_specs_all[order] = (st_sto, cap_p, cap_e, new_p, new_e, min_b_e, max_b_e, dur, lt)
            tier = _asset_curtailment_tier(st_sto)
            tier_gen[tier] += dis_trace
            nodal_dispatch += dis_trace
            node_sto_traces.append((st_sto, dis_trace, charge_gross, inflow_gross, spillage_gross, tier))

        # 5c. Nodal merit-order curtailment & retention allocation (identical to Accessor)
        tier_curtail: dict[int, NDArray[npfloat]] = {}
        rem_curt = curt_trace.copy()
        for t_idx in range(1, 5):
            alloc = np.minimum(rem_curt, tier_gen[t_idx])
            tier_curtail[t_idx] = alloc
            rem_curt -= alloc

        actual_nodal_gen = nodal_dispatch - (curt_trace - rem_curt)
        nodal_disp_c = np.ascontiguousarray(nodal_dispatch, dtype=npfloat)
        actual_gen_c = np.ascontiguousarray(actual_nodal_gen, dtype=npfloat)
        tier_gen_c = {t_idx: np.ascontiguousarray(tier_gen[t_idx], dtype=npfloat) for t_idx in range(1, 5)}

        retention = np.empty(n_intervals, dtype=npfloat)
        net_retained = np.ascontiguousarray(actual_gen_c - exp_trace, dtype=npfloat)
        retention = safe_divide_array(net_retained, actual_gen_c, retention)
        retention = np.maximum(npfloat(0.0), retention)

        share_buf = np.empty(n_intervals, dtype=npfloat)

        for st_gen, disp_trace, tier in node_gen_traces:
            disp_c = np.ascontiguousarray(disp_trace, dtype=npfloat)
            share_nom = safe_divide_array(disp_c, nodal_disp_c, share_buf)
            nom_curt = np.minimum(disp_c, curt_trace * share_nom)

            share_tier = safe_divide_array(disp_c, tier_gen_c[tier], share_buf)
            exp_curt = tier_curtail[tier] * share_tier
            post_curt = disp_c - exp_curt
            local_cons = post_curt * retention

            gross_by_asset[("generator", int(st_gen.id))] = {
                "dispatch": float(np.sum(disp_c)) * res,
                "nominal_curtailment": float(np.sum(nom_curt)) * res,
                "expected_curtailment": float(np.sum(exp_curt)) * res,
                "post_curtailment_power": float(np.sum(post_curt)) * res,
                "local_consumption": float(np.sum(local_cons)) * res,
            }

        for st_sto, dis_trace, charge_gross, inflow_gross, spillage_gross, tier in node_sto_traces:
            dis_c = np.ascontiguousarray(dis_trace, dtype=npfloat)
            share_nom = safe_divide_array(dis_c, nodal_disp_c, share_buf)
            nom_curt = np.minimum(dis_c, curt_trace * share_nom)

            share_tier = safe_divide_array(dis_c, tier_gen_c[tier], share_buf)
            exp_curt = tier_curtail[tier] * share_tier
            post_curt = dis_c - exp_curt
            local_cons = post_curt * retention

            gross_by_asset[("storage", int(st_sto.id))] = {
                "discharge": float(np.sum(dis_c)) * res,
                "charge": charge_gross,
                "inflow": inflow_gross,
                "spillage": spillage_gross,
                "nominal_curtailment": float(np.sum(nom_curt)) * res,
                "expected_curtailment": float(np.sum(exp_curt)) * res,
                "post_curtailment_power": float(np.sum(post_curt)) * res,
                "local_consumption": float(np.sum(local_cons)) * res,
            }

    # 6. Finalize minor_lines, generators, and storages proxy maps
    for order, st_line in scenario.network.minor_lines.items():
        new_b = float(minor_new_build.get(order, 0.0))
        cap = float(st_line.initial_capacity) + new_b
        if float(st_line.cost.annuity_factor) > 0.0:
            ann_build, fom, _ = get_line_costs(st_line, res, years_float)
            lt = LTCostsSummary(
                annualised_build_p=ann_build * cap,
                annualised_build_e=0.0,
                fom=fom * cap,
                vom=0.0,
                fuel=0.0,
            )
        else:
            lt = _copy_lt_costs(st_line)
        minor_lines_map[order] = AssetSummary(
            st_line,
            capacity=cap,
            new_build=new_b,
            lt_costs=lt,
            node_start=nodes_map.get(st_line.node_start.order, st_line.node_start),
            node_end=nodes_map.get(st_line.node_end.order, st_line.node_end),
        )
        gross_by_asset[("line", int(st_line.id))] = {
            "transmission": 0.0,
            "line_use": 0.0,
        }

    for order, (st_gen, cap, new_b, lt) in gen_specs_all.items():
        gens_map[order] = AssetSummary(
            st_gen,
            capacity=cap,
            new_build=new_b,
            lt_costs=lt,
            node=nodes_map[st_gen.node.order],
            line=minor_lines_map[st_gen.line.order],
            fuel=fuels_map[st_gen.fuel.id] if st_gen.fuel.id in fuels_map else st_gen.fuel,
        )

    for order, (st_sto, cap_p, cap_e, new_p, new_e, min_b_e, max_b_e, dur, lt) in sto_specs_all.items():
        stos_map[order] = AssetSummary(
            st_sto,
            power_capacity=cap_p,
            energy_capacity=cap_e,
            new_build_p=new_p,
            new_build_e=new_e,
            min_build_e=min_b_e,
            max_build_e=max_b_e,
            duration=dur,
            lt_costs=lt,
            node=nodes_map[st_sto.node.order],
            line=minor_lines_map[st_sto.line.order],
        )

    return SolutionSummary(
        scenario=scenario,
        x=solutionTensor.x,
        static=scenario.static,
        fleet=FleetSummary(gens_map, stos_map, fuels_map),
        network=NetworkSummary(nodes_map, major_lines_map, minor_lines_map),
        gross_by_asset=gross_by_asset,
        lcoe=float(solutionTensor.lcoe),
        penalties=float(solutionTensor.penalties),
        annual_cost=float(solutionTensor.total_annual_cost),
        feasible=bool(getattr(solutionTensor, "feasible", True)),
        net_soc_delta_gwh=float(getattr(solutionTensor, "net_soc_delta_gwh", 0.0)),
        soc_cost_multiplier=float(getattr(solutionTensor, "soc_cost_multiplier", 1.0)),
        mc_summary=mc_summary,
    )


def summarize_solution(scenario: Any, sol: Any) -> SolutionSummary:
    """
    Coerces any evaluated or unevaluated solution representation (`SolutionSummary`,
    `SolutionTensor`, scalar `Solution`, or 1D decision vector `x`) into a `SolutionSummary`.
    """
    if isinstance(sol, SolutionSummary):
        return sol
    if isinstance(sol, np.ndarray):
        summary, _ = scenario.build_and_evaluate_solution(sol, retain=False, output="summary")
        return summary
    if type(sol).__name__ == "SolutionTensor" or hasattr(sol, "operations"):
        return summarize_tensor_solution(scenario, sol)
    return summarize_scalar_solution(scenario, sol)
