# type: ignore
"""
Immutable scenario-wide configuration, topology, exogenous time-series, and existing capacity tensors (`StaticTensor`).

Naming & Axis Conventions in `StaticTensor`:
- `N_<stem>`              : Dimension and technology counts
                            (`N_nodes`, `N_intervals`, `N_stor`, `N_hyd`, `N_peak`, `N_hvi`, `N_years`).
- `Eff_<stem>[_<chg|dis>]`: Charge/discharge and transmission efficiency vectors
                            (`Eff_stor_chg`, `Eff_stor_dis`, `Eff_lines`).
- `Cf_<stem>[_sum]`       : Exogenous capacity factor traces `(N_intervals, N_nodes)` and horizon sums `(N_nodes,)`.
- `Infl_<stem>`           : Exogenous natural energy inflow traces in GWh/interval (`Infl_phes`, `Infl_hyd`).
- `B_<stem>`              : Annual flexible fuel budgets `B_peak (N_years, N_peak - 1)` in GWh/year.
- `Ex_<stem>[_<P|E>]`     : Existing (initial) capacities in GW (`_P` or generators/lines) or GWh (`_E`).
- `R_<stem>_mask`         : Nodal presence masks (`R_nuke_mask`, `R_nlte_mask`).
- `P_<stem>`              : Exogenous nodal power traces in GW (`P_load`, `P_ror`, `P_netload_ror`).
- `X_<stem>_<offset|nodes|len>`: Decision-vector (`x`) slice descriptors mapping candidate builds to nodal indices.

Technology Index Axes:
- Storage `s in {0..3}` : 0 = `olphes`, 1 = `clphes|nphes`, 2 = `bess4h`, 3 = `bess2h`
                          (longest -> shortest duration; assumed, not enforced).
- Hydro   `h in {0..1}` : 0 = `pond` (pondage), 1 = `hydro` (seasonal reservoir).
- Baseload `m in {0}`   : 0 = `nuke` (nuclear baseload; extensible to additional baseload tiers such as coal).
- Peak    `k in {0..2}` : 0 = `biom` (biomass), 1 = `biog` (biogas), 2 = `ocgt` (open-cycle gas).
"""

import numpy as np
from numpy.typing import NDArray

from firm_ce.common.constants import JIT_ENABLED
from firm_ce.common.helpers import safe_divide_2d_1d
from firm_ce.common.jit_overload import jitclass
from firm_ce.common.typing import (
    DictType,
    TypedDict,
    TypedList,
    boolean,
    nbfloat,
    npfloat,
    nbintp,
    npint,
    npintp,
    unicode_type,
)
from firm_ce.scalar.entities.components import Fleet_InstanceType
from firm_ce.scalar.entities.topology import Network_InstanceType
from firm_ce.system.parameters import ScenarioParameters_InstanceType
from firm_ce.tensor.entities.costs import CostTensor, CostTensorType
from firm_ce.tensor.entities.network import GenerateTensorNetwork


if JIT_ENABLED:
    static_spec = [
        # -- Config --
        ("resolution", nbfloat),
        ("allowance_frac", nbfloat),
        ("allowance", nbfloat),
        ("N_intervals", nbintp),
        ("asset_node_map", DictType(unicode_type, nbintp[:])),
        ("relative_param", boolean),
        # -- Static Data --
        ("costs", CostTensorType),
        ("N_years", nbintp),
        ("years_float", nbfloat),
        ("year_of_interval", nbintp[:]),
        ("energy", nbfloat),
        ("legacy_costs", nbfloat),
        ("mean_annual_demand_mwh", nbfloat),
        # -- Efficiencies --
        # (N_stor,)
        ("Eff_stor_chg", nbfloat[:]),
        # (N_stor,)
        ("Eff_stor_chg", nbfloat[:]),
        ("Eff_stor_dis", nbfloat[:]),
        # (N_hyd,)
        ("Eff_hyd_dis", nbfloat[:]),
        # (N_hvi,)
        ("Eff_lines", nbfloat[:]),
        # -- Capacity Factor & Natural Inflow Time Series --
        # (N_intervals, N_nodes)
        ("Cf_pfix", nbfloat[:, :]),
        ("Cf_psat", nbfloat[:, :]),
        ("Cf_offw", nbfloat[:, :]),
        ("Cf_onsw", nbfloat[:, :]),
        ("Cf_nuke", nbfloat[:, :]),
        ("Cf_nlte", nbfloat[:, :]),
        ("Infl_phes", nbfloat[:, :]),
        # (N_nodes,) pre-summed capacity factor traces over horizon
        ("Cf_pfix_sum", nbfloat[:]),
        ("Cf_psat_sum", nbfloat[:]),
        ("Cf_offw_sum", nbfloat[:]),
        ("Cf_onsw_sum", nbfloat[:]),
        ("Cf_nuke_sum", nbfloat[:]),
        # (N_intervals, N_nodes, N_hyd)
        ("Infl_hyd", nbfloat[:, :, :]),
        # (N_years, N_peak - 1) -> 0: biomass, 1: biogas
        ("B_peak", nbfloat[:, :]),  # annual fuel budget
        # -- Initial SOC Fractions & Generator Availability / Must-Run Floors --
        ("Init_soc_stor", nbfloat[:, :]),
        ("Init_soc_hyd", nbfloat[:, :]),
        ("Avail_base", nbfloat[:, :]),
        ("Min_base", nbfloat[:, :]),
        ("Avail_peak", nbfloat[:, :]),
        # -- Existing Capacity --
        # (N_nodes,)
        ("Ex_ror", nbfloat[:]),
        ("Ex_nuke", nbfloat[:]),
        # (N_hvi,)
        ("Ex_lines", nbfloat[:]),
        # (N_nodes, N_hyd)
        ("Ex_hyd_P", nbfloat[:, :]),
        ("Ex_hyd_E", nbfloat[:, :]),
        # (N_nodes, N_stor)
        ("Ex_stor_P", nbfloat[:, :]),
        ("Ex_stor_E", nbfloat[:, :]),
        # -- Exogenous Power Traces (nodal, GW) --
        # (N_intervals, N_nodes)
        ("P_load", nbfloat[:, :]),
        ("P_ror", nbfloat[:, :]),
        ("P_netload_ror", nbfloat[:, :]),
        # -- Dimension Counts & Topology --
        ("N_nodes", nbintp),
        ("N_hvi", nbintp),
        ("N_stor", nbintp),
        ("N_hyd", nbintp),
        ("N_baseload", nbintp),
        ("N_peak", nbintp),
        # (N_nodes,)
        ("nodel_int", nbintp[:]),
        ("R_nuke_mask", boolean[:]),
        ("R_nlte_mask", boolean[:]),
        ("internal_loss", nbfloat[:]),
        # (N_hvi,)
        ("network_mask", boolean[:]),
        # (N_hvi, 2)
        ("network", nbintp[:, :]),
        # -- Network Cache --
        ("neigh_neighbors", nbintp[:]),
        ("neigh_lines", nbintp[:]),
        ("neigh_offsets", nbintp[:]),
        # -- x-vector mapping --
        ("abs_rel_scaler", nbfloat[:]),
        # -- MGA Energy Space Tech-Group Mapping (14 nodal_energy cols -> tech_group idx) --
        ("energy_tech_group_map", nbintp[:]),
        ("N_energy_tech_groups", nbintp),
        ("X_pfix_offset", nbintp),
        ("X_pfix_nodes", nbintp[:]),
        ("X_pfix_len", nbintp),
        ("X_psat_offset", nbintp),
        ("X_psat_nodes", nbintp[:]),
        ("X_psat_len", nbintp),
        ("X_offw_offset", nbintp),
        ("X_offw_nodes", nbintp[:]),
        ("X_offw_len", nbintp),
        ("X_onsw_offset", nbintp),
        ("X_onsw_nodes", nbintp[:]),
        ("X_onsw_len", nbintp),
        ("X_biog_offset", nbintp),
        ("X_biog_nodes", nbintp[:]),
        ("X_biog_len", nbintp),
        ("X_biom_offset", nbintp),
        ("X_biom_nodes", nbintp[:]),
        ("X_biom_len", nbintp),
        ("X_ocgt_offset", nbintp),
        ("X_ocgt_nodes", nbintp[:]),
        ("X_ocgt_len", nbintp),
        ("X_nuke_offset", nbintp),
        ("X_nuke_nodes", nbintp[:]),
        ("X_nuke_len", nbintp),
        ("X_nlte_offset", nbintp),
        ("X_nlte_nodes", nbintp[:]),
        ("X_nlte_len", nbintp),
        ("X_phes_P_offset", nbintp),
        ("X_phes_P_nodes", nbintp[:]),
        ("X_phes_P_len", nbintp),
        ("X_b2_P_offset", nbintp),
        ("X_b2_P_nodes", nbintp[:]),
        ("X_b2_P_len", nbintp),
        ("X_b4_P_offset", nbintp),
        ("X_b4_P_nodes", nbintp[:]),
        ("X_b4_P_len", nbintp),
        ("X_phes_E_offset", nbintp),
        ("X_phes_E_nodes", nbintp[:]),
        ("X_phes_E_len", nbintp),
        ("X_lines_offset", nbintp),
    ]
else:
    static_spec = []


@jitclass(static_spec)
class StaticTensor:
    def __init__(
        self,
        scenario_parameters: ScenarioParameters_InstanceType,
        fleet: Fleet_InstanceType,
        network: Network_InstanceType,
        asset_node_map: TypedDict[unicode_type, nbintp[:]],
        abs_rel_scaler: NDArray[float],
        relative_param: boolean,
    ):
        self.relative_param = relative_param
        self.resolution = scenario_parameters.resolution
        self.allowance_frac = scenario_parameters.allowance
        self.N_years = scenario_parameters.year_count
        self.years_float = scenario_parameters.year_float
        self.N_intervals = scenario_parameters.intervals_count
        self.year_of_interval = scenario_parameters.year_of_interval
        self.N_nodes = scenario_parameters.node_count
        self.N_hvi = network.major_line_count
        self.energy = scenario_parameters.demand_sum_mwh
        self.mean_annual_demand_mwh = self.energy / self.years_float
        self.abs_rel_scaler = abs_rel_scaler.copy()

        self.allowance = self.allowance_frac * 0.001 * self.energy  # GWh

        self.legacy_costs = 0.0
        for gen in fleet.generators.values():
            if gen.unit_type == "ror":
                self.legacy_costs += gen.initial_capacity * 1e6 * gen.cost.fom
                self.legacy_costs += gen.initial_capacity * 1e6 * gen.cost.capex_p / gen.cost.annuity_factor
        for sto in fleet.storages.values():
            if sto.unit_type in ("clphes", "hydro", "olphes", "pond"):
                self.legacy_costs += sto.initial_power_capacity * 1e6 * sto.cost.capex_p / sto.cost.annuity_factor
                self.legacy_costs += sto.initial_energy_capacity * 1e6 * sto.cost.capex_e / sto.cost.annuity_factor
                self.legacy_costs += sto.initial_power_capacity * 1e6 * sto.cost.fom

        self.nodel_int = np.arange(self.N_nodes, dtype=npintp)
        self.P_load = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.internal_loss = np.zeros(self.N_nodes, dtype=npfloat)
        for node in network.nodes.values():
            self.P_load[:, node.order] += node.data
            self.internal_loss[node.order] = node.internal_loss
            if node.order not in self.nodel_int:
                raise Exception

        empty_nodes = np.empty(0, dtype=npintp)

        _map = asset_node_map.get("pv_fixed", empty_nodes)
        self.X_pfix_offset = 0
        self.X_pfix_nodes = _map
        self.X_pfix_len = len(_map)

        _map = asset_node_map.get("pv_track", empty_nodes)
        self.X_psat_offset = self.X_pfix_len
        self.X_psat_nodes = _map
        self.X_psat_len = len(_map)

        _map = asset_node_map.get("offw", empty_nodes)
        self.X_offw_offset = self.X_psat_len + self.X_psat_offset
        self.X_offw_nodes = _map
        self.X_offw_len = len(_map)

        _map = asset_node_map.get("onsw", empty_nodes)
        self.X_onsw_offset = self.X_offw_len + self.X_offw_offset
        self.X_onsw_nodes = _map
        self.X_onsw_len = len(_map)

        _map = asset_node_map.get("biogas", empty_nodes)
        self.X_biog_offset = self.X_onsw_len + self.X_onsw_offset
        self.X_biog_nodes = _map
        self.X_biog_len = len(_map)

        _map = asset_node_map.get("biomass", empty_nodes)
        self.X_biom_offset = self.X_biog_len + self.X_biog_offset
        self.X_biom_nodes = _map
        self.X_biom_len = len(_map)

        _map = asset_node_map.get("ocgt", empty_nodes)
        self.X_ocgt_offset = self.X_biom_len + self.X_biom_offset
        self.X_ocgt_nodes = _map
        self.X_ocgt_len = len(_map)

        _map = asset_node_map.get("nuclear", empty_nodes)
        self.X_nuke_offset = self.X_ocgt_len + self.X_ocgt_offset
        self.X_nuke_nodes = _map
        self.X_nuke_len = len(_map)

        _map = asset_node_map.get("nuclear_lte", empty_nodes)
        self.X_nlte_offset = self.X_nuke_len + self.X_nuke_offset
        self.X_nlte_nodes = _map
        self.X_nlte_len = len(_map)

        _map = asset_node_map.get("new_phes", empty_nodes)
        self.X_phes_P_offset = self.X_nlte_len + self.X_nlte_offset
        self.X_phes_P_nodes = _map
        self.X_phes_P_len = len(_map)

        _map = asset_node_map.get("bess2h", empty_nodes)
        self.X_b2_P_offset = self.X_phes_P_len + self.X_phes_P_offset
        self.X_b2_P_nodes = _map
        self.X_b2_P_len = len(_map)

        _map = asset_node_map.get("bess4h", empty_nodes)
        self.X_b4_P_offset = self.X_b2_P_len + self.X_b2_P_offset
        self.X_b4_P_nodes = _map
        self.X_b4_P_len = len(_map)

        _map = asset_node_map.get("new_phes", empty_nodes)
        self.X_phes_E_offset = self.X_b4_P_len + self.X_b4_P_offset
        self.X_phes_E_nodes = _map
        self.X_phes_E_len = len(_map)

        self.X_lines_offset = self.X_phes_E_len + self.X_phes_E_offset

        basic_network = np.zeros((self.N_hvi, 2), npintp)
        self.Ex_lines = np.zeros(self.N_hvi, npfloat)
        self.Eff_lines = np.zeros(self.N_hvi, npfloat)
        for line in network.major_lines.values():
            line_order = line.order
            basic_network[line_order, 0] = line.node_start.order
            basic_network[line_order, 1] = line.node_end.order
            self.Ex_lines[line_order] = line.initial_capacity
            self.Eff_lines[line_order] = line.efficiency

        self.N_stor = 4  # 0: olphes, 1: clphes/aa_phes/e_phes, 2: bess4h, 3: bess2h
        self.N_hyd = 2  # 0: pond, 1: hydro
        self.N_baseload = 1  # 0: nuclear (extensible to additional baseload tiers)
        self.N_peak = 3  # 0: biomass, 1: biogas, 2: ocgt

        self.B_peak = np.zeros((self.N_years, self.N_peak - 1), npfloat)
        for fuel in fleet.fuels.values():
            if fuel.name == "biomass":
                self.B_peak[:, 0] = fuel.annual_limit
            if fuel.name == "biogas":
                self.B_peak[:, 1] = fuel.annual_limit

        self.Eff_stor_chg = np.zeros(self.N_stor, npfloat)
        self.Eff_stor_dis = np.zeros(self.N_stor, npfloat)
        storage_type_count = np.zeros(self.N_stor, npint)
        self.Eff_hyd_dis = np.zeros(self.N_hyd, npfloat)
        hyd_type_count = np.zeros(self.N_hyd, npint)

        for sto in fleet.storages.values():
            if sto.unit_type == "pond":
                self.Eff_hyd_dis[0] += sto.discharge_efficiency
                hyd_type_count[0] += 1
                continue
            elif sto.unit_type == "hydro":
                self.Eff_hyd_dis[1] += sto.discharge_efficiency
                hyd_type_count[1] += 1
                continue
            elif sto.unit_type == "olphes":
                s = 0  # Legacy open-loop PHES
            elif sto.unit_type in ("clphes", "aa_phes", "e_phes"):
                s = 1  # Legacy closed-loop + new-build closed-loop PHES
            elif sto.unit_type == "bess4h":
                s = 2  # 4-hour battery
            elif sto.unit_type == "bess2h":
                s = 3  # 2-hour battery
            else:
                continue
            self.Eff_stor_chg[s] += sto.charge_efficiency
            self.Eff_stor_dis[s] += sto.discharge_efficiency
            storage_type_count[s] += 1

        for s in range(self.N_stor):
            if storage_type_count[s] > 0:
                self.Eff_stor_chg[s] /= storage_type_count[s]
                self.Eff_stor_dis[s] /= storage_type_count[s]
            else:
                self.Eff_stor_chg[s] = 0.85
                self.Eff_stor_dis[s] = 0.85

        for h in range(self.N_hyd):
            if hyd_type_count[h] > 0:
                self.Eff_hyd_dis[h] /= hyd_type_count[h]
            else:
                self.Eff_hyd_dis[h] = 0.85

        self.Ex_ror = np.zeros(self.N_nodes, npfloat)
        self.Ex_nuke = np.zeros(self.N_nodes, npfloat)
        self.Ex_stor_P = np.zeros((self.N_nodes, self.N_stor), npfloat)
        self.Ex_stor_E = np.zeros((self.N_nodes, self.N_stor), npfloat)
        self.Ex_hyd_P = np.zeros((self.N_nodes, self.N_hyd), npfloat)
        self.Ex_hyd_E = np.zeros((self.N_nodes, self.N_hyd), npfloat)

        self.R_nuke_mask = np.zeros(self.N_nodes, np.bool_)
        self.R_nlte_mask = np.zeros(self.N_nodes, np.bool_)

        self.P_ror = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Cf_pfix = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Cf_psat = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Cf_onsw = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Cf_offw = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Cf_nuke = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Cf_nlte = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Infl_phes = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.Infl_hyd = np.zeros((self.N_intervals, self.N_nodes, self.N_hyd), npfloat)

        self.Avail_base = np.ones((self.N_nodes, self.N_baseload), npfloat)
        self.Min_base = np.zeros((self.N_nodes, self.N_baseload), npfloat)
        self.Avail_peak = np.ones((self.N_nodes, self.N_peak), npfloat)
        nuke_param_cnt = np.zeros(self.N_nodes, npint)
        nuke_avail_sum = np.zeros(self.N_nodes, npfloat)
        nuke_min_sum = np.zeros(self.N_nodes, npfloat)

        counts = np.zeros((6, self.N_nodes), npint)
        for gen in fleet.generators.values():
            n = gen.node.order
            if gen.unit_type == "pv_fixed":
                self.Cf_pfix[:, n] += gen.data
                counts[0, n] += 1
            elif gen.unit_type == "pv_track":
                self.Cf_psat[:, n] += gen.data
                counts[1, n] += 1
            elif gen.unit_type == "offw":
                self.Cf_offw[:, n] += gen.data
                counts[2, n] += 1
            elif gen.unit_type == "onsw":
                self.Cf_onsw[:, n] += gen.data
                counts[3, n] += 1
            elif gen.unit_type == "ror":
                self.Ex_ror[n] += gen.initial_capacity
                self.P_ror[:, n] += gen.initial_capacity * gen.data
            elif gen.unit_type == "nuclear":
                self.R_nuke_mask[n] = True
                self.Ex_nuke[n] += gen.initial_capacity
                if len(gen.data) > 0:
                    self.Cf_nuke[:, n] += gen.data
                    counts[4, n] += 1
                nuke_avail_sum[n] += gen.availability
                nuke_min_sum[n] += gen.min_operating
                nuke_param_cnt[n] += 1
            elif gen.unit_type in ("nuclear_lte", "nuclear_LTE"):
                self.R_nlte_mask[n] = True
                if len(gen.data) > 0:
                    self.Cf_nlte[:, n] += gen.data
                    counts[5, n] += 1
                nuke_avail_sum[n] += gen.availability
                nuke_min_sum[n] += gen.min_operating
                nuke_param_cnt[n] += 1
            elif gen.unit_type == "biomass":
                self.Avail_peak[n, 0] = gen.availability
            elif gen.unit_type == "biogas":
                self.Avail_peak[n, 1] = gen.availability
            elif gen.unit_type == "ocgt":
                self.Avail_peak[n, 2] = gen.availability

        for n in range(self.N_nodes):
            if nuke_param_cnt[n] > 0:
                self.Avail_base[n, 0] = nuke_avail_sum[n] / nuke_param_cnt[n]
                self.Min_base[n, 0] = nuke_min_sum[n] / nuke_param_cnt[n]

        safe_divide_2d_1d(self.Cf_pfix, counts[0], self.Cf_pfix)
        safe_divide_2d_1d(self.Cf_psat, counts[1], self.Cf_psat)
        safe_divide_2d_1d(self.Cf_offw, counts[2], self.Cf_offw)
        safe_divide_2d_1d(self.Cf_onsw, counts[3], self.Cf_onsw)
        safe_divide_2d_1d(self.Cf_nuke, counts[4], self.Cf_nuke)
        safe_divide_2d_1d(self.Cf_nlte, counts[5], self.Cf_nlte)

        self.Cf_pfix_sum = self.Cf_pfix.sum(axis=0).astype(npfloat)
        self.Cf_psat_sum = self.Cf_psat.sum(axis=0).astype(npfloat)
        self.Cf_offw_sum = self.Cf_offw.sum(axis=0).astype(npfloat)
        self.Cf_onsw_sum = self.Cf_onsw.sum(axis=0).astype(npfloat)
        self.Cf_nuke_sum = self.Cf_nuke.sum(axis=0).astype(npfloat)

        self.Init_soc_stor = np.full((self.N_nodes, self.N_stor), npfloat(0.5), dtype=npfloat)
        self.Init_soc_hyd = np.full((self.N_nodes, self.N_hyd), npfloat(0.5), dtype=npfloat)
        stor_soc_sum = np.zeros((self.N_nodes, self.N_stor), npfloat)
        stor_soc_cnt = np.zeros((self.N_nodes, self.N_stor), npint)
        hyd_soc_sum = np.zeros((self.N_nodes, self.N_hyd), npfloat)
        hyd_soc_cnt = np.zeros((self.N_nodes, self.N_hyd), npint)

        for sto in fleet.storages.values():
            n = sto.node.order
            if sto.unit_type == "olphes":
                self.Ex_stor_P[n, 0] += sto.initial_power_capacity
                self.Ex_stor_E[n, 0] += sto.initial_energy_capacity
                stor_soc_sum[n, 0] += sto.initial_soc
                stor_soc_cnt[n, 0] += 1
                if sto.inflows:
                    self.Infl_phes[:, n] += sto.data
            elif sto.unit_type in ("clphes", "aa_phes", "e_phes"):
                self.Ex_stor_P[n, 1] += sto.initial_power_capacity
                self.Ex_stor_E[n, 1] += sto.initial_energy_capacity
                stor_soc_sum[n, 1] += sto.initial_soc
                stor_soc_cnt[n, 1] += 1
            elif sto.unit_type == "bess4h":
                self.Ex_stor_P[n, 2] += sto.initial_power_capacity
                self.Ex_stor_E[n, 2] += sto.initial_energy_capacity
                stor_soc_sum[n, 2] += sto.initial_soc
                stor_soc_cnt[n, 2] += 1
            elif sto.unit_type == "bess2h":
                self.Ex_stor_P[n, 3] += sto.initial_power_capacity
                self.Ex_stor_E[n, 3] += sto.initial_energy_capacity
                stor_soc_sum[n, 3] += sto.initial_soc
                stor_soc_cnt[n, 3] += 1
            elif sto.unit_type == "pond":
                self.Infl_hyd[:, n, 0] += sto.data
                self.Ex_hyd_P[n, 0] += sto.initial_power_capacity
                self.Ex_hyd_E[n, 0] += sto.initial_energy_capacity
                hyd_soc_sum[n, 0] += sto.initial_soc
                hyd_soc_cnt[n, 0] += 1
            elif sto.unit_type == "hydro":
                self.Infl_hyd[:, n, 1] += sto.data
                self.Ex_hyd_P[n, 1] += sto.initial_power_capacity
                self.Ex_hyd_E[n, 1] += sto.initial_energy_capacity
                hyd_soc_sum[n, 1] += sto.initial_soc
                hyd_soc_cnt[n, 1] += 1

        for n in range(self.N_nodes):
            for s in range(self.N_stor):
                if stor_soc_cnt[n, s] > 0:
                    self.Init_soc_stor[n, s] = stor_soc_sum[n, s] / stor_soc_cnt[n, s]
            for h in range(self.N_hyd):
                if hyd_soc_cnt[n, h] > 0:
                    self.Init_soc_hyd[n, h] = hyd_soc_sum[n, h] / hyd_soc_cnt[n, h]

        self.P_netload_ror = np.zeros((self.N_intervals, self.N_nodes), npfloat)
        self.P_netload_ror = (self.P_load / (1 - self.internal_loss)) - self.P_ror

        (
            self.network,
            self.network_mask,
            self.neigh_neighbors,
            self.neigh_lines,
            self.neigh_offsets,
        ) = GenerateTensorNetwork(basic_network, self.nodel_int)

        self.costs = CostTensor(
            self.resolution,
            self.N_nodes,
            self.N_hvi,
            self.years_float,
            fleet,
            network,
        )

        # Build nodal_energy (14-col) -> tech_group index map from fleet tech_group metadata
        ut_to_tg = TypedDict.empty(key_type=unicode_type, value_type=unicode_type)
        ut_to_tg["pv_fixed"] = "pv"
        ut_to_tg["pv_track"] = "pv"
        ut_to_tg["offw"] = "offw"
        ut_to_tg["onsw"] = "onsw"
        ut_to_tg["nuclear"] = "nuke"
        ut_to_tg["nuclear_lte"] = "nuke"
        ut_to_tg["biomass"] = "bioe"
        ut_to_tg["biogas"] = "bioe"
        ut_to_tg["ocgt"] = "ocgt"
        ut_to_tg["phes"] = "phes"
        ut_to_tg["bess4h"] = "bess"
        ut_to_tg["bess2h"] = "bess"
        ut_to_tg["curtail"] = "curtail"
        ut_to_tg["transmission"] = "transmission"

        for gen in fleet.generators.values():
            ut = gen.unit_type
            if ut in ut_to_tg:
                ut_to_tg[ut] = gen.tech_group
        for sto in fleet.storages.values():
            ut = sto.unit_type
            if ut == "aa_phes" or ut == "e_phes" or ut == "clphes" or ut == "olphes":
                ut_to_tg["phes"] = sto.tech_group
            elif ut in ut_to_tg:
                ut_to_tg[ut] = sto.tech_group

        col_uts = TypedList.empty_list(unicode_type)
        col_uts.append("pv_fixed")
        col_uts.append("pv_track")
        col_uts.append("offw")
        col_uts.append("onsw")
        col_uts.append("nuclear")
        col_uts.append("nuclear_lte")
        col_uts.append("biomass")
        col_uts.append("biogas")
        col_uts.append("ocgt")
        col_uts.append("phes")
        col_uts.append("bess4h")
        col_uts.append("bess2h")
        col_uts.append("curtail")
        col_uts.append("transmission")

        tg_to_idx = TypedDict.empty(key_type=unicode_type, value_type=nbintp)
        energy_tg_map = np.empty(14, dtype=npintp)
        next_tg_idx = npintp(0)
        for k in range(14):
            tg = ut_to_tg[col_uts[k]]
            if tg not in tg_to_idx:
                tg_to_idx[tg] = next_tg_idx
                next_tg_idx += npintp(1)
            energy_tg_map[k] = tg_to_idx[tg]
        self.energy_tech_group_map = energy_tg_map
        self.N_energy_tech_groups = next_tg_idx


if JIT_ENABLED:
    StaticTensorType = StaticTensor.class_type.instance_type
else:
    StaticTensorType = StaticTensor
