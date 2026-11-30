# type: ignore
"""
Nodal and transmission cost coefficient container (`CostTensor`).

Naming Conventions in `CostTensor`:
- `F_<stem>[_<P|E>]` : Annualised fixed cost coefficients (capital annuity + FOM) per GW (`_P` or generators/lines) or per GWh (`_E`).
- `V_<stem>`         : Variable cost coefficients (VOM + fuel) per GWh of generation/discharge/flow.
"""

import numpy as np

from firm_ce.common.constants import JIT_ENABLED
from firm_ce.common.jit_overload import jitclass
from firm_ce.common.typing import nbfloat, npfloat
from firm_ce.scalar.entities.components import Fleet_InstanceType
from firm_ce.scalar.entities.topology import Network_InstanceType
from firm_ce.system.costs_common import (
    apportion_new_phes,
    get_generator_costs,
    get_line_costs,
    get_storage_costs,
)


if JIT_ENABLED:
    cost_spec = [
        # -- Fixed Costs --
        # (N_nodes,)
        ("F_pfix", nbfloat[:]),
        ("F_psat", nbfloat[:]),
        ("F_offw", nbfloat[:]),
        ("F_onsw", nbfloat[:]),
        ("F_biog", nbfloat[:]),
        ("F_biom", nbfloat[:]),
        ("F_ocgt", nbfloat[:]),
        ("F_nuke", nbfloat[:]),
        ("F_nlte", nbfloat[:]),
        ("F_aa_phes_P", nbfloat[:]),
        ("F_aa_phes_E", nbfloat[:]),
        ("F_e_phes_P", nbfloat[:]),
        ("F_e_phes_E", nbfloat[:]),
        ("E_aa_max", nbfloat[:]),
        ("F_b4_P", nbfloat[:]),
        ("F_b2_P", nbfloat[:]),
        # (N_hvi,)
        ("F_lines", nbfloat[:]),
        # -- Variable Costs --
        # (N_nodes,)
        ("V_pfix", nbfloat[:]),
        ("V_psat", nbfloat[:]),
        ("V_offw", nbfloat[:]),
        ("V_onsw", nbfloat[:]),
        ("V_biog", nbfloat[:]),
        ("V_biom", nbfloat[:]),
        ("V_ocgt", nbfloat[:]),
        ("V_nuke", nbfloat[:]),
        ("V_nlte", nbfloat[:]),
        ("V_phes", nbfloat[:]),
        ("V_b4", nbfloat[:]),
        ("V_b2", nbfloat[:]),
        # (N_hvi,)
        ("V_lines", nbfloat[:]),
    ]
else:
    cost_spec = []


@jitclass(cost_spec)
class CostTensor:
    def __init__(
        self,
        res: float,
        nodes: int,
        nhvi: int,
        years_float: float,
        fleet: Fleet_InstanceType,
        network: Network_InstanceType,
    ):
        # Initialize arrays based on static node dimensions
        self.F_pfix = np.zeros(nodes, dtype=npfloat)
        self.F_psat = np.zeros(nodes, dtype=npfloat)
        self.F_offw = np.zeros(nodes, dtype=npfloat)
        self.F_onsw = np.zeros(nodes, dtype=npfloat)
        self.F_biog = np.zeros(nodes, dtype=npfloat)
        self.F_biom = np.zeros(nodes, dtype=npfloat)
        self.F_ocgt = np.zeros(nodes, dtype=npfloat)
        self.F_nuke = np.zeros(nodes, dtype=npfloat)
        self.F_nlte = np.zeros(nodes, dtype=npfloat)
        self.F_aa_phes_P = np.zeros(nodes, dtype=npfloat)
        self.F_aa_phes_E = np.zeros(nodes, dtype=npfloat)
        self.F_e_phes_P = np.zeros(nodes, dtype=npfloat)
        self.F_e_phes_E = np.zeros(nodes, dtype=npfloat)
        self.F_b4_P = np.zeros(nodes, dtype=npfloat)
        self.F_b2_P = np.zeros(nodes, dtype=npfloat)
        self.F_lines = np.zeros(nhvi, dtype=npfloat)

        self.E_aa_max = np.zeros(nodes, dtype=npfloat)

        self.V_pfix = np.zeros(nodes, dtype=npfloat)
        self.V_psat = np.zeros(nodes, dtype=npfloat)
        self.V_offw = np.zeros(nodes, dtype=npfloat)
        self.V_onsw = np.zeros(nodes, dtype=npfloat)
        self.V_biog = np.zeros(nodes, dtype=npfloat)
        self.V_biom = np.zeros(nodes, dtype=npfloat)
        self.V_ocgt = np.zeros(nodes, dtype=npfloat)
        self.V_nuke = np.zeros(nodes, dtype=npfloat)
        self.V_nlte = np.zeros(nodes, dtype=npfloat)
        self.V_phes = np.zeros(nodes, dtype=npfloat)
        self.V_b4 = np.zeros(nodes, dtype=npfloat)
        self.V_b2 = np.zeros(nodes, dtype=npfloat)
        self.V_lines = np.zeros(nhvi, dtype=npfloat)

        for gen in fleet.generators.values():
            n = gen.node.order

            ann_build, fom, vom, fuel = get_generator_costs(gen, res, years_float)
            Fval = ann_build + fom
            Vval = vom + fuel

            if gen.unit_type == "pv_fixed":
                self.F_pfix[n] = Fval
                self.V_pfix[n] = Vval
            elif gen.unit_type == "pv_track":
                self.F_psat[n] = Fval
                self.V_psat[n] = Vval
            elif gen.unit_type == "offw":
                self.F_offw[n] = Fval
                self.V_offw[n] = Vval
            elif gen.unit_type == "onsw":
                self.F_onsw[n] = Fval
                self.V_onsw[n] = Vval
            elif gen.unit_type == "biogas":
                self.F_biog[n] = Fval
                self.V_biog[n] = Vval
            elif gen.unit_type == "biomass":
                self.F_biom[n] = Fval
                self.V_biom[n] = Vval
            elif gen.unit_type == "nuclear":
                self.F_nuke[n] = Fval
                self.V_nuke[n] = Vval
            elif gen.unit_type == "nuclear_lte":
                self.F_nlte[n] = Fval
                self.V_nlte[n] = Vval
            elif gen.unit_type == "ocgt":
                self.F_ocgt[n] = Fval
                self.V_ocgt[n] = Vval

        for sto in fleet.storages.values():
            n = sto.node.order

            ann_build_p, ann_build_e, fom, vom = get_storage_costs(sto, res, years_float)
            FvalP = ann_build_p + fom
            FvalE = ann_build_e
            Vval = vom

            if sto.unit_type == "aa_phes":
                self.F_aa_phes_P[n] = FvalP
                self.F_aa_phes_E[n] = FvalE
                self.E_aa_max[n] = sto.max_build_e
                self.V_phes[n] = Vval
            elif sto.unit_type == "e_phes":
                self.F_e_phes_P[n] = FvalP
                self.F_e_phes_E[n] = FvalE
                self.V_phes[n] = Vval
            elif sto.unit_type == "bess4h":
                self.F_b4_P[n] = FvalP
                self.V_b4[n] = Vval
            elif sto.unit_type == "bess2h":
                self.F_b2_P[n] = FvalP
                self.V_b2[n] = Vval

        for line in network.major_lines.values():
            n = line.order

            ann_build_p, fom, vom = get_line_costs(line, res, years_float)
            Fval = ann_build_p + fom
            Vval = vom

            self.F_lines[n] = Fval
            self.V_lines[n] = Vval


if JIT_ENABLED:
    CostTensorType = CostTensor.class_type.instance_type
else:
    CostTensorType = CostTensor


__all__ = [
    "CostTensor",
    "CostTensorType",
    "apportion_new_phes",
    "get_generator_costs",
    "get_line_costs",
    "get_storage_costs",
]
