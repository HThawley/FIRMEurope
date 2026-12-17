import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd

from firm_ce.io.config_validation import validate_model_config
from firm_ce.scalar.entities.components import construct_Generator_object, construct_Storage_object
from firm_ce.scalar.entities.costs import construct_UnitCost_object
from firm_ce.scalar.entities.topology import Line, Line_InstanceType, Node, Node_InstanceType
from firm_ce.scalar.methods import generator_m, storage_m
from firm_ce.system.config import ModelConfig
from firm_ce.system.space import assign_unit_type_idx, build_capacity_space_scaler
from firm_ce.common.typing import TypedDict, nbintp, npfloat


def test_inputs_csv_tech_group_mapping():
    gen_df = pd.read_csv("inputs/config/generators.csv")
    sto_df = pd.read_csv("inputs/config/storages.csv")

    assert "tech_group" in gen_df.columns
    assert "tech_group" in sto_df.columns
    assert not gen_df["tech_group"].isna().any()
    assert not sto_df["tech_group"].isna().any()

    gen_mapping = dict(
        zip(gen_df["unit_type"].str.lower(), gen_df["tech_group"].str.lower())
    )
    assert gen_mapping == {
        "pv_fixed": "pv",
        "pv_track": "pv",
        "offw": "offw",
        "onsw": "onsw",
        "nuclear": "nuke",
        "nuclear_lte": "nuke",
        "biomass": "bioe",
        "biogas": "bioe",
        "ocgt": "ocgt",
        "ror": "ror",
    }

    sto_mapping = dict(
        zip(sto_df["unit_type"].str.lower(), sto_df["tech_group"].str.lower())
    )
    assert sto_mapping == {
        "aa_phes": "phes",
        "e_phes": "phes",
        "clphes": "phes",
        "olphes": "phes",
        "bess2h": "bess",
        "bess4h": "bess",
        "hydro": "hydro",
        "pond": "hydro",
    }


def test_config_accepts_tech_group_and_hyphen_alias():
    logger = logging.getLogger("test_tech_group_config")
    for raw_agg in ("tech_group", "tech-group", "TECH-GROUP", "unit_type", "node", "none"):
        cfg_dict = {
            0: {"name": "type", "value": "mhmga"},
            1: {"name": "model_name", "value": "test"},
            2: {"name": "balancing_type", "value": "full"},
            3: {"name": "mga_space_agg", "value": raw_agg},
        }
        assert validate_model_config(cfg_dict, logger) is True
        mc = ModelConfig(cfg_dict)
        expected = raw_agg.lower().replace("-", "_")
        assert mc.mga_space_agg == expected


def test_generator_and_storage_instantiation_and_dynamic_copy_tech_group():
    node = Node(True, 0, 0, "DE", 0.0)
    line_cost = construct_UnitCost_object(
        capex_p=0.0, fom=0.0, vom=0.0, lifetime=1, discount_rate=0.05
    )
    line = Line(True, 0, 0, "conn", 0.0, node, node, 0.0, 0.0, 0.0, 0.0, "connection", False, line_cost)
    nodes = TypedDict.empty(key_type=nbintp, value_type=Node_InstanceType)
    nodes[0] = node
    lines = TypedDict.empty(key_type=nbintp, value_type=Line_InstanceType)
    lines[0] = line
    fuels = {0: {"id": 0, "name": "solar", "cost": 0.0, "emissions": 0.0}}

    gen_dict = {
        "id": 0,
        "name": "de_fix",
        "unit_size": 0.001,
        "max_build": 100.0,
        "min_build": 0.0,
        "initial_capacity": 0.0,
        "unit_type": "pv_fixed",
        "tech_group": "pv",
        "is_flexible": False,
        "node": "DE",
        "fuel": "solar",
        "line": "conn",
        "capex": 700.0,
        "fom": 10.0,
        "vom": 0.0,
        "lifetime": 25,
        "discount_rate": 0.05,
        "heat_rate_base": 0.0,
        "heat_rate_incr": 0.0,
    }
    gen = construct_Generator_object(gen_dict, fuels, nodes, lines, 0)
    assert gen.unit_type == "pv_fixed"
    assert gen.tech_group == "pv"

    # Fallback to unit_type when tech_group is omitted
    gen_dict_no_tg = {k: v for k, v in gen_dict.items() if k != "tech_group"}
    gen_fallback = construct_Generator_object(gen_dict_no_tg, fuels, nodes, lines, 1)
    assert gen_fallback.tech_group == "pv_fixed"

    sto_dict = {
        "id": 0,
        "name": "de_bess2h",
        "chargeable": True,
        "inflows": False,
        "initial_discha_capacity": 0.0,
        "initial_energy_capacity": 0.0,
        "duration": 2,
        "charge_efficiency": 0.9,
        "discharge_efficiency": 0.9,
        "max_build_p": 50.0,
        "max_build_e": 100.0,
        "min_build_p": 0.0,
        "min_build_e": 0.0,
        "unit_type": "bess2h",
        "tech_group": "bess",
        "node": "DE",
        "line": "conn",
        "capex_p": 400.0,
        "capex_e": 0.0,
        "fom": 5.0,
        "vom": 0.0,
        "lifetime": 15,
        "discount_rate": 0.05,
    }
    sto = construct_Storage_object(sto_dict, nodes, lines, 0)
    assert sto.unit_type == "bess2h"
    assert sto.tech_group == "bess"

    fleet = SimpleNamespace(generators={0: gen, 1: gen_fallback}, storages={0: sto})
    network = SimpleNamespace(major_lines={}, minor_lines={})
    assign_unit_type_idx(fleet, network, "scalar")
    assert gen.tech_group_idx >= 0
    assert sto.tech_group_idx >= 0

    gen_copy = generator_m.create_dynamic_copy(gen, nodes, lines, gen.fuel)
    assert gen_copy.tech_group == "pv"
    assert gen_copy.tech_group_idx == gen.tech_group_idx

    sto_copy = storage_m.create_dynamic_copy(sto, nodes, lines)
    assert sto_copy.tech_group == "bess"
    assert sto_copy.tech_group_idx == sto.tech_group_idx


def test_capacity_space_scaler_tech_group():
    n0 = SimpleNamespace(order=0, name="N0", mean_demand=npfloat(10.0))
    gens = {
        0: SimpleNamespace(unit_type="pv_fixed", tech_group="pv", candidate_x_idx=0, node=n0),
        1: SimpleNamespace(unit_type="pv_track", tech_group="pv", candidate_x_idx=1, node=n0),
        2: SimpleNamespace(unit_type="onsw", tech_group="onsw", candidate_x_idx=2, node=n0),
    }
    stos = {
        0: SimpleNamespace(unit_type="bess2h", tech_group="bess", candidate_p_x_idx=3, candidate_e_x_idx=-1, node=n0),
        1: SimpleNamespace(unit_type="bess4h", tech_group="bess", candidate_p_x_idx=4, candidate_e_x_idx=-1, node=n0),
        2: SimpleNamespace(unit_type="aa_phes", tech_group="phes", candidate_p_x_idx=5, candidate_e_x_idx=6, node=n0),
    }
    lines = {
        0: SimpleNamespace(unit_type="ac_ohl_transmission", candidate_x_idx=7),
        1: SimpleNamespace(unit_type="dc_subsea_transmission", candidate_x_idx=8),
    }
    scen = SimpleNamespace(
        lower_bounds_abs=np.zeros(9, dtype=npfloat),
        abs_rel_scaler=np.ones(9, dtype=npfloat),
        config=SimpleNamespace(
            parameterisation="absolute",
            mga_space_norm="absolute",
            mga_space_agg="tech-group",
        ),
        fleet=SimpleNamespace(generators=gens, storages=stos),
        network=SimpleNamespace(nodes={0: n0}, major_lines=lines),
    )

    proj = build_capacity_space_scaler(scen)
    assert list(scen.projection_groups.keys()) == [
        "pv",
        "onsw",
        "bess_power",
        "phes_power",
        "phes_energy",
        "transmission",
    ]
    assert proj.shape == (9, 6)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=npfloat)
    y = x @ proj
    assert np.allclose(y, [3.0, 3.0, 9.0, 6.0, 7.0, 17.0])
