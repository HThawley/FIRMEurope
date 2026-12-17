from types import SimpleNamespace
import logging

import numpy as np
import pytest

from firm_ce.optimisation.directions import (
    TENSOR_ENERGY_DIM_NAMES,
    build_semantic_alias_map,
    get_scaled_space_dim_names,
    parse_semantic_direction,
    resolve_firm_extrema_directions,
)
from firm_ce.system.config import ModelConfig, parse_and_validate_mga


def _dummy_scenario(projection_groups=None, node_names=("DE", "FR", "ES")):
    nodes = {i: SimpleNamespace(name=name, order=i) for i, name in enumerate(node_names)}
    gens = {0: SimpleNamespace(unit_type="onsw"), 1: SimpleNamespace(unit_type="pv_fixed")}
    stos = {0: SimpleNamespace(unit_type="bess2h")}
    return SimpleNamespace(
        network=SimpleNamespace(nodes=nodes),
        fleet=SimpleNamespace(generators=gens, storages=stos),
        projection_groups=projection_groups,
    )


def test_parse_semantic_direction_energy_space():
    dim_names = list(TENSOR_ENERGY_DIM_NAMES)
    alias_map = build_semantic_alias_map(dim_names)

    # +wind -nuclear -> +1 on offw (1), onsw (2); -1 on nuke (3)
    vec = parse_semantic_direction("+wind -nuclear", dim_names, alias_map=alias_map)
    expected = np.zeros(10)
    expected[1] = 1.0
    expected[2] = 1.0
    expected[3] = -1.0
    expected /= np.linalg.norm(expected)
    assert np.allclose(vec, expected)

    # Weighted expression & dict form
    vec_w = parse_semantic_direction("2*solar - 0.5*ocgt", dim_names, alias_map=alias_map)
    vec_d = parse_semantic_direction({"solar": 2.0, "ocgt": -0.5}, dim_names, alias_map=alias_map)
    assert np.allclose(vec_w, vec_d)
    assert np.isclose(np.linalg.norm(vec_w), 1.0)

    # Unknown name raises ValueError
    with pytest.raises(ValueError, match="Unknown dimension/alias"):
        parse_semantic_direction("+fusion -coal", dim_names, alias_map=alias_map)


def test_resolve_firm_extrema_directions_presets_and_semantics():
    scenario = _dummy_scenario()
    rng = np.random.default_rng(42)

    # 1. Legacy mga_extrema_dims="all" (tech_group: 10 components)
    cfg_legacy = SimpleNamespace(
        backend="tensor",
        mga_space_basis="energy",
        mga_space_agg="tech_group",
        mga_extrema_dims="all",
        mga_extrema_directions="none",
    )
    dirs_legacy = resolve_firm_extrema_directions(scenario, cfg_legacy, scaled_ndim=10, rng=rng)
    assert dirs_legacy.shape == (20, 10)

    # 2. Mixed presets + semantic expressions separated by ';' (accepts tech-group alias)
    cfg_mixed = SimpleNamespace(
        backend="tensor",
        mga_space_basis="energy",
        mga_space_agg="tech-group",
        mga_extrema_dims="none",
        mga_extrema_directions="all-min; +wind -solar; +nuclear -ocgt; sobol-sphere:4",
    )
    dirs_mixed = resolve_firm_extrema_directions(scenario, cfg_mixed, scaled_ndim=10, rng=rng)
    assert dirs_mixed.shape == (10 + 2 + 4, 10)
    assert np.allclose(np.linalg.norm(dirs_mixed, axis=1), 1.0)

    # 2b. Granular unit_type energy space (14 components)
    cfg_ut = SimpleNamespace(
        backend="tensor",
        mga_space_basis="energy",
        mga_space_agg="unit_type",
        mga_extrema_dims="none",
        mga_extrema_directions="+solar -bess",
    )
    ut_names = get_scaled_space_dim_names(scenario, cfg_ut, scaled_ndim=14)
    assert len(ut_names) == 14
    assert ut_names[0] == "pv_fixed" and ut_names[1] == "pv_track"
    dirs_ut = resolve_firm_extrema_directions(scenario, cfg_ut, scaled_ndim=14, rng=rng)
    assert dirs_ut.shape == (1, 14)

    # 3. Node aggregation space
    cfg_node = SimpleNamespace(
        backend="tensor",
        mga_space_basis="energy",
        mga_space_agg="node",
        mga_extrema_dims="none",
        mga_extrema_directions="+DE -FR",
    )
    dim_names = get_scaled_space_dim_names(scenario, cfg_node, scaled_ndim=3)
    assert dim_names == ["DE", "FR", "ES"]
    dirs_node = resolve_firm_extrema_directions(scenario, cfg_node, scaled_ndim=3, rng=rng)
    assert dirs_node.shape == (1, 3)
    assert np.allclose(dirs_node[0], [1 / np.sqrt(2), -1 / np.sqrt(2), 0.0])


def test_resolve_firm_extrema_directions_from_file(tmp_path):
    scenario = _dummy_scenario()
    npy_path = tmp_path / "dirs.npy"
    raw = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]])
    np.save(npy_path, raw)

    cfg = SimpleNamespace(
        backend="tensor",
        mga_space_basis="energy",
        mga_space_agg="node",
        mga_extrema_dims="none",
        mga_extrema_directions=str(npy_path),
    )
    dirs = resolve_firm_extrema_directions(scenario, cfg, scaled_ndim=3)
    assert dirs.shape == (2, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)


def test_config_validation_accepts_directions_and_legacy():
    logger = logging.getLogger("test_extrema_config")
    raw_cfg = {
        0: {"name": "type", "value": "mhmga"},
        1: {"name": "model_name", "value": "test_model"},
        2: {"name": "balancing_type", "value": "full"},
        3: {"name": "mga_steps", "value": "1"},
        4: {"name": "mga_extrema_dims", "value": "all"},
        5: {"name": "mga_extrema_directions", "value": "all-min; +wind -solar; sobol-sphere:6"},
    }
    assert parse_and_validate_mga(raw_cfg, logger) is True
    mc = ModelConfig(raw_cfg)
    assert mc.mga_extrema_dims == "all"
    assert mc.mga_extrema_directions == "all-min; +wind -solar; sobol-sphere:6"
