# type: ignore
from __future__ import annotations

from collections.abc import Sequence
import json
import os
import re
from typing import Any

import numpy as np
from mga.directions import (
    deduplicate_directions,
    list_direction_generators,
    normalize_directions,
    resolve_directions,
)

from firm_ce.common.typing import npfloat

# Canonical 10-component tech_group energy-space order matching ExtractEnergySpaceTensor (AGG_TECH_GROUP)
TENSOR_ENERGY_DIM_NAMES: tuple[str, ...] = (
    "pv",
    "offw",
    "onsw",
    "nuke",
    "bioe",
    "ocgt",
    "phes_dis",
    "bess_dis",
    "curtail",
    "transmission",
)

# Canonical 14-component unit_type energy-space order matching SolutionTensor.nodal_energy (AGG_UNIT_TYPE)
TENSOR_ENERGY_UNIT_TYPE_DIM_NAMES: tuple[str, ...] = (
    "pv_fixed",
    "pv_track",
    "offw",
    "onsw",
    "nuclear",
    "nuclear_lte",
    "biomass",
    "biogas",
    "ocgt",
    "phes_dis",
    "bess4h_dis",
    "bess2h_dis",
    "curtail",
    "transmission",
)

# Domain-level aliases expanded against whatever canonical dimension names exist in the active space
_SEMANTIC_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "solar": ("pv", "pv_fixed", "pv_track"),
    "pv": ("pv", "pv_fixed", "pv_track"),
    "wind": ("onsw", "offw"),
    "nuclear": ("nuke", "nuclear", "nuclear_lte"),
    "nuke": ("nuke", "nuclear", "nuclear_lte"),
    "nuke_all": ("nuke", "nuclear", "nuclear_lte"),
    "bio": ("bioe", "biomass", "biogas"),
    "bioe": ("bioe", "biomass", "biogas"),
    "bioenergy": ("bioe", "biomass", "biogas"),
    "gas": ("ocgt", "ccgt"),
    "fossil_gas": ("ocgt", "ccgt"),
    "phes": ("phes", "phes_dis", "phes_power", "aa_phes", "e_phes"),
    "phes_e": ("phes_energy",),
    "bess": ("bess", "bess_dis", "bess4h_dis", "bess2h_dis", "bess_power", "bess2h_power", "bess4h_power", "bess2h", "bess4h"),
    "battery": ("bess", "bess_dis", "bess4h_dis", "bess2h_dis", "bess_power", "bess2h_power", "bess4h_power", "bess2h", "bess4h"),
    "curtailment": ("curtail",),
    "vre": ("pv", "pv_fixed", "pv_track", "onsw", "offw"),
    "renewable": ("pv", "pv_fixed", "pv_track", "onsw", "offw"),
    "renewables": ("pv", "pv_fixed", "pv_track", "onsw", "offw"),
    "storage": ("phes", "bess", "phes_dis", "bess_dis", "bess4h_dis", "bess2h_dis", "phes_power", "bess_power", "bess2h_power", "bess4h_power"),
}

_TERM_RE = re.compile(
    r"([+-]?)\s*(?:(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\*\s*)?([A-Za-z0-9_.-]+)"
)


_DEFAULT_TENSOR_UT_TO_TG: dict[str, str] = {
    "pv_fixed": "pv",
    "pv_track": "pv",
    "offw": "offw",
    "onsw": "onsw",
    "nuclear": "nuke",
    "nuclear_lte": "nuke",
    "biomass": "bioe",
    "biogas": "bioe",
    "ocgt": "ocgt",
    "phes": "phes",
    "bess4h": "bess",
    "bess2h": "bess",
    "curtail": "curtail",
    "transmission": "transmission",
}

_TENSOR_NODAL_ENERGY_COL_UTS: tuple[str, ...] = (
    "pv_fixed",
    "pv_track",
    "offw",
    "onsw",
    "nuclear",
    "nuclear_lte",
    "biomass",
    "biogas",
    "ocgt",
    "phes",
    "bess4h",
    "bess2h",
    "curtail",
    "transmission",
)


def get_tensor_energy_tech_group_names(fleet) -> list[str]:
    """
    Returns ordered tech_group dimension names matching `StaticTensor.energy_tech_group_map`,
    derived directly from the `tech_group` attributes on `fleet.generators` and `fleet.storages`.
    """
    ut_to_tg = dict(_DEFAULT_TENSOR_UT_TO_TG)
    if fleet is not None:
        for gen in getattr(fleet, "generators", {}).values():
            ut = getattr(gen, "unit_type", "")
            if ut in ut_to_tg:
                ut_to_tg[ut] = getattr(gen, "tech_group", ut_to_tg[ut])
        for sto in getattr(fleet, "storages", {}).values():
            ut = getattr(sto, "unit_type", "")
            if ut in ("aa_phes", "e_phes", "clphes", "olphes"):
                ut_to_tg["phes"] = getattr(sto, "tech_group", ut_to_tg["phes"])
            elif ut in ut_to_tg:
                ut_to_tg[ut] = getattr(sto, "tech_group", ut_to_tg[ut])

    seen: dict[str, None] = {}
    for ut in _TENSOR_NODAL_ENERGY_COL_UTS:
        seen.setdefault(ut_to_tg[ut], None)
    return list(seen.keys())


def get_scaled_space_dim_names(scenario, config, scaled_ndim: int) -> list[str]:
    """Resolves canonical dimension names for the active 3-axis MGA scaled space."""
    basis = str(getattr(config, "mga_space_basis", "capacity")).lower()
    agg = str(getattr(config, "mga_space_agg", "unit_type")).lower().replace("-", "_")
    backend = str(getattr(config, "backend", "scalar")).lower()

    if agg == "node":
        nodes = sorted(scenario.network.nodes.values(), key=lambda n: n.order)
        names = [str(n.name) for n in nodes]
        if len(names) == scaled_ndim:
            return names

    if basis == "energy":
        if backend == "tensor":
            comp_names = (
                get_tensor_energy_tech_group_names(getattr(scenario, "fleet", None))
                if agg == "tech_group"
                else list(TENSOR_ENERGY_UNIT_TYPE_DIM_NAMES)
            )
        else:
            if agg == "tech_group":
                gen_types = sorted({getattr(g, "tech_group", g.unit_type) for g in scenario.fleet.generators.values()})
                sto_types = sorted({getattr(s, "tech_group", s.unit_type) for s in scenario.fleet.storages.values()})
            else:
                gen_types = sorted({g.unit_type for g in scenario.fleet.generators.values()})
                sto_types = sorted({s.unit_type for s in scenario.fleet.storages.values()})
            comp_names = gen_types + sto_types + ["transmission"]

        if agg in ("unit_type", "tech_group") and len(comp_names) == scaled_ndim:
            return comp_names
        if agg == "none":
            nodes = sorted(scenario.network.nodes.values(), key=lambda n: n.order)
            names = [f"{n.name}.{comp}" for n in nodes for comp in comp_names]
            if len(names) == scaled_ndim:
                return names

    if basis == "capacity" and agg in ("unit_type", "tech_group"):
        groups = getattr(scenario, "projection_groups", None)
        if groups is None and hasattr(scenario, "build_capacity_space_scaler"):
            scenario.build_capacity_space_scaler()
            groups = getattr(scenario, "projection_groups", None)
        if groups is not None and len(groups) == scaled_ndim:
            return [str(k) for k in groups.keys()]

    return [f"dim_{k}" for k in range(scaled_ndim)]


def build_semantic_alias_map(dim_names: Sequence[str]) -> dict[str, list[int]]:
    """Builds a case-insensitive lookup mapping dimension names and domain aliases to indices."""
    alias_map: dict[str, list[int]] = {}
    name_to_idx: dict[str, int] = {}

    for idx, raw_name in enumerate(dim_names):
        key = str(raw_name).strip().lower()
        name_to_idx[key] = idx
        alias_map[key] = [idx]
        alias_map[f"dim_{idx}"] = [idx]
        alias_map[str(idx)] = [idx]

    # Expand curated semantic groups against present dimensions
    for alias, targets in _SEMANTIC_ALIAS_GROUPS.items():
        matched = [name_to_idx[t] for t in targets if t in name_to_idx]
        if matched and alias not in alias_map:
            alias_map[alias] = matched

    # Dynamic transmission alias for capacity space (e.g., ac_ohl_transmission, dc_subsea_transmission, ...)
    trans_indices = [
        idx for idx, raw_name in enumerate(dim_names) if "transmission" in str(raw_name).lower()
    ]
    if trans_indices:
        alias_map.setdefault("trans", trans_indices)
        alias_map.setdefault("transmission", trans_indices)

    return alias_map


def parse_semantic_direction(
    expr: str | dict[str, float],
    dim_names: Sequence[str],
    *,
    alias_map: dict[str, list[int]] | None = None,
) -> np.ndarray:
    """
    Parses a semantic direction specification into a unit vector of length `len(dim_names)`.

    Examples:
        - `"+wind -nuclear"`
        - `"2*solar - 0.5*ocgt"`
        - `{"wind": 1.0, "solar": -1.0}`
    """
    scaled_ndim = len(dim_names)
    lookup = alias_map if alias_map is not None else build_semantic_alias_map(dim_names)
    vec = np.zeros(scaled_ndim, dtype=npfloat)

    if isinstance(expr, dict):
        if not expr:
            raise ValueError("Semantic direction dict cannot be empty.")
        for raw_key, weight in expr.items():
            key = str(raw_key).strip().lower()
            if key not in lookup:
                raise ValueError(
                    f"Unknown dimension/alias '{raw_key}' in semantic direction. "
                    f"Available dimensions: {list(dim_names)}"
                )
            for idx in lookup[key]:
                vec[idx] += npfloat(weight)
        return normalize_directions(vec, scaled_ndim)[0]

    if not isinstance(expr, str):
        raise TypeError(f"Expected str or dict for semantic direction, got {type(expr).__name__}.")

    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Semantic direction expression cannot be empty.")

    pos = 0
    matched_any = False
    n_chars = len(cleaned)
    while pos < n_chars:
        while pos < n_chars and cleaned[pos].isspace():
            pos += 1
        if pos >= n_chars:
            break
        m = _TERM_RE.match(cleaned, pos)
        if not m:
            raise ValueError(
                f"Invalid semantic direction syntax near '{cleaned[pos:]}' in '{expr}'."
            )
        sign_str, coeff_str, token = m.groups()
        if matched_any and not sign_str:
            raise ValueError(
                f"Missing '+' or '-' operator before '{token}' in semantic direction '{expr}'."
            )
        sign = -1.0 if sign_str == "-" else 1.0
        coeff = float(coeff_str) if coeff_str is not None else 1.0
        key = token.lower()
        if key not in lookup:
            raise ValueError(
                f"Unknown dimension/alias '{token}' in semantic direction '{expr}'. "
                f"Available dimensions: {list(dim_names)}"
            )
        for idx in lookup[key]:
            vec[idx] += npfloat(sign * coeff)
        matched_any = True
        pos = m.end()

    if not matched_any:
        raise ValueError(f"Could not parse semantic direction '{expr}'.")

    return normalize_directions(vec, scaled_ndim)[0]


def _load_directions_from_file(
    filepath: str,
    dim_names: Sequence[str],
    alias_map: dict[str, list[int]],
    scaled_ndim: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".npy":
        return normalize_directions(np.load(filepath), scaled_ndim)
    if ext == ".json":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return _resolve_any_spec(data, dim_names, alias_map, scaled_ndim, rng)
    if ext == ".csv":
        arr = np.loadtxt(filepath, delimiter=",", dtype=npfloat)
        return normalize_directions(arr, scaled_ndim)
    raise ValueError(f"Unsupported direction file extension '{ext}' for '{filepath}'.")


def _resolve_single_string_token(
    token: str,
    dim_names: Sequence[str],
    alias_map: dict[str, list[int]],
    scaled_ndim: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    cleaned = token.strip()
    if not cleaned or cleaned.lower() == "none":
        return np.empty((0, scaled_ndim), dtype=npfloat)

    if os.path.isfile(cleaned):
        return _load_directions_from_file(cleaned, dim_names, alias_map, scaled_ndim, rng)

    # First try registered MGA presets / composable preset expressions (e.g. 'all', 'sobol-sphere:16', 'all+simplex')
    try:
        return resolve_directions(cleaned, scaled_ndim, rng=rng, deduplicate=False)
    except ValueError as preset_err:
        # Next try semantic linear expression (e.g. '+wind -nuclear', '2*pv - ocgt')
        try:
            vec = parse_semantic_direction(cleaned, dim_names, alias_map=alias_map)
            return vec.reshape(1, scaled_ndim)
        except ValueError as sem_err:
            raise ValueError(
                f"Could not resolve extrema direction '{cleaned}' as a registered preset "
                f"({', '.join(list_direction_generators())}) or semantic expression "
                f"over {list(dim_names)}. Preset error: {preset_err}; Semantic error: {sem_err}"
            ) from sem_err


def _resolve_any_spec(
    spec: Any,
    dim_names: Sequence[str],
    alias_map: dict[str, list[int]],
    scaled_ndim: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    if spec is None:
        return np.empty((0, scaled_ndim), dtype=npfloat)

    if isinstance(spec, str):
        cleaned = spec.strip()
        if not cleaned or cleaned.lower() == "none":
            return np.empty((0, scaled_ndim), dtype=npfloat)
        # Semicolon or pipe separates multiple specs in config.csv
        segments = [s.strip() for s in re.split(r"[;|]", cleaned) if s.strip()]
        chunks = [
            _resolve_single_string_token(seg, dim_names, alias_map, scaled_ndim, rng)
            for seg in segments
        ]
        non_empty = [c for c in chunks if c.size > 0]
        return (
            np.ascontiguousarray(np.vstack(non_empty), dtype=npfloat)
            if non_empty
            else np.empty((0, scaled_ndim), dtype=npfloat)
        )

    if isinstance(spec, dict):
        return parse_semantic_direction(spec, dim_names, alias_map=alias_map).reshape(1, scaled_ndim)

    if callable(spec):
        return resolve_directions(spec, scaled_ndim, rng=rng, deduplicate=False)

    if isinstance(spec, np.ndarray):
        return normalize_directions(spec, scaled_ndim)

    if isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            return np.empty((0, scaled_ndim), dtype=npfloat)
        # Pure numeric 1D/2D array-like
        first = spec[0]
        if isinstance(first, (int, float, np.number)) and not isinstance(first, bool):
            return normalize_directions(spec, scaled_ndim)
        chunks = [_resolve_any_spec(item, dim_names, alias_map, scaled_ndim, rng) for item in spec]
        non_empty = [c for c in chunks if c.size > 0]
        return (
            np.ascontiguousarray(np.vstack(non_empty), dtype=npfloat)
            if non_empty
            else np.empty((0, scaled_ndim), dtype=npfloat)
        )

    raise TypeError(f"Unsupported extrema direction specification type: {type(spec).__name__}")


def resolve_firm_extrema_directions(
    scenario,
    config,
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Resolves `config.mga_extrema_directions` (or legacy `config.mga_extrema_dims`) into a
    deduplicated, unit-normalized (K, scaled_ndim) direction matrix for MHMGA.
    """
    raw_dirs = getattr(config, "mga_extrema_directions", "none")
    use_new = raw_dirs is not None and not (isinstance(raw_dirs, str) and raw_dirs.strip().lower() == "none")

    spec = raw_dirs if use_new else getattr(config, "mga_extrema_dims", "none")
    if spec is None or (isinstance(spec, str) and spec.strip().lower() == "none"):
        return np.empty((0, scaled_ndim), dtype=npfloat)

    dim_names = get_scaled_space_dim_names(scenario, config, scaled_ndim)
    alias_map = build_semantic_alias_map(dim_names)

    resolved = _resolve_any_spec(spec, dim_names, alias_map, scaled_ndim, rng)
    if resolved.size == 0:
        return np.empty((0, scaled_ndim), dtype=npfloat)

    return deduplicate_directions(resolved)
