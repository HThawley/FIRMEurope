"""
An example script for loading and evaluating FIRM solutions (single-solution or MHMGA near-optimal
alternatives) and exporting them into the CSV table format required by the third-party `mga4all` tool.

The exported folder contains:
  - `node_coordinates.csv`
  - `tech_parameters.csv`
  - `capacity_values.csv`
  - `flow_timeseries_alternative_{i}.csv` (one per alternative)
"""

import os
import time
import numpy as np
import pandas as pd

from firm_ce.model import Model
from firm_ce.common.typing import npfloat
from firm_ce.analysis.mga4all import MGA4AllConfig, export_to_mga4all


def resolve_single_solution_x(
    scenario,
    run_mode: str,
    x_loc: str | None = None,
    x0_fallback: bool = True,
) -> np.ndarray:
    """Resolves the decision vector `x` for a single_time scenario using a fallback chain."""
    sol_dir = scenario.solution_dir

    if run_mode == "new":
        if scenario.x0.size == 0:
            raise ValueError(f"No initial guess (x0) provided for scenario '{scenario.name}'.")
        scenario.create_solution_directory()
        return scenario.x0.astype(npfloat)

    if x_loc == "latest_population":
        npy_path = os.path.join(sol_dir, "latest_population.npy")
        csv_path = os.path.join(sol_dir, "latest_population.csv")
        if os.path.exists(npy_path):
            return np.load(npy_path)[0, 3:].astype(npfloat)
        if os.path.exists(csv_path):
            return pd.read_csv(csv_path, header=None, nrows=1).to_numpy()[0, 3:].astype(npfloat)

    curr_opt = os.path.join(sol_dir, "current_optimum.csv")
    if os.path.exists(curr_opt):
        return pd.read_csv(curr_opt, header=None).to_numpy().flatten()[2:].astype(npfloat)

    for stat_name, is_rel in (("x_rel", True), ("x_abs", False)):
        stat_path = os.path.join(sol_dir, "statistics", f"{stat_name}.csv")
        if os.path.exists(stat_path):
            x = pd.read_csv(stat_path, header=None).to_numpy().flatten().astype(npfloat)
            if scenario.config.parameterisation == "relative" and not is_rel:
                return scenario.convert_x_to_rel(x)
            if scenario.config.parameterisation == "absolute" and is_rel:
                return scenario.convert_x_to_abs(x)
            return x

    if x0_fallback and scenario.x0.size > 0:
        return scenario.x0.astype(npfloat)

    raise FileNotFoundError(f"Could not locate any solved decision vector in '{sol_dir}'.")


def _load_latest_mga_csv(
    mga_dir: str,
    final_names: tuple[str, ...],
    history_names: tuple[str, ...] = (),
) -> pd.DataFrame | None:
    for fname in final_names:
        fpath = os.path.join(mga_dir, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            df = pd.read_csv(fpath)
            if len(df) > 0:
                return df

    for fname in history_names:
        fpath = os.path.join(mga_dir, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            df = pd.read_csv(fpath)
            if len(df) > 0:
                if "iter" in df.columns:
                    df = df[df["iter"] == df["iter"].max()]
                return df

    return None


def _load_mhmga_niche_types(mga_dir: str) -> tuple[dict[str, str], bool]:
    """
    Returns `(niche_type_map, has_explicit_metadata)` mapping `niche_id` ->
    `'optimal' | 'extreme' | 'diverse'`.

    Prefers `mga-niche_metadata.csv` written by `mhmga.Logger.finalize()`, falling
    back to inferring extrema niche IDs from `mga-extrema*.csv` if metadata is absent.
    """
    meta_path = os.path.join(mga_dir, "mga-niche_metadata.csv")
    if os.path.exists(meta_path) and os.path.getsize(meta_path) > 0:
        meta_df = pd.read_csv(meta_path)
        if "niche_id" in meta_df.columns and "niche_type" in meta_df.columns and len(meta_df) > 0:
            return (
                {
                    str(nid): str(ntype).strip().lower()
                    for nid, ntype in zip(meta_df["niche_id"], meta_df["niche_type"])
                },
                True,
            )

    inferred: dict[str, str] = {"optimum": "optimal"}
    found_extrema_info = False
    for fname in ("mga-extrema.csv", "mga-extrema_history.csv", "mga-extrema_tracking.csv"):
        fpath = os.path.join(mga_dir, fname)
        if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
            ext_df = pd.read_csv(fpath, usecols=["niche_id"])
            if len(ext_df) > 0:
                found_extrema_info = True
                for nid in ext_df["niche_id"].astype(str).unique():
                    inferred[nid] = "extreme"
                break

    return inferred, found_extrema_info


def resolve_mhmga_noptima_xs(
    scenario,
    *,
    include_optimum: bool = True,
    include_noptima: bool = True,
    include_extrema: bool = False,
    include_diversity: bool = True,
) -> np.ndarray:
    """
    Resolves MHMGA decision vectors `xs` from `mga_logs` using composable selection flags:
      - `include_optimum`:   base-case optimum (`niche_type == 'optimal'`)
      - `include_noptima`:   Pareto knee points for extrema niches (`mga-noptima.csv`, `niche_type == 'extreme'`)
      - `include_extrema`:   strict extrema points for extrema niches (`mga-extrema.csv`)
      - `include_diversity`: diversity niche points (`mga-noptima.csv`, `niche_type == 'diverse'`)
    """
    if not any((include_optimum, include_noptima, include_extrema, include_diversity)):
        raise ValueError(
            "At least one of include_optimum, include_noptima, include_extrema, or include_diversity must be True."
        )

    mga_dir = os.path.join(scenario.solution_dir, "mga_logs")
    ndim = len(scenario.lower_bounds)

    niche_types, has_type_info = _load_mhmga_niche_types(mga_dir)

    nopt_df = None
    if include_optimum or include_noptima or include_diversity:
        nopt_df = _load_latest_mga_csv(
            mga_dir,
            final_names=("mga-noptima.csv", "mga-alternatives.csv", "mga_alternatives.csv"),
            history_names=("mga-noptima_history.csv", "mga-evolution.csv"),
        )

    ext_df = None
    if include_extrema:
        ext_df = _load_latest_mga_csv(
            mga_dir,
            final_names=("mga-extrema.csv",),
            history_names=("mga-extrema_history.csv",),
        )

    def _extract_finite_xs(df: pd.DataFrame) -> np.ndarray:
        if df is None or len(df) == 0:
            return np.empty((0, ndim), dtype=npfloat)
        arr = df.iloc[:, -ndim:].to_numpy(dtype=npfloat)
        valid = np.all(np.isfinite(arr), axis=1)
        return arr[valid]

    opt_xs = np.empty((0, ndim), dtype=npfloat)
    knee_xs = np.empty((0, ndim), dtype=npfloat)
    ext_xs = np.empty((0, ndim), dtype=npfloat)
    div_xs = np.empty((0, ndim), dtype=npfloat)

    if nopt_df is not None and len(nopt_df) > 0:
        if "niche_id" in nopt_df.columns:
            nids = nopt_df["niche_id"].astype(str)
            is_opt_mask = (nids == "optimum") | (nids.map(niche_types) == "optimal")
            if has_type_info:
                is_knee_mask = (nids.map(niche_types) == "extreme") & ~is_opt_mask
                is_div_mask = ~is_opt_mask & ~is_knee_mask
            else:
                is_knee_mask = ~is_opt_mask if include_noptima else pd.Series(False, index=nopt_df.index)
                is_div_mask = ~is_opt_mask & ~is_knee_mask
        else:
            is_opt_mask = pd.Series(np.arange(len(nopt_df)) == 0, index=nopt_df.index)
            is_knee_mask = ~is_opt_mask if include_noptima else pd.Series(False, index=nopt_df.index)
            is_div_mask = ~is_opt_mask & ~is_knee_mask

        if include_optimum:
            opt_xs = _extract_finite_xs(nopt_df[is_opt_mask])
        if include_noptima:
            knee_xs = _extract_finite_xs(nopt_df[is_knee_mask])
        if include_diversity:
            div_xs = _extract_finite_xs(nopt_df[is_div_mask])

    if include_extrema:
        if ext_df is not None and len(ext_df) > 0:
            ext_xs = _extract_finite_xs(ext_df)
        elif not any(arr.shape[0] > 0 for arr in (opt_xs, knee_xs, div_xs)):
            raise FileNotFoundError(
                f"include_extrema=True requested, but neither 'mga-extrema.csv' nor "
                f"'mga-extrema_history.csv' was found in '{mga_dir}'."
            )

    parts = [arr for arr in (opt_xs, knee_xs, ext_xs, div_xs) if arr.shape[0] > 0]
    if not parts:
        raise FileNotFoundError(f"Could not find valid MHMGA alternatives in '{mga_dir}'.")

    xs = np.vstack(parts).astype(npfloat)
    print(
        f"Resolved MHMGA points ({scenario.name}): "
        f"{len(opt_xs)} optimum, {len(knee_xs)} noptima (knees), "
        f"{len(ext_xs)} extrema, {len(div_xs)} diversity -> {len(xs)} total"
    )
    return xs


def load_and_evaluate_solutions(
    scenario,
    run_mode: str,
    mhmga_indices: list[int] | None = None,
    deduplicate_optimum: bool = True,
    *,
    include_optimum: bool = True,
    include_noptima: bool = True,
    include_extrema: bool = False,
    include_diversity: bool = True,
):
    """Loads decision vectors and evaluates the scenario solution(s)."""
    if not scenario.data_status:
        scenario.load_datafiles()

    if scenario.config.type == "single_time":
        x = resolve_single_solution_x(scenario, run_mode)
        scenario.build_and_evaluate_solutions(x)
    elif scenario.config.type.startswith("mhmga"):
        xs = resolve_mhmga_noptima_xs(
            scenario,
            include_optimum=include_optimum,
            include_noptima=include_noptima,
            include_extrema=include_extrema,
            include_diversity=include_diversity,
        )
        scenario.build_and_evaluate_solutions(xs, mhmga_indices=mhmga_indices)

        if deduplicate_optimum:
            active_list = scenario.noptimaTensors if scenario.noptimaTensors is not None else scenario.noptima
            if active_list and len(active_list) > 1:
                lcoes = [n.lcoe for n in active_list]
                opt_lcoe = lcoes[0]
                dup_mask = np.isclose(lcoes, opt_lcoe, rtol=1e-6)
                # Keep the first optimum (index 0) and filter out subsequent duplicate optimum entries
                dup_mask[0] = False
                if scenario.noptima is not None:
                    scenario.noptima = [n for n, dup in zip(scenario.noptima, dup_mask) if not dup]
                if scenario.noptimaTensors is not None:
                    scenario.noptimaTensors = [n for n, dup in zip(scenario.noptimaTensors, dup_mask) if not dup]


if __name__ == "__main__":
    RUN_MODE = "results/firmeur_1y_7pc_p_20261215_203616"
    SCENARIOS = ("7percent",)

    # Composable MHMGA point-selection flags (arbitrary combinations supported)
    INCLUDE_OPTIMUM = True
    INCLUDE_NOPTIMA = True     # Pareto knee points for extrema niches (mga-noptima.csv)
    INCLUDE_EXTREMA = True    # Strict extrema points for extrema niches (mga-extrema.csv)
    INCLUDE_DIVERSITY = True   # Diversity niche points (mga-noptima.csv)

    # Configure mga4all export parameters:
    # - group_by: "subtech" (solar_pv, wind_onshore, wind_offshore, bioenergy, battery, phes, ...),
    #             "unit_type" (pv_fixed, pv_track, onsw, offw, bess2h, bess4h, ...), or "asset"
    # - units: "MW" (capacities in MW, interval flows in MWh) or "GW" (capacities in GW, interval flows in GWh)
    # - year: "last" (final year of horizon), "first", specific integer year (e.g. 2016), or "all"
    # - merge_parallel_lines: False (keep parallel transmission lines separate) or True (merge per node pair)
    export_config = MGA4AllConfig(
        group_by="unit_type",
        units="MW",
        year="all",
        merge_parallel_lines=False,
    )

    start_time = time.time()
    model = Model(model_location=RUN_MODE)
    print(f"Model build time: {time.time() - start_time:.4f} seconds")

    for name in SCENARIOS:
        scenario = model.scenarios[name]
        scenario.load_datafiles()

        # Select alternatives to evaluate and export (None = all points selected by flags above)
        indices = None
        # indices = list(range(7)) if scenario.config.type.startswith("mhmga") else None
        load_and_evaluate_solutions(
            scenario,
            RUN_MODE,
            mhmga_indices=indices,
            include_optimum=INCLUDE_OPTIMUM,
            include_noptima=INCLUDE_NOPTIMA,
            include_extrema=INCLUDE_EXTREMA,
            include_diversity=INCLUDE_DIVERSITY,
        )

        t0 = time.time()
        output_dir = os.path.join(scenario.solution_dir, "mga4all")
        written_files = export_to_mga4all(
            scenario,
            output_dir=output_dir,
            config=export_config,
        )
        print(f"Exported {len(written_files)} mga4all files to '{output_dir}' in {time.time() - t0:.2f}s:")
        for label, fpath in written_files.items():
            print(f"  - {label}: {fpath}")
