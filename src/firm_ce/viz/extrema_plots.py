# type: ignore
import math
import os
from typing import Dict, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from firm_ce.common.typing import npfloat
from firm_ce.system.taxonomy import TechTaxonomy
from firm_ce.viz.style import PlotStyle, get_color

# Default mapping from 10-component MGA tech_group energy-space dim_k (AGG_TECH_GROUP)
# to (TechTaxonomy column, display label, color key).
# dim_k = 8 (curtailment) has no built-capacity counterpart (mapped to None).
ENERGY_DIM_TO_CAPACITY: Dict[int, Tuple[Optional[str], str, str]] = {
    0: ("solar", "Solar PV", "solar"),
    1: ("offw", "Offshore Wind", "offw"),
    2: ("onsw", "Onshore Wind", "onsw"),
    3: ("nuke_all", "Nuclear", "nuke_all"),
    4: ("bio", "Bioenergy", "bio"),
    5: ("ocgt", "Fossil Gas", "ocgt"),
    6: ("phes", "PHES", "phes"),
    7: ("bess", "Battery", "bess"),
    8: (None, "Curtailment", "Curtailment"),
    9: ("trans", "Transmission", "trans"),
}

# Mapping from 14-component MGA unit_type energy-space dim_k (AGG_UNIT_TYPE)
ENERGY_UNIT_TYPE_DIM_TO_CAPACITY: Dict[int, Tuple[Optional[str], str, str]] = {
    0: ("pv_fixed", "Fixed Solar PV", "pv_fixed"),
    1: ("pv_track", "Tracking Solar PV", "pv_track"),
    2: ("offw", "Offshore Wind", "offw"),
    3: ("onsw", "Onshore Wind", "onsw"),
    4: ("nuclear", "Nuclear", "nuclear"),
    5: ("nuclear_lte", "Nuclear (LTE)", "nuclear_lte"),
    6: ("biomass", "Biomass", "biomass"),
    7: ("biogas", "Biogas", "biogas"),
    8: ("ocgt", "Fossil Gas", "ocgt"),
    9: ("phes", "PHES", "phes"),
    10: ("bess4h", "BESS 4h", "bess4h"),
    11: ("bess2h", "BESS 2h", "bess2h"),
    12: (None, "Curtailment", "Curtailment"),
    13: ("trans", "Transmission", "trans"),
}

_CAPACITY_GROUP_TO_TAXONOMY: Dict[str, Tuple[str, str, str]] = {
    "pv": ("solar", "Solar PV", "solar"),
    "pv_fixed": ("pv_fixed", "Fixed Solar PV", "pv_fixed"),
    "pv_track": ("pv_track", "Tracking Solar PV", "pv_track"),
    "offw": ("offw", "Offshore Wind", "offw"),
    "onsw": ("onsw", "Onshore Wind", "onsw"),
    "nuke": ("nuke_all", "Nuclear", "nuke_all"),
    "nuclear": ("nuclear", "Nuclear", "nuclear"),
    "nuclear_lte": ("nuclear_lte", "Nuclear (LTE)", "nuclear_lte"),
    "bioe": ("bio", "Bioenergy", "bio"),
    "biomass": ("biomass", "Biomass", "biomass"),
    "biogas": ("biogas", "Biogas", "biogas"),
    "ocgt": ("ocgt", "Fossil Gas", "ocgt"),
    "phes": ("phes", "PHES", "phes"),
    "phes_power": ("phes", "PHES (Power)", "phes"),
    "phes_energy": ("phes_e", "PHES (Energy)", "phes_e"),
    "bess": ("bess", "Battery", "bess"),
    "bess_power": ("bess", "Battery", "bess"),
    "bess_energy": ("bess_e", "Battery (Energy)", "bess_e"),
    "bess2h_power": ("bess2h", "BESS 2h", "bess2h"),
    "bess4h_power": ("bess4h", "BESS 4h", "bess4h"),
    "curtail": (None, "Curtailment", "Curtailment"),
    "transmission": ("trans", "Transmission", "trans"),
    "ac_ohl_transmission": ("ac_ohl_transmission", "AC OHL", "AC OHL"),
    "ac_ohl_mountain_transmission": ("ac_ohl_mountain_transmission", "AC OHL (Mtn)", "AC OHL (Mountain)"),
    "dc_subsea_transmission": ("dc_subsea_transmission", "DC Subsea", "DC Subsea"),
    "dc_underground_transmission": ("dc_underground_transmission", "DC Underground", "DC Underground"),
}


def _load_latest_csv(mga_dir: str, final_names: tuple[str, ...], history_names: tuple[str, ...] = ()) -> pd.DataFrame | None:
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


def _resolve_dim_map(
    scenario,
    dim_map: Optional[Dict[int, Tuple[Optional[str], str, str]]] = None,
) -> Dict[int, Tuple[Optional[str], str, str]]:
    if dim_map is not None:
        return dict(dim_map)

    basis = str(getattr(scenario.config, "mga_space_basis", "energy")).lower()
    agg = str(getattr(scenario.config, "mga_space_agg", "unit_type")).lower().replace("-", "_")

    if basis == "energy" and agg == "tech_group":
        from firm_ce.optimisation.directions import get_tensor_energy_tech_group_names

        tg_names = get_tensor_energy_tech_group_names(getattr(scenario, "fleet", None))
        resolved_tg: Dict[int, Tuple[Optional[str], str, str]] = {}
        for k, tg in enumerate(tg_names):
            if tg in _CAPACITY_GROUP_TO_TAXONOMY:
                resolved_tg[k] = _CAPACITY_GROUP_TO_TAXONOMY[tg]
            else:
                resolved_tg[k] = (tg, tg.replace("_", " ").title(), tg)
        return resolved_tg

    if basis == "energy" and agg == "unit_type":
        return dict(ENERGY_UNIT_TYPE_DIM_TO_CAPACITY)

    if basis == "capacity" and agg in ("unit_type", "tech_group"):
        groups = getattr(scenario, "projection_groups", None)
        if groups is None:
            scenario.build_capacity_space_scaler()
            groups = getattr(scenario, "projection_groups", {})
        resolved: Dict[int, Tuple[Optional[str], str, str]] = {}
        for k, group_key in enumerate(groups.keys()):
            if group_key in _CAPACITY_GROUP_TO_TAXONOMY:
                resolved[k] = _CAPACITY_GROUP_TO_TAXONOMY[group_key]
            else:
                resolved[k] = (group_key, group_key.replace("_", " ").title(), group_key)
        return resolved

    return dict(ENERGY_DIM_TO_CAPACITY)


def extract_extrema_summary(
    scenario,
    *,
    dims: Optional[Sequence[int | str]] = None,
    space: Literal["abs", "rel"] = "abs",
    include_existing: bool = True,
    dim_map: Optional[Dict[int, Tuple[Optional[str], str, str]]] = None,
) -> pd.DataFrame:
    """
    Loads MHMGA extrema (`mga-extrema.csv`), Pareto knee points & optimum (`mga-noptima.csv`),
    and niche metadata (`mga-niche_metadata.csv`), projects each decision vector `x` to its
    corresponding aggregate capacity variable via `TechTaxonomy`, and returns a tidy summary
    DataFrame with one row per mapped extrema dimension.
    """
    if not getattr(scenario, "data_status", False):
        scenario.load_datafiles()

    mga_dir = os.path.join(scenario.solution_dir, "mga_logs")
    ndim = len(scenario.lower_bounds)

    nopt_df = _load_latest_csv(
        mga_dir,
        final_names=("mga-noptima.csv",),
        history_names=("mga-noptima_history.csv", "mga-evolution.csv"),
    )
    ext_df = _load_latest_csv(
        mga_dir,
        final_names=("mga-extrema.csv",),
        history_names=("mga-extrema_history.csv",),
    )

    if nopt_df is None or len(nopt_df) == 0:
        raise FileNotFoundError(f"Could not find 'mga-noptima.csv' (or history fallback) in '{mga_dir}'.")
    if ext_df is None or len(ext_df) == 0:
        raise FileNotFoundError(f"Could not find 'mga-extrema.csv' (or history fallback) in '{mga_dir}'.")

    taxonomy = TechTaxonomy(scenario)
    param_mode: Literal["rel", "abs"] = "rel" if scenario.config.parameterisation == "relative" else "abs"
    resolved_map = _resolve_dim_map(scenario, dim_map)

    # Project all noptima and extrema rows in one vectorized pass each
    nopt_xs = nopt_df.iloc[:, -ndim:].to_numpy(dtype=npfloat)
    nopt_proj = taxonomy.project(
        nopt_xs,
        input_space=param_mode,
        output_space=space,
        include_existing=include_existing,
    )
    nopt_proj["niche_id"] = nopt_df["niche_id"].astype(str).to_numpy()
    nopt_proj["objective"] = nopt_df["objective"].astype(float).to_numpy()

    ext_xs = ext_df.iloc[:, -ndim:].to_numpy(dtype=npfloat)
    ext_proj = taxonomy.project(
        ext_xs,
        input_space=param_mode,
        output_space=space,
        include_existing=include_existing,
    )
    ext_proj["niche_id"] = ext_df["niche_id"].astype(str).to_numpy()
    ext_proj["dim_k"] = ext_df["dim_k"].astype(int).to_numpy()
    ext_proj["is_min"] = ext_df["is_min"].astype(int).to_numpy()
    ext_proj["objective"] = ext_df["objective"].astype(float).to_numpy()

    opt_rows = nopt_proj[nopt_proj["niche_id"] == "optimum"]
    if len(opt_rows) == 0:
        opt_row = nopt_proj.iloc[0]
    else:
        opt_row = opt_rows.iloc[0]
    opt_obj = float(opt_row["objective"])

    nopt_by_id = {str(r["niche_id"]): r for _, r in nopt_proj.iterrows()}

    # Build (dim_k, is_min) -> row lookup from extrema table
    ext_lookup: Dict[Tuple[int, int], pd.Series] = {}
    for _, r in ext_proj.iterrows():
        ext_lookup[(int(r["dim_k"]), int(r["is_min"]))] = r

    present_dims = sorted(ext_proj["dim_k"].unique().tolist())

    dim_filter_ints = None
    dim_filter_strs = None
    if dims is not None:
        dim_filter_ints = {d for d in dims if isinstance(d, (int, np.integer))}
        dim_filter_strs = {str(d).lower() for d in dims if isinstance(d, str)}

    records = []
    skipped_dims: list[Tuple[int, str]] = []

    for dim_k in present_dims:
        cap_col, label, color_key = resolved_map.get(dim_k, (None, f"dim_{dim_k}", f"dim_{dim_k}"))
        if cap_col is None or cap_col not in nopt_proj.columns:
            skipped_dims.append((dim_k, label))
            continue

        if dims is not None:
            match_int = dim_k in dim_filter_ints
            match_str = (cap_col.lower() in dim_filter_strs) or (label.lower() in dim_filter_strs)
            if not (match_int or match_str):
                continue

        min_ext_row = ext_lookup.get((dim_k, 1))
        max_ext_row = ext_lookup.get((dim_k, 0))

        min_knee_row = nopt_by_id.get(str(min_ext_row["niche_id"])) if min_ext_row is not None else None
        max_knee_row = nopt_by_id.get(str(max_ext_row["niche_id"])) if max_ext_row is not None else None

        def _cap(row: pd.Series | None) -> float:
            return float(row[cap_col]) if row is not None and np.isfinite(row[cap_col]) else np.nan

        def _obj(row: pd.Series | None) -> float:
            return float(row["objective"]) if row is not None and np.isfinite(row["objective"]) else np.nan

        def _pct(obj_val: float) -> float:
            if not np.isfinite(obj_val) or not np.isfinite(opt_obj) or opt_obj <= 0.0:
                return np.nan
            return (obj_val / opt_obj - 1.0) * 100.0

        min_ext_obj = _obj(min_ext_row)
        max_ext_obj = _obj(max_ext_row)
        min_knee_obj = _obj(min_knee_row)
        max_knee_obj = _obj(max_knee_row)

        records.append(
            {
                "dim_k": dim_k,
                "capacity_col": cap_col,
                "label": label,
                "color_key": color_key,
                "opt_cap": float(opt_row[cap_col]),
                "opt_obj": opt_obj,
                "min_ext_cap": _cap(min_ext_row),
                "max_ext_cap": _cap(max_ext_row),
                "min_knee_cap": _cap(min_knee_row),
                "max_knee_cap": _cap(max_knee_row),
                "min_ext_obj": min_ext_obj,
                "max_ext_obj": max_ext_obj,
                "min_knee_obj": min_knee_obj,
                "max_knee_obj": max_knee_obj,
                "min_ext_obj_pct": _pct(min_ext_obj),
                "max_ext_obj_pct": _pct(max_ext_obj),
                "min_knee_obj_pct": _pct(min_knee_obj),
                "max_knee_obj_pct": _pct(max_knee_obj),
            }
        )

    df = pd.DataFrame.from_records(records)
    df.attrs["skipped_dims"] = skipped_dims
    return df


def plot_extrema_ranges(
    scenario,
    *,
    dims: Optional[Sequence[int | str]] = None,
    space: Literal["abs", "rel"] = "abs",
    include_existing: bool = True,
    show_cost: bool = False,
    cost_mode: Literal["pct", "abs"] = "pct",
    dim_map: Optional[Dict[int, Tuple[Optional[str], str, str]]] = None,
    style: Optional[PlotStyle] = None,
    figsize: Optional[Tuple[float, float]] = None,
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes, Optional[plt.Axes]]:
    """
    Plots floating min–max capacity range bars for each aggregate capacity variable
    corresponding to the MGA extrema energy dimensions:
      - Bar span: capacity at the strict min-energy extremum to strict max-energy extremum
      - Star (`*`): base-case optimum capacity
      - Triangles (`v` / `^`): min-side and max-side Pareto knee capacities
      - Optional secondary right y-axis (`show_cost=True`): cost (`cost_mode='pct'` for
        % increase above optimum, or `'abs'` for LCOE in $/MWh) of the min/max extrema
        and Pareto knee points, with a dashed reference line for the optimum.
    """
    plot_style = style or PlotStyle()
    summary_df = extract_extrema_summary(
        scenario,
        dims=dims,
        space=space,
        include_existing=include_existing,
        dim_map=dim_map,
    )
    if summary_df.empty:
        raise ValueError("No capacity-mapped extrema dimensions found to plot.")

    n_bars = len(summary_df)
    x = np.arange(n_bars, dtype=float)
    bar_width = 0.42 if show_cost else 0.52

    with plt.rc_context(plot_style.to_rc()):
        if ax is None:
            default_w = max(8.5, 1.05 * n_bars + (2.5 if show_cost else 1.5))
            fig, ax_cap = plt.subplots(figsize=figsize or (default_w, 5.5), dpi=plot_style.dpi)
        else:
            ax_cap = ax
            fig = ax_cap.figure

        for i, row in summary_df.iterrows():
            xi = x[i]
            color = get_color(row["color_key"])
            opt_c = row["opt_cap"]
            lo_ext = row["min_ext_cap"]
            hi_ext = row["max_ext_cap"]
            lo_knee = row["min_knee_cap"]
            hi_knee = row["max_knee_cap"]

            finite_ext = [v for v in (lo_ext, hi_ext) if np.isfinite(v)]
            if len(finite_ext) == 2:
                bar_bot, bar_top = min(finite_ext), max(finite_ext)
            elif len(finite_ext) == 1:
                bar_bot, bar_top = min(finite_ext[0], opt_c), max(finite_ext[0], opt_c)
            else:
                bar_bot, bar_top = opt_c, opt_c

            bar_h = max(bar_top - bar_bot, 0.0)
            ax_cap.bar(
                xi,
                bar_h,
                width=bar_width,
                bottom=bar_bot,
                color=color,
                alpha=0.55,
                edgecolor="black",
                linewidth=0.8,
                zorder=3,
            )

            # Draw subtle vertical whisker if opt or knee sits outside the energy-extrema capacity bar
            all_pts = [v for v in (opt_c, lo_knee, hi_knee) if np.isfinite(v)]
            if all_pts:
                pt_min, pt_max = min(all_pts), max(all_pts)
                if pt_min < bar_bot:
                    ax_cap.plot([xi, xi], [pt_min, bar_bot], color="black", ls=":", lw=1.0, zorder=4)
                if pt_max > bar_top:
                    ax_cap.plot([xi, xi], [bar_top, pt_max], color="black", ls=":", lw=1.0, zorder=4)

            if np.isfinite(lo_knee):
                ax_cap.scatter(
                    xi,
                    lo_knee,
                    marker="v",
                    s=58,
                    color="#1F2937",
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=6,
                )
            if np.isfinite(hi_knee):
                ax_cap.scatter(
                    xi,
                    hi_knee,
                    marker="^",
                    s=58,
                    color="#1F2937",
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=6,
                )
            if np.isfinite(opt_c):
                ax_cap.scatter(
                    xi,
                    opt_c,
                    marker="*",
                    s=190,
                    color="#FACC15",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=7,
                )

        ax_cap.set_xticks(x)
        ax_cap.set_xticklabels(summary_df["label"], rotation=25, ha="right")
        if space == "abs":
            y_lbl = "Installed Capacity (GW)" if include_existing else "New-Build Capacity (GW)"
        else:
            y_lbl = (
                "Installed Capacity (× System Mean Demand)"
                if include_existing
                else "New-Build Capacity (× System Mean Demand)"
            )
        ax_cap.set_ylabel(y_lbl)
        ax_cap.set_ylim(bottom=0.0)
        ax_cap.set_xlim(-0.6, n_bars - 0.4)
        ax_cap.grid(True, axis="y", linestyle="--", alpha=0.3, zorder=0)
        ax_cap.set_axisbelow(True)
        ax_cap.spines["top"].set_visible(False)

        legend_handles = [
            Patch(facecolor="#9CA3AF", alpha=0.55, edgecolor="black", linewidth=0.8, label="Min–Max Extrema Range"),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="#FACC15",
                markeredgecolor="black",
                markersize=11,
                label="Optimum",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="#1F2937",
                markeredgecolor="white",
                markersize=8,
                label="Max Pareto Knee",
            ),
            Line2D(
                [0],
                [0],
                marker="v",
                color="none",
                markerfacecolor="#1F2937",
                markeredgecolor="white",
                markersize=8,
                label="Min Pareto Knee",
            ),
        ]

        ax_cost: Optional[plt.Axes] = None
        if show_cost:
            ax_cost = ax_cap.twinx()
            ax_cost.spines["top"].set_visible(False)
            cost_color = "#DC2626"
            dx = 0.28

            if cost_mode == "pct":
                c_lo_ext_col, c_hi_ext_col = "min_ext_obj_pct", "max_ext_obj_pct"
                c_lo_knee_col, c_hi_knee_col = "min_knee_obj_pct", "max_knee_obj_pct"
                opt_ref = 0.0
                cost_ylabel = "Cost Above Optimum (%)"
            elif cost_mode == "abs":
                c_lo_ext_col, c_hi_ext_col = "min_ext_obj", "max_ext_obj"
                c_lo_knee_col, c_hi_knee_col = "min_knee_obj", "max_knee_obj"
                opt_ref = float(summary_df["opt_obj"].iloc[0])
                cost_ylabel = "System LCOE ($/MWh)"
            else:
                raise ValueError(f"Unknown cost_mode '{cost_mode}'. Expected 'pct' or 'abs'.")

            ax_cost.axhline(opt_ref, color=cost_color, linestyle="--", linewidth=0.9, alpha=0.6, zorder=2)

            for i, row in summary_df.iterrows():
                xi = x[i]
                for side_dx, ext_col, knee_col, mkr in (
                    (-dx, c_lo_ext_col, c_lo_knee_col, "v"),
                    (+dx, c_hi_ext_col, c_hi_knee_col, "^"),
                ):
                    c_ext = row[ext_col]
                    c_knee = row[knee_col]
                    if np.isfinite(c_ext) and np.isfinite(c_knee):
                        ax_cost.plot(
                            [xi + side_dx, xi + side_dx],
                            [c_knee, c_ext],
                            color=cost_color,
                            lw=1.0,
                            alpha=0.55,
                            zorder=4,
                        )
                    if np.isfinite(c_ext):
                        ax_cost.scatter(
                            xi + side_dx,
                            c_ext,
                            marker=mkr,
                            s=42,
                            facecolors="white",
                            edgecolors=cost_color,
                            linewidths=1.2,
                            zorder=5,
                        )
                    if np.isfinite(c_knee):
                        ax_cost.scatter(
                            xi + side_dx,
                            c_knee,
                            marker=mkr,
                            s=42,
                            facecolors=cost_color,
                            edgecolors=cost_color,
                            linewidths=0.8,
                            zorder=6,
                        )

            ax_cost.set_ylabel(cost_ylabel, color=cost_color)
            ax_cost.tick_params(axis="y", colors=cost_color)
            ax_cost.spines["right"].set_color(cost_color)
            ax_cost.set_ylim(bottom=0.0)

            legend_handles.extend(
                [
                    Line2D(
                        [0],
                        [0],
                        marker="^",
                        color="none",
                        markerfacecolor="white",
                        markeredgecolor=cost_color,
                        markeredgewidth=1.2,
                        markersize=7,
                        label="Extremum Cost (Min v / Max ^)",
                    ),
                    Line2D(
                        [0],
                        [0],
                        marker="^",
                        color="none",
                        markerfacecolor=cost_color,
                        markeredgecolor=cost_color,
                        markersize=7,
                        label="Knee Cost (Min v / Max ^)",
                    ),
                    Line2D(
                        [0],
                        [0],
                        color=cost_color,
                        linestyle="--",
                        linewidth=0.9,
                        label="Optimum Cost Ref",
                    ),
                ]
            )
        else:
            ax_cap.spines["right"].set_visible(False)

        ax_cap.set_title(f"MGA Capacity Extrema, Pareto Knees & Optimum ({scenario.name})")
        ax_cap.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(1.12 if show_cost else 1.02, 0.5),
            frameon=False,
        )

        if save_path:
            fig.savefig(save_path, dpi=plot_style.dpi, bbox_inches="tight")

        return fig, ax_cap, ax_cost


_DEFAULT_TRADEOFF_COMPONENTS: Tuple[str, ...] = (
    "solar",
    "onsw",
    "offw",
    "nuke_all",
    "bio",
    "ocgt",
    "phes",
    "bess",
    "trans",
)

_COMPONENT_LABELS: Dict[str, str] = {
    "solar": "Solar PV",
    "onsw": "Onshore Wind",
    "offw": "Offshore Wind",
    "nuke_all": "Nuclear",
    "bio": "Bioenergy",
    "ocgt": "Fossil Gas",
    "phes": "PHES",
    "bess": "Battery",
    "trans": "Transmission",
}


def load_pareto_fronts(
    scenario,
    *,
    dim_map: Optional[Dict[int, Tuple[Optional[str], str, str]]] = None,
) -> pd.DataFrame:
    """
    Loads `mga_logs/mga-pareto_fronts.csv` and attaches `capacity_col`, `label`, `color_key`,
    and `cost_pct` (% above the minimum objective on the fronts).
    """
    mga_dir = os.path.join(scenario.solution_dir, "mga_logs")
    pf_path = os.path.join(mga_dir, "mga-pareto_fronts.csv")
    if not os.path.exists(pf_path) or os.path.getsize(pf_path) == 0:
        raise FileNotFoundError(f"Could not find 'mga-pareto_fronts.csv' in '{mga_dir}'.")

    df = pd.read_csv(pf_path)
    if df.empty:
        raise ValueError(f"'{pf_path}' contains 0 rows.")

    resolved_map = _resolve_dim_map(scenario, dim_map)
    df["dim_k"] = df["dim_k"].astype(int)
    df["is_min"] = df["is_min"].astype(int)
    df["is_extremum"] = df["is_extremum"].astype(int)
    df["is_knee"] = df["is_knee"].astype(int)
    df["extremum_val"] = df["extremum_val"].astype(float)
    df["objective"] = df["objective"].astype(float)

    opt_obj = float(df["objective"].min())
    df["cost_pct"] = ((df["objective"] / opt_obj) - 1.0) * 100.0 if opt_obj > 0.0 else 0.0

    df["capacity_col"] = df["dim_k"].map(lambda k: resolved_map.get(int(k), (None, f"dim_{k}", f"dim_{k}"))[0])
    df["label"] = df["dim_k"].map(lambda k: resolved_map.get(int(k), (None, f"dim_{k}", f"dim_{k}"))[1])
    df["color_key"] = df["dim_k"].map(lambda k: resolved_map.get(int(k), (None, f"dim_{k}", f"dim_{k}"))[2])
    df.attrs["opt_obj"] = opt_obj
    return df


def _scale_pareto_x(
    vals: np.ndarray,
    scenario,
    x_mode: Literal["native", "pct_demand", "twh"],
) -> Tuple[np.ndarray, str]:
    basis = str(getattr(scenario.config, "mga_space_basis", "energy")).lower()
    if x_mode == "native":
        lbl = "Energy Share (× Demand)" if basis == "energy" else "Scaled Capacity"
        return vals, lbl
    if x_mode == "pct_demand":
        return vals * 100.0, "Energy Share (% of Demand)"
    if x_mode == "twh":
        demand_twh = float(getattr(scenario.static, "mean_annual_demand_mwh", 0.0)) / 1e6
        if demand_twh <= 0.0:
            raise ValueError("Cannot convert to TWh/yr: scenario.static.mean_annual_demand_mwh is not positive.")
        return vals * demand_twh, "Annual Energy (TWh/yr)"
    raise ValueError(f"Unknown x_mode '{x_mode}'. Expected 'native', 'pct_demand', or 'twh'.")


def _prepare_combined_front(sub_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combines `is_min=1` and `is_min=0` Pareto front rows for a single `dim_k` into a
    single x-sorted U-shaped curve, merging the duplicate optimum junction point while
    preserving extremum/knee flags.
    """
    ordered = sub_df.sort_values(["extremum_val", "objective"]).reset_index(drop=True)
    if len(ordered) <= 1:
        return ordered

    keep_indices = [0]
    for idx in range(1, len(ordered)):
        prev_idx = keep_indices[-1]
        same_x = np.isclose(ordered.at[idx, "extremum_val"], ordered.at[prev_idx, "extremum_val"], rtol=1e-6, atol=1e-9)
        same_y = np.isclose(ordered.at[idx, "objective"], ordered.at[prev_idx, "objective"], rtol=1e-6, atol=1e-9)
        if same_x and same_y:
            # Prefer keeping whichever row carries a knee/extremum flag if one does
            if (ordered.at[idx, "is_knee"] or ordered.at[idx, "is_extremum"]) and not (
                ordered.at[prev_idx, "is_knee"] or ordered.at[prev_idx, "is_extremum"]
            ):
                keep_indices[-1] = idx
            continue
        keep_indices.append(idx)

    return ordered.iloc[keep_indices].reset_index(drop=True)


def _draw_single_front_panel(
    ax: plt.Axes,
    sub_df: pd.DataFrame,
    scenario,
    *,
    cost_mode: Literal["pct", "abs"],
    x_mode: Literal["native", "pct_demand", "twh"],
    cost_guides: Optional[Sequence[float]] = None,
    show_markers: bool = True,
) -> Tuple[str, str, Dict[str, float]]:
    combined = _prepare_combined_front(sub_df)
    y_col = "cost_pct" if cost_mode == "pct" else "objective"
    y_lbl = "Cost Above Optimum (%)" if cost_mode == "pct" else "System LCOE ($/MWh)"

    x_vals, x_lbl = _scale_pareto_x(combined["extremum_val"].to_numpy(dtype=float), scenario, x_mode)
    y_vals = combined[y_col].to_numpy(dtype=float)

    color = get_color(str(combined["color_key"].iloc[0]))
    label = str(combined["label"].iloc[0])

    ax.plot(x_vals, y_vals, color=color, lw=2.0, zorder=4)
    ax.scatter(x_vals, y_vals, color=color, s=16, alpha=0.7, zorder=4)
    ax.fill_between(x_vals, 0.0, y_vals, color=color, alpha=0.08, zorder=1)

    if cost_guides and cost_mode == "pct":
        for g in cost_guides:
            ax.axhline(float(g), color="0.65", ls=":", lw=0.8, zorder=2)

    key_xs: Dict[str, float] = {}
    opt_idx = int(np.argmin(y_vals))
    key_xs["opt"] = float(x_vals[opt_idx])

    if show_markers:
        # Use un-deduplicated sub_df so min/max knee/extremum flags are never lost
        for is_min_val, mkr, side_key in ((1, "v", "min"), (0, "^", "max")):
            side_df = sub_df[sub_df["is_min"] == is_min_val]
            ext_rows = side_df[side_df["is_extremum"] == 1]
            knee_rows = side_df[side_df["is_knee"] == 1]

            if len(ext_rows) > 0:
                ex_x, _ = _scale_pareto_x(ext_rows["extremum_val"].to_numpy(dtype=float), scenario, x_mode)
                ex_y = ext_rows[y_col].to_numpy(dtype=float)
                key_xs[f"{side_key}_ext"] = float(ex_x[0])
                ax.scatter(
                    ex_x,
                    ex_y,
                    marker=mkr,
                    s=60,
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.5,
                    zorder=6,
                )

            if len(knee_rows) > 0:
                kn_x, _ = _scale_pareto_x(knee_rows["extremum_val"].to_numpy(dtype=float), scenario, x_mode)
                kn_y = knee_rows[y_col].to_numpy(dtype=float)
                key_xs[f"{side_key}_knee"] = float(kn_x[0])
                ax.scatter(
                    kn_x,
                    kn_y,
                    marker=mkr,
                    s=60,
                    color="#1F2937",
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=7,
                )

        ax.scatter(
            x_vals[opt_idx],
            y_vals[opt_idx],
            marker="*",
            s=170,
            color="#FACC15",
            edgecolors="black",
            linewidths=0.8,
            zorder=8,
        )

    ax.set_xlim(left=0.0)
    ax.set_title(label)
    ax.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return x_lbl, y_lbl, key_xs


def plot_pareto_fronts(
    scenario,
    *,
    dims: Optional[Sequence[int | str]] = None,
    cost_mode: Literal["pct", "abs"] = "pct",
    x_mode: Literal["native", "pct_demand", "twh"] = "native",
    cost_guides: Optional[Sequence[float]] = (5.0, 10.0),
    grid: Optional[Tuple[int, int]] = None,
    dim_map: Optional[Dict[int, Tuple[Optional[str], str, str]]] = None,
    style: Optional[PlotStyle] = None,
    figsize: Optional[Tuple[float, float]] = None,
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plots a small-multiples facet grid of 0th Pareto fronts (one U-shaped min+max bowl
    per extrema dimension `dim_k`) from `mga_logs/mga-pareto_fronts.csv`.
    """
    plot_style = style or PlotStyle()
    df = load_pareto_fronts(scenario, dim_map=dim_map)

    present_dims = sorted(df["dim_k"].unique().tolist())
    if dims is not None:
        dim_ints = {d for d in dims if isinstance(d, (int, np.integer))}
        dim_strs = {str(d).lower() for d in dims if isinstance(d, str)}
        selected_dims = []
        for k in present_dims:
            sub = df[df["dim_k"] == k]
            cap_col = str(sub["capacity_col"].iloc[0] or "").lower()
            lbl = str(sub["label"].iloc[0]).lower()
            if k in dim_ints or cap_col in dim_strs or lbl in dim_strs:
                selected_dims.append(k)
    else:
        selected_dims = present_dims

    if not selected_dims:
        raise ValueError("No matching Pareto front dimensions found to plot.")

    n_dims = len(selected_dims)
    if grid is None:
        ncols = min(n_dims, 5)
        nrows = math.ceil(n_dims / ncols)
        grid = (nrows, ncols)
    else:
        nrows, ncols = grid

    with plt.rc_context(plot_style.to_rc()):
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=figsize or (3.8 * ncols, 3.6 * nrows + 0.6),
            dpi=plot_style.dpi,
            sharey=True,
            squeeze=False,
        )
        axes_flat = axes.flatten()

        x_lbl, y_lbl = "", ""
        for idx, k in enumerate(selected_dims):
            sub_df = df[df["dim_k"] == k]
            x_lbl, y_lbl, _ = _draw_single_front_panel(
                axes_flat[idx],
                sub_df,
                scenario,
                cost_mode=cost_mode,
                x_mode=x_mode,
                cost_guides=cost_guides,
            )

        for idx in range(n_dims, len(axes_flat)):
            axes_flat[idx].set_visible(False)

        # Finalize shared y-axis origin AFTER all panels are plotted so sharey does not clip
        axes_flat[0].set_ylim(bottom=0.0)

        for r in range(nrows):
            if r * ncols < n_dims:
                axes[r, 0].set_ylabel(y_lbl)
        for c in range(ncols):
            # Place x-label on the bottom-most visible panel in each column
            for r in range(nrows - 1, -1, -1):
                if r * ncols + c < n_dims:
                    axes[r, c].set_xlabel(x_lbl)
                    break

        legend_handles = [
            Line2D([0], [0], color="#4B5563", lw=2.0, label="Pareto Front (Min & Max)"),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="#FACC15",
                markeredgecolor="black",
                markersize=11,
                label="Optimum",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="#1F2937",
                markeredgecolor="white",
                markersize=8,
                label="Pareto Knee (Min v / Max ^)",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#4B5563",
                markeredgewidth=1.4,
                markersize=8,
                label="Strict Extremum (Min v / Max ^)",
            ),
        ]
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=len(legend_handles),
            frameon=False,
        )
        fig.suptitle(
            f"MGA 0th Pareto Fronts ({scenario.name})",
            fontsize=plot_style.large_fontsize,
            y=1.03,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

        if save_path:
            fig.savefig(save_path, dpi=plot_style.dpi, bbox_inches="tight")

        return fig, axes


def plot_pareto_tradeoff(
    scenario,
    dim: int | str,
    *,
    components: Optional[Sequence[str]] = None,
    cost_mode: Literal["pct", "abs"] = "pct",
    x_mode: Literal["native", "pct_demand", "twh"] = "native",
    space: Literal["abs", "rel"] = "abs",
    include_existing: bool = True,
    cost_guides: Optional[Sequence[float]] = (5.0, 10.0),
    dim_map: Optional[Dict[int, Tuple[Optional[str], str, str]]] = None,
    style: Optional[PlotStyle] = None,
    figsize: Tuple[float, float] = (10.5, 7.2),
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """
    Two-panel deep dive for a single MGA Pareto front dimension `dim` (int `dim_k`,
    taxonomy key like `'nuke_all'`, or display label like `'Nuclear'`):
      - Top panel: U-shaped 0th Pareto front (Cost vs. `dim` energy) with optimum star,
        min/max Pareto knees, and min/max strict extrema.
      - Bottom panel (shared x-axis): Stacked capacity mix along the Pareto front,
        projected directly from the `x_0..x_{d-1}` vectors in `mga-pareto_fronts.csv`
        via `TechTaxonomy` (zero re-simulation), showing what replaces `dim`.
    """
    if not getattr(scenario, "data_status", False):
        scenario.load_datafiles()

    plot_style = style or PlotStyle()
    df = load_pareto_fronts(scenario, dim_map=dim_map)

    target_k: Optional[int] = None
    if isinstance(dim, (int, np.integer)):
        if int(dim) in set(df["dim_k"].unique()):
            target_k = int(dim)
    else:
        q = str(dim).strip().lower()
        for k in sorted(df["dim_k"].unique()):
            sub = df[df["dim_k"] == k]
            cap_col = str(sub["capacity_col"].iloc[0] or "").lower()
            lbl = str(sub["label"].iloc[0]).lower()
            if q == cap_col or q == lbl or q == f"dim_{k}":
                target_k = int(k)
                break

    if target_k is None:
        avail = [
            f"{k} ({df[df['dim_k'] == k]['capacity_col'].iloc[0] or df[df['dim_k'] == k]['label'].iloc[0]})"
            for k in sorted(df["dim_k"].unique())
        ]
        raise ValueError(f"Dimension '{dim}' not found in mga-pareto_fronts.csv. Available: {avail}")

    sub_df = df[df["dim_k"] == target_k].copy()
    combined = _prepare_combined_front(sub_df)
    ndim = len(scenario.lower_bounds)

    # Project decision vectors along the Pareto front to capacity components
    x_cols = [c for c in combined.columns if c.startswith("x_")]
    if len(x_cols) != ndim:
        x_matrix = combined.iloc[:, -ndim:].to_numpy(dtype=npfloat)
    else:
        x_matrix = combined[x_cols].to_numpy(dtype=npfloat)

    taxonomy = TechTaxonomy(scenario)
    param_mode: Literal["rel", "abs"] = "rel" if scenario.config.parameterisation == "relative" else "abs"
    proj = taxonomy.project(
        x_matrix,
        input_space=param_mode,
        output_space=space,
        include_existing=include_existing,
    )

    comp_list = list(components) if components is not None else list(_DEFAULT_TRADEOFF_COMPONENTS)
    active_comps = [c for c in comp_list if c in proj.columns and float(proj[c].max()) > 1e-3]
    if not active_comps:
        raise ValueError("No active capacity components found for stacked tradeoff panel.")

    # Place the focus technology (if present) at the bottom of the stack for visual stability
    focus_col = combined["capacity_col"].iloc[0]
    if focus_col in active_comps:
        active_comps = [focus_col] + [c for c in active_comps if c != focus_col]

    with plt.rc_context(plot_style.to_rc()):
        fig = plt.figure(figsize=figsize, dpi=plot_style.dpi)
        gs = GridSpec(2, 1, height_ratios=[1.05, 1.35], hspace=0.10, figure=fig)
        ax_top = fig.add_subplot(gs[0])
        ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

        x_lbl, y_lbl, key_xs = _draw_single_front_panel(
            ax_top,
            sub_df,
            scenario,
            cost_mode=cost_mode,
            x_mode=x_mode,
            cost_guides=cost_guides,
        )
        ax_top.set_ylim(bottom=0.0)
        ax_top.set_ylabel(y_lbl)
        label = str(combined["label"].iloc[0])
        ax_top.set_title(f"Pareto Front & Capacity Trade-off: {label} ({scenario.name})")
        plt.setp(ax_top.get_xticklabels(), visible=False)

        x_vals, _ = _scale_pareto_x(combined["extremum_val"].to_numpy(dtype=float), scenario, x_mode)
        stacks = [proj[c].to_numpy(dtype=float) for c in active_comps]
        colors = [get_color(c) for c in active_comps]
        labels = [_COMPONENT_LABELS.get(c, c.replace("_", " ").title()) for c in active_comps]

        ax_bot.stackplot(
            x_vals,
            *stacks,
            labels=labels,
            colors=colors,
            alpha=0.88,
            edgecolor="black",
            linewidth=0.35,
            zorder=3,
        )

        # Drop vertical reference lines for optimum and min/max Pareto knees across both panels
        for a in (ax_top, ax_bot):
            if "opt" in key_xs:
                a.axvline(key_xs["opt"], color="black", ls="--", lw=1.0, alpha=0.75, zorder=5)
            for k_name in ("min_knee", "max_knee"):
                if k_name in key_xs:
                    a.axvline(key_xs[k_name], color="0.35", ls=":", lw=1.0, alpha=0.75, zorder=5)

        ax_bot.set_xlim(left=0.0)
        ax_bot.set_ylim(bottom=0.0)
        ax_bot.set_xlabel(f"{label} — {x_lbl}")
        if space == "abs":
            cap_ylabel = "Installed Capacity (GW)" if include_existing else "New-Build Capacity (GW)"
        else:
            cap_ylabel = (
                "Installed Capacity (× Demand)" if include_existing else "New-Build Capacity (× Demand)"
            )
        ax_bot.set_ylabel(cap_ylabel)
        ax_bot.grid(True, axis="y", linestyle="--", alpha=0.3, zorder=0)
        ax_bot.set_axisbelow(True)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

        top_handles = [
            Line2D([0], [0], color=get_color(str(combined["color_key"].iloc[0])), lw=2.0, label="Pareto Front"),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="#FACC15",
                markeredgecolor="black",
                markersize=11,
                label="Optimum",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="#1F2937",
                markeredgecolor="white",
                markersize=8,
                label="Pareto Knee (Min v / Max ^)",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="white",
                markeredgecolor=get_color(str(combined["color_key"].iloc[0])),
                markeredgewidth=1.4,
                markersize=8,
                label="Strict Extremum",
            ),
        ]
        ax_top.legend(handles=top_handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        ax_bot.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            title="Capacity Mix",
            reverse=True,
        )

        if save_path:
            fig.savefig(save_path, dpi=plot_style.dpi, bbox_inches="tight")

        return fig, (ax_top, ax_bot)

