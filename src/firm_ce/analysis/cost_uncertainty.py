"""
Method
------
Dispatch (Simulate) does not depend on any cost parameter, and CalculateCost is
LINEAR in the cost coefficients:

    total_cost = legacy + sum_k  cap_k[n] * F_k[n]   +   sum_j  energy_j[n] * V_j[n]

so each alternative is simulated ONCE to obtain its capacities and nodal energies.
That gives a per-alternative vector of baseline cost components (in $/yr), and every
Monte-Carlo draw is then just a multiplier vector m applied to those components:

    LCOE_s(draw) = (m . components_s) / mean_annual_demand_mwh
"""
from dataclasses import dataclass
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from firm_ce.system.costs_common import apportion_new_phes
from firm_ce.viz.uncertainty_plots import (
    plot_lcoe_distributions,
    plot_pairwise_win_rates,
    plot_rank_probability,
    plot_uncertainty_sweep,
)


FAMILY_MAP: dict[str, str] = {
    "F_pfix": "solar",
    "F_psat": "solar",
    "F_onsw": "onshore_wind",
    "F_offw": "offshore_wind",
    "F_nuke": "nuclear",
    "F_nlte": "nuclear",
    "V_nuke": "nuclear",
    "V_nlte": "nuclear",
    "F_aa_phes_P": "phes",
    "F_aa_phes_E": "phes",
    "F_e_phes_P": "phes",
    "F_e_phes_E": "phes",
    "V_phes": "phes",
    "F_b4_P": "battery",
    "F_b2_P": "battery",
    "F_biom": "bio",
    "F_biog": "bio",
    "V_biom": "bio",
    "V_biog": "bio",
    "F_ocgt": "gas",
    "V_ocgt": "gas",
    "F_lines": "transmission",
    "legacy": "legacy",
}


@dataclass
class MCConfig:
    n_samples: int = 10_000
    rel_halfwidth: float = 0.25  # +/-25 % uniform on every technology family
    perturb_mode: str = "family"
    fix_legacy: bool = True
    run_sweep: bool = True
    sweep_halfwidths: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
    seed: int = 12345
    chunk_solutions: int = 32
    chunk_samples: int = 2_000
    max_top_k_ranks: int = 10
    max_heatmap_rows: int = 10
    max_pdf_curves: int = 40
    max_pairwise_alts: int = 10
    kde_subsample: int = 2_000
    drop_infeasible: bool = True
    dedupe: bool = True
    check_rtol_cost: float = 1e-4
    check_rtol_objective: float = 1e-3


def _summarise(sol) -> dict:
    a, E, s = sol.assets, sol.nodal_energy, sol.static
    c = s.costs
    nodes = s.N_nodes

    p_aa = np.zeros(nodes, dtype=np.float64)
    e_aa = np.zeros(nodes, dtype=np.float64)
    p_e = np.zeros(nodes, dtype=np.float64)
    e_e = np.zeros(nodes, dtype=np.float64)
    clphes_gen = np.zeros(nodes, dtype=np.float64)

    for n in range(nodes):
        pa, ea, pe, ee = apportion_new_phes(a.Cnew_phes_P[n], a.Cnew_phes_E[n], c.E_aa_max[n])
        p_aa[n], e_aa[n], p_e[n], e_e[n] = pa, ea, pe, ee
        if p_aa[n] > 0.0:
            clphes_gen[n] = (sol.nodal_aaph_gen[n] / p_aa[n]) * s.Ex_stor_P[n, 1]
        elif p_e[n] > 0.0:
            clphes_gen[n] = (sol.nodal_eph_gen[n] / p_e[n]) * s.Ex_stor_P[n, 1]

    return dict(
        C_pfix=a.C_pfix.copy(),
        C_psat=a.C_psat.copy(),
        C_offw=a.C_offw.copy(),
        C_onsw=a.C_onsw.copy(),
        C_peak=a.C_peak.copy(),
        C_nuke=a.C_nuke.copy(),
        C_nlte=a.C_nlte.copy(),
        C_aa_phes_P=p_aa,
        C_aa_phes_E=e_aa,
        C_e_phes_P=p_e,
        C_e_phes_E=e_e,
        C_stor_P=a.C_stor_P.copy(),
        C_lines=a.C_lines.copy(),
        E=E.copy(),
        aaph_gen=sol.nodal_aaph_gen.copy(),
        eph_gen=sol.nodal_eph_gen.copy(),
        clphes_gen=clphes_gen,
        soc_mult=float(getattr(sol, "soc_cost_multiplier", 1.0)),
        feasible=bool(sol.feasible),
        penalties=float(sol.penalties),
        lcoe=float(sol.lcoe),
        total=float(sol.total_annual_cost),
    )


def cost_terms(q: dict, static) -> list[tuple[str, np.ndarray]]:
    """(parameter_name, per-element $/yr) for every cost parameter in CalculateCost."""
    c, E = static.costs, q["E"]
    soc_mult = float(q.get("soc_mult", 1.0))

    def f(x):
        return np.asarray(x, dtype=np.float64)

    raw_terms = [
        # ---- fixed (capacity x $/unit) ----
        ("F_pfix", f(q["C_pfix"]) * f(c.F_pfix)),
        ("F_psat", f(q["C_psat"]) * f(c.F_psat)),
        ("F_offw", f(q["C_offw"]) * f(c.F_offw)),
        ("F_onsw", f(q["C_onsw"]) * f(c.F_onsw)),
        ("F_biog", f(q["C_peak"][:, 1]) * f(c.F_biog)),
        ("F_biom", f(q["C_peak"][:, 0]) * f(c.F_biom)),
        ("F_ocgt", f(q["C_peak"][:, 2]) * f(c.F_ocgt)),
        ("F_nuke", f(q["C_nuke"] - q["C_nlte"]) * f(c.F_nuke)),
        ("F_nlte", f(q["C_nlte"]) * f(c.F_nlte)),
        ("F_aa_phes_P", f(q["C_aa_phes_P"]) * f(c.F_aa_phes_P)),
        ("F_aa_phes_E", f(q["C_aa_phes_E"]) * f(c.F_aa_phes_E)),
        ("F_e_phes_P", f(q["C_e_phes_P"]) * f(c.F_e_phes_P)),
        ("F_e_phes_E", f(q["C_e_phes_E"]) * f(c.F_e_phes_E)),
        ("F_b4_P", f(q["C_stor_P"][:, 2]) * f(c.F_b4_P)),
        ("F_b2_P", f(q["C_stor_P"][:, 3]) * f(c.F_b2_P)),
        ("F_lines", f(q["C_lines"]) * f(c.F_lines)),
        # ---- variable (energy x $/unit) ----
        ("V_nuke", f(E[:, 4]) * f(c.V_nuke)),
        ("V_nlte", f(E[:, 5]) * f(c.V_nlte)),
        ("V_phes", f(q["aaph_gen"] + q["eph_gen"]) * f(c.V_phes)),
        ("V_biom", f(E[:, 6]) * f(c.V_biom)),
        ("V_biog", f(E[:, 7]) * f(c.V_biog)),
        ("V_ocgt", f(E[:, 8]) * f(c.V_ocgt)),
        # ---- legacy fleet (lumped scalar in StaticTensor) ----
        ("legacy", np.array([float(static.legacy_costs)])),
    ]
    return [(name, arr * soc_mult) for name, arr in raw_terms]


def build_component_matrix(summaries: list[dict], static, cfg: MCConfig):
    """Returns comp (n_alt, P) in $/yr, group_idx (P,), group_names (G,), and validates against total_annual_cost."""
    rows, group_idx, group_names = [], None, None
    for q in summaries:
        terms = cost_terms(q, static)
        rows.append(np.concatenate([t[1] for t in terms]))
        if group_idx is None:
            group_names = [t[0] for t in terms]
            group_idx = np.concatenate([np.full(len(t[1]), g) for g, t in enumerate(terms)])
    comp = np.vstack(rows)

    totals = np.array([q["total"] for q in summaries])
    if not np.allclose(comp.sum(axis=1), totals, rtol=cfg.check_rtol_cost):
        worst = np.max(np.abs(comp.sum(axis=1) / totals - 1))
        raise RuntimeError(
            f"Cost decomposition does not reproduce CalculateCost (max rel err {worst:.2e}). "
            "CalculateCost has probably changed -- update cost_terms()."
        )
    return comp, group_idx, group_names


def build_family_mapping(group_names: list[str], group_idx: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Map per-element group indices to coherent technology-family indices."""
    family_names: list[str] = []
    name_to_id: dict[str, int] = {}
    group_to_family = np.empty(len(group_names), dtype=np.int64)
    for g, gname in enumerate(group_names):
        if gname not in FAMILY_MAP:
            raise KeyError(
                f"Cost term '{gname}' is not in FAMILY_MAP. Update FAMILY_MAP in cost_uncertainty.py."
            )
        fname = FAMILY_MAP[gname]
        if fname not in name_to_id:
            name_to_id[fname] = len(family_names)
            family_names.append(fname)
        group_to_family[g] = name_to_id[fname]
    return group_to_family[group_idx], family_names


def _sample_multipliers(
    rng: np.random.Generator,
    m: int,
    h: float,
    perturb_mode: str,
    group_idx: np.ndarray,
    family_idx: np.ndarray | None,
    n_params: int,
    fixed_mask: np.ndarray | None = None,
) -> np.ndarray:
    if perturb_mode == "family":
        idx = group_idx if family_idx is None else family_idx
        n_fam = int(idx.max()) + 1
        M = rng.uniform(1.0 - h, 1.0 + h, size=(m, n_fam))[:, idx]
    elif perturb_mode == "group":
        n_grp = int(group_idx.max()) + 1
        M = rng.uniform(1.0 - h, 1.0 + h, size=(m, n_grp))[:, group_idx]
    elif perturb_mode == "element":
        M = rng.uniform(1.0 - h, 1.0 + h, size=(m, n_params))
    else:
        raise ValueError(f"Unknown perturb_mode: {perturb_mode!r}")

    if fixed_mask is not None and fixed_mask.any():
        M[:, fixed_mask] = 1.0
    return M


def monte_carlo(
    comp: np.ndarray,
    group_idx: np.ndarray,
    demand_mwh: float,
    cfg: MCConfig,
    family_idx: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
) -> dict:
    rng = np.random.default_rng(cfg.seed)
    S, P = comp.shape
    n, k, h = cfg.n_samples, cfg.max_top_k_ranks, cfg.rel_halfwidth
    k = min(k, S)

    L = np.empty((n, S), dtype=np.float32)  # $/MWh
    rank_counts = np.zeros((S, k), dtype=np.int64)
    rank_sum = np.zeros(S, dtype=np.float64)
    ar = np.arange(S)

    for lo in range(0, n, cfg.chunk_samples):
        m = min(cfg.chunk_samples, n - lo)
        M = _sample_multipliers(rng, m, h, cfg.perturb_mode, group_idx, family_idx, P, fixed_mask)

        Lc = (M @ comp.T) / demand_mwh  # (m, S)
        L[lo : lo + m] = Lc

        order = np.argsort(Lc, axis=1)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(ar, (m, S)), axis=1)
        rank_sum += ranks.sum(axis=0)

        # Last bucket (k - 1) captures rank k and all worse ranks (kth+).
        capped = np.minimum(ranks, k - 1)
        for r in range(k):
            rank_counts[:, r] += (capped == r).sum(axis=0)

    return dict(L=L, rank_counts=rank_counts, expected_rank=rank_sum / n + 1.0)


def compute_diagnostics(
    comp: np.ndarray,
    family_idx: np.ndarray,
    family_names: list[str],
    demand_mwh: float,
    opt_idx: int,
    L: np.ndarray,
) -> dict[str, np.ndarray | list[str]]:
    """Analytic and MC diagnostics relative to the base-case optimum."""
    S = comp.shape[0]
    F = len(family_names)
    comp_fam = np.zeros((S, F), dtype=np.float64)
    for f in range(F):
        comp_fam[:, f] = comp[:, family_idx == f].sum(axis=1) / demand_mwh

    base = comp_fam.sum(axis=1)
    delta_f = comp_fam - comp_fam[opt_idx]  # (S, F) in $/MWh
    delta_lcoe = base - base[opt_idx]
    delta_lcoe_pct = 100.0 * delta_lcoe / base[opt_idx]

    non_legacy = np.array([name != "legacy" for name in family_names], dtype=bool)
    l1_shift = np.abs(delta_f[:, non_legacy]).sum(axis=1)

    h_min = np.full(S, np.inf, dtype=np.float64)
    h_min[opt_idx] = 0.0
    for s in range(S):
        if s == opt_idx:
            continue
        if delta_lcoe[s] <= 0.0:
            h_min[s] = 0.0
        elif l1_shift[s] > 0.0:
            h_min[s] = delta_lcoe[s] / l1_shift[s]

    # Correlation with optimum across MC draws
    L_opt = L[:, opt_idx].astype(np.float64)
    L_opt_c = L_opt - L_opt.mean()
    opt_norm = np.linalg.norm(L_opt_c)
    corr_with_opt = np.ones(S, dtype=np.float64)
    for s in range(S):
        if s == opt_idx:
            continue
        Ls = L[:, s].astype(np.float64)
        Ls_c = Ls - Ls.mean()
        denom = opt_norm * np.linalg.norm(Ls_c)
        corr_with_opt[s] = float(np.dot(L_opt_c, Ls_c) / denom) if denom > 0.0 else np.nan

    non_legacy_names = [name for name, keep in zip(family_names, non_legacy) if keep]
    delta_nl = delta_f[:, non_legacy]
    top_driver: list[str] = []
    for s in range(S):
        if s == opt_idx:
            top_driver.append("")
        else:
            best_f = int(np.argmin(delta_nl[s]))
            top_driver.append(non_legacy_names[best_f] if delta_nl[s, best_f] < 0.0 else "none")

    return dict(
        delta_lcoe_pct=delta_lcoe_pct,
        h_min_to_beat_opt=h_min,
        corr_with_opt=corr_with_opt,
        top_driver_family=top_driver,
    )


def _mean_spearman_chunk(Lc: np.ndarray, base_ranks: np.ndarray) -> float:
    """Sum of Spearman rank correlations between each row of Lc and base_ranks."""
    m, S = Lc.shape
    if S < 2:
        return float(m)
    order = np.argsort(Lc, axis=1)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(S), (m, S)), axis=1)
    d2 = ((ranks - base_ranks[None, :]) ** 2).sum(axis=1)
    rho = 1.0 - (6.0 * d2) / (S * (S * S - 1))
    return float(rho.sum())


def run_uncertainty_sweep(
    comp: np.ndarray,
    group_idx: np.ndarray,
    family_idx: np.ndarray,
    demand_mwh: float,
    opt_idx: int,
    cfg: MCConfig,
    fixed_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep symmetric uniform halfwidth h and return compact scalar rank-stability metrics."""
    S, P = comp.shape
    base = comp.sum(axis=1) / demand_mwh
    base_ranks_all = np.argsort(np.argsort(base))
    non_opt = np.arange(S) != opt_idx
    base_ranks_nopt = np.argsort(np.argsort(base[non_opt]))

    def _eval_mode(h: float, mode: str) -> tuple[float, float, float, float]:
        rng = np.random.default_rng(cfg.seed)
        opt_rank1 = 0
        beats_counts = np.zeros(S, dtype=np.int64)
        spearman_all_sum = 0.0
        spearman_nopt_sum = 0.0

        for lo in range(0, cfg.n_samples, cfg.chunk_samples):
            m = min(cfg.chunk_samples, cfg.n_samples - lo)
            M = _sample_multipliers(rng, m, h, mode, group_idx, family_idx, P, fixed_mask)
            Lc = (M @ comp.T) / demand_mwh

            opt_rank1 += int((np.argmin(Lc, axis=1) == opt_idx).sum())
            beats_counts += (Lc < Lc[:, [opt_idx]]).sum(axis=0)
            spearman_all_sum += _mean_spearman_chunk(Lc, base_ranks_all)
            if non_opt.sum() >= 2:
                spearman_nopt_sum += _mean_spearman_chunk(Lc[:, non_opt], base_ranks_nopt)

        beats_counts[opt_idx] = 0
        p_opt1 = opt_rank1 / cfg.n_samples
        max_beats = float(beats_counts.max()) / cfg.n_samples if S > 1 else 0.0
        rho_all = spearman_all_sum / cfg.n_samples
        rho_nopt = spearman_nopt_sum / cfg.n_samples if non_opt.sum() >= 2 else np.nan
        return p_opt1, max_beats, rho_all, rho_nopt

    rows = []
    for h in sorted(set(float(x) for x in cfg.sweep_halfwidths)):
        p_opt1, max_beats, rho_all, rho_nopt = _eval_mode(h, cfg.perturb_mode)
        row = {
            "rel_halfwidth": h,
            "p_opt_rank1": p_opt1,
            "max_p_beats_opt": max_beats,
            "mean_spearman_all": rho_all,
            "mean_spearman_nopt": rho_nopt,
        }
        if cfg.perturb_mode == "family":
            p_opt1_grp, _, _, _ = _eval_mode(h, "group")
            row["p_opt_rank1_group"] = p_opt1_grp
        rows.append(row)

    return pd.DataFrame(rows)


def alt_labels(n: int) -> list[str]:
    """A, B, ..., Z, AA, AB, ... (A = best baseline LCOE)."""
    out = []
    for i in range(n):
        s, j = "", i
        while True:
            s = chr(65 + j % 26) + s
            j = j // 26 - 1
            if j < 0:
                break
        out.append(s)
    return out


def run_monte_carlo(
    scenario,
    mhmga_indices: list = None,
    df: pd.DataFrame = None,
    cfg: MCConfig | None = None,
    plot: bool = True,
    xs: np.ndarray | None = None,
):
    """
    Runs the Monte-Carlo cost-uncertainty analysis on pre-evaluated solutions or raw
    decision vectors `xs`. Supports:
      1. `SolutionSummary` objects in `scenario.noptima` with pre-extracted `mc_summary` (zero re-simulation),
      2. `scenario.noptimaTensors` (zero re-simulation),
      3. `scenario.noptima` or raw `xs` (stream-evaluated one-by-one through a single reusable
         `SolutionTensor` to keep RAM O(1)).
    """
    cfg = cfg or MCConfig()
    if getattr(scenario, "staticTensor", None) is None:
        if getattr(scenario.config, "backend", None) == "tensor":
            scenario.construct_tensors()
        else:
            raise NotImplementedError("Cost Monte-Carlo is only implemented for backend='tensor'.")
    static = scenario.staticTensor

    noptima_tensors = getattr(scenario, "noptimaTensors", None)
    noptima_scalars = getattr(scenario, "noptima", None)

    out_dir = os.path.join(scenario.solution_dir, "monte_carlo")
    os.makedirs(out_dir, exist_ok=True)

    def _stream_xs(x_vectors: list[np.ndarray]) -> list[dict]:
        from firm_ce.common.typing import npfloat
        from firm_ce.tensor.solution import EvaluateTensor, ResetSolution, SolutionTensor

        if len(x_vectors) == 0:
            raise ValueError("No alternatives selected for Monte-Carlo cost-uncertainty analysis.")

        first_x = np.asarray(x_vectors[0], dtype=npfloat)
        sol_t = SolutionTensor(first_x, static)
        out = []
        for idx_pos, xm in enumerate(x_vectors):
            if idx_pos > 0:
                ResetSolution(sol_t, np.asarray(xm, dtype=npfloat))
            EvaluateTensor(sol_t)
            out.append(_summarise(sol_t))
        del sol_t
        return out

    if xs is not None:
        xs_arr = np.asarray(xs)
        if xs_arr.ndim == 1:
            xs_arr = xs_arr.reshape(1, -1)
        if mhmga_indices is None:
            mhmga_indices = list(range(len(xs_arr)))
        summaries = _stream_xs([xs_arr[m] for m in mhmga_indices])
    elif noptima_scalars and all(
        getattr(noptima_scalars[m], "mc_summary", None) is not None
        for m in (range(len(noptima_scalars)) if mhmga_indices is None else mhmga_indices)
    ):
        if mhmga_indices is None:
            mhmga_indices = list(range(len(noptima_scalars)))
        summaries = [noptima_scalars[m].mc_summary for m in mhmga_indices]
    elif noptima_tensors:
        if mhmga_indices is None:
            mhmga_indices = list(range(len(noptima_tensors)))
        summaries = [_summarise(noptima_tensors[m]) for m in mhmga_indices]
    elif noptima_scalars:
        if mhmga_indices is None:
            mhmga_indices = list(range(len(noptima_scalars)))
        summaries = _stream_xs([noptima_scalars[m].x for m in mhmga_indices])
    else:
        raise ValueError("Scenario has neither 'noptimaTensors' nor 'noptima' populated, and no 'xs' provided.")

    if df is not None and "objective" in df.columns:
        sim_lcoe = np.array([q["lcoe"] for q in summaries])
        bad = ~np.isclose(sim_lcoe, df["objective"].to_numpy(float), rtol=cfg.check_rtol_objective)
        if bad.any():
            print(f"[check] WARNING: {bad.sum()} alternatives have a different LCOE than the csv objective.")

    keep = np.array([q["feasible"] for q in summaries])
    if cfg.drop_infeasible and not keep.all():
        print(f"[simulate] dropping {np.sum(~keep)} infeasible alternatives")
        if df is not None:
            df = df[keep].reset_index(drop=True)
        summaries = [q for q, k in zip(summaries, keep) if k]

    comp, group_idx, group_names = build_component_matrix(summaries, static, cfg)
    family_idx, family_names = build_family_mapping(group_names, group_idx)
    fixed_mask = None
    if cfg.fix_legacy and "legacy" in group_names:
        legacy_g = group_names.index("legacy")
        fixed_mask = group_idx == legacy_g

    demand = float(static.mean_annual_demand_mwh)
    base = comp.sum(axis=1) / demand

    if df is not None and "niche_id" in df.columns and (df["niche_id"].astype(str) == "optimum").any():
        opt_idx = int(np.flatnonzero(df["niche_id"].astype(str) == "optimum")[0])
    else:
        opt_idx = int(np.argmin(base))

    mc = monte_carlo(comp, group_idx, demand, cfg, family_idx=family_idx, fixed_mask=fixed_mask)
    L, rank_counts, expected_rank = mc["L"], mc["rank_counts"], mc["expected_rank"]
    np.save(os.path.join(out_dir, "mc_lcoe.npy"), L)

    order = np.argsort(base)
    labels = [""] * len(base)
    for lab, s in zip(alt_labels(len(base)), order):
        labels[s] = lab

    beats_opt = (L < L[:, [opt_idx]]).mean(axis=0)
    thr = None

    P = rank_counts / cfg.n_samples
    diag = compute_diagnostics(comp, family_idx, family_names, demand, opt_idx, L)

    summary_dict = {
        "label": labels,
        "baseline_lcoe": base,
        "delta_lcoe_pct": diag["delta_lcoe_pct"],
        "mc_mean": L.mean(axis=0),
        "mc_std": L.std(axis=0),
        "mc_p05": np.percentile(L, 5, axis=0),
        "mc_p95": np.percentile(L, 95, axis=0),
        "p_rank1": P[:, 0],
        "p_beats_optimum": beats_opt,
        "expected_rank": expected_rank,
        "h_min_to_beat_opt": diag["h_min_to_beat_opt"],
        "corr_with_opt": diag["corr_with_opt"],
        "top_driver_family": diag["top_driver_family"],
    }

    if df is not None and "niche_id" in df.columns:
        summary_dict["niche_id"] = df["niche_id"].astype(str)

    summary = pd.DataFrame(summary_dict).sort_values("baseline_lcoe")
    summary.to_csv(os.path.join(out_dir, "alternatives_summary.csv"), index=False)

    sweep_df = None
    if cfg.run_sweep:
        sweep_df = run_uncertainty_sweep(comp, group_idx, family_idx, demand, opt_idx, cfg, fixed_mask=fixed_mask)
        sweep_df.to_csv(os.path.join(out_dir, "sweep_summary.csv"), index=False)

    if plot:
        plot_lcoe_distributions(L, base, labels, opt_idx, thr, cfg, os.path.join(out_dir, "lcoe_distributions.png"))
        plot_rank_probability(
            rank_counts,
            cfg.n_samples,
            base,
            labels,
            opt_idx,
            beats_opt,
            cfg,
            os.path.join(out_dir, "rank_probability.png"),
        )
        plot_pairwise_win_rates(
            L,
            base,
            labels,
            cfg,
            os.path.join(out_dir, "pairwise_win_rates.png"),
        )
        if sweep_df is not None:
            plot_uncertainty_sweep(sweep_df, cfg, os.path.join(out_dir, "uncertainty_sweep.png"))
        plt.show()
    return summary
