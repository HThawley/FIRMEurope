# type: ignore
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mga.postprocessing import selection

from firm_ce.model import Model
from firm_ce.common.typing import npfloat
from firm_ce.analysis.statistics import Statistics
from firm_ce.analysis.validate import Validation, ValidationTensor
from firm_ce.analysis.cost_uncertainty import MCConfig, run_monte_carlo
from firm_ce.viz.display import Display
from firm_ce.viz.presets import MetricSpec, is_rechargeable_storage
from firm_ce.viz.space_explorer import SpaceExplorer
from firm_ce.viz.behaviour_plots import Behaviour


def resolve_single_solution_x(scenario, run_mode: str, x_loc: str | None = None, x0_fallback: bool = True) -> np.ndarray:
    """Resolves the decision vector `x` for a single_time scenario using a clean fallback chain."""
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


def resolve_mhmga_noptima_xs(scenario) -> np.ndarray:
    """Resolves the near-optimal alternative vectors `xs` from mga_logs."""
    mga_dir = os.path.join(scenario.solution_dir, "mga_logs")
    ndim = len(scenario.lower_bounds)

    for fname in ("mga_alternatives.csv", "mga-noptima.csv"):
        fpath = os.path.join(mga_dir, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            if len(df) > 0:
                xs = df.iloc[:, -ndim:].to_numpy(dtype=npfloat)
                valid_mask = np.all(np.isfinite(xs), axis=1)
                if np.any(valid_mask):
                    return xs[valid_mask]

    evo_path = os.path.join(mga_dir, "mga-evolution.csv")
    if os.path.exists(evo_path):
        df = pd.read_csv(evo_path)
        df = df[df["iter"] == df["iter"].max()]
        xs = df.iloc[:, -ndim:].to_numpy(dtype=npfloat)
        valid_mask = np.all(np.isfinite(xs), axis=1)
        if np.any(valid_mask):
            return xs[valid_mask]

    raise FileNotFoundError(f"Could not find valid MHMGA alternatives in '{mga_dir}'.")


def get_x(
    scenario,
    run_mode: str,
    x_loc: str | None = None,
    x0_fallback: bool = True,
):
    if not scenario.data_status:
        scenario.load_datafiles()

    if scenario.config.type == "single_time":
        xs = resolve_single_solution_x(scenario, run_mode, x_loc=x_loc, x0_fallback=x0_fallback)
    elif scenario.config.type.startswith("mhmga"):
        xs = resolve_mhmga_noptima_xs(scenario)

    return xs


def load_scenario(
    scenario,
    run_mode: str,
    x_loc: str | None = None,
    x0_fallback: bool = True,
    mhmga_indices: list | None = None,
    skip_duplicates: bool = False,
    output: str = "auto",
    xs: np.ndarray | None = None,
):
    if not scenario.data_status:
        scenario.load_datafiles()

    if xs is None:
        xs = get_x(scenario, run_mode, x_loc, x0_fallback)

    scenario.build_and_evaluate_solutions(
        xs,
        retain=True,
        output=output,
        mhmga_indices=mhmga_indices,
        skip_duplicates=skip_duplicates,
    )

    return xs


def get_diverse_indices(scenario, xs, n, strategy="max-min", fitness_method="auto"):
    if fitness_method == "auto":
        fitness_method = scenario.config.mga_fitness[0].lower()

    scaled_xs = selection.project_space(xs, scenario.projection_matrix)
    diverse_idx = selection.get_diverse_indices(
        scaled_xs,
        n=n,
        strategy=strategy,
        fitness_method=fitness_method
    )

    return list(diverse_idx)


def validate_scenario(scenario, write: bool = True) -> None:
    print(f"Validating solution {scenario.name}")
    if scenario.config.backend == "tensor" and getattr(scenario, "solutionTensor", None) is not None:
        scenario.validation = ValidationTensor(scenario.solutionTensor, scenario.solution_dir, scenario)
    elif getattr(scenario, "solution", None) is not None:
        scenario.validation = Validation(scenario.solution, scenario.solution_dir)
    else:
        raise ValueError(f"No evaluated solution or solutionTensor found on scenario '{scenario.name}'.")

    scenario.validation.validate(verbose=True)
    if write:
        scenario.validation.dump_logs()


def run_statistics(scenario, write: bool = True) -> None:
    scenario.statistics = Statistics(scenario)
    print(f"Generating statistics for scenario {scenario.name}")
    # scenario.statistics.generate_result_files(write=write, delete=True)

    scenario.statistics.generate_result_files(
        write=write,
        delete=True,
        file=[
            "x_abs",
            "x_rel",
            "nodal_capacity_matrix",
            "summary_ASSETS",
            "summary_NODES",
            "summary_UNIT_TYPES",
            "capacities_ASSETS",
            "capacities_NODES",
            "capacities_UNIT_TYPES",
            "components_ASSETS",
            "components_NODES",
            "components_UNIT_TYPES",
            "levelised_cost_ASSETS",
            "levelised_cost_NODES",
            "levelised_cost_UNIT_TYPES",
            "energy_balance_SYSTEM",
        ]
    )


def run_cost_monte_carlo(
    scenario,
    n_samples: int = 10_000,
    rel_halfwidth: float = 0.10,
    perturb_mode: str = "group",  # "group" = one multiplier per cost parameter; "element" = per node/line
    mhmga_indices: np.ndarray = None,
):
    """Monte-Carlo over cost inputs for the pre-evaluated near-optimal alternatives."""
    if not scenario.config.type.startswith("mhmga"):
        raise ValueError(f"Cost Monte-Carlo needs an mhmga scenario, got '{scenario.config.type}'.")
    if scenario.config.backend != "tensor":
        raise NotImplementedError("Cost Monte-Carlo is only implemented for backend='tensor'.")

    cfg = MCConfig(n_samples=n_samples, rel_halfwidth=rel_halfwidth, perturb_mode=perturb_mode)

    # Push the already-evaluated noptima to the analysis engine
    summary = run_monte_carlo(scenario, mhmga_indices, cfg=cfg)

    print(summary.head(10).to_string(index=False))
    return summary


def plot_solutions(
    scenario,
    mhmga_indices: list = None,
    mga_rel=None,
    mga_abs=None,
) -> None:
    # --- Simulated Solution Display ---
    if scenario.config.type == "single_time":
        print(f"Generating single_time plots for '{scenario.name}'")
        scenario.display = Display(scenario, scenario.config)
        scenario.display.set_annotation_format(lambda v: scenario.display.format_sigfigs(v, 2))

        scenario.display.plot_summary("system_overview_with_losses", chart_type="stacked_bar", normalize=True)
        scenario.display.plot_summary("energy_balance", chart_type="stacked_bar", normalize=False)
        scenario.display.plot_summary("power_capacity", chart_type="treemap")
        scenario.display.plot_map("energy")

    elif scenario.config.type.startswith("mhmga"):
        if mga_rel is None:
            mga_rel = scenario.config.mga_noptimal_rel[-1]
            mga_rel += 1
        if mga_abs is not None:
            raise NotImplementedError("absolute threshold relaxation not implemented yet.")

        print(f"Generating MHMGA plots for '{scenario.name}'")
        scenario.display = Display(scenario, scenario.config)
        scenario.display.set_annotation_format(lambda v: scenario.display.format_sigfigs(v, 2))
        if mhmga_indices is None:
            mhmga_indices = list(range(len(scenario.display.noptima)))

        # 1. Tier 1: Compare specific simulated MGA niche alternatives
        gen_mix_spec = scenario.display.presets["energy_balance"][0]
        scenario.display.plot_summary(gen_mix_spec, solutions=mhmga_indices, normalize=False)
        scenario.display.plot_single_balance_bars(mhmga_indices)
        scenario.display.plot_summary("system_overview_with_losses", chart_type="stacked_bar", normalize=True)
        if len(scenario.display.noptima) > 2:
            scenario.display.plot_summary("power_capacity", solutions=2, ref_solution=0, mode="delta", normalize=False)

        custom_map_spec = MetricSpec(
            title="New Generation Capacity",
            unit="GWh",
            assets=("generators",),
            metric="power_capacity",
            build="new_build",
            group_by="subtech",
        )
        scenario.display.plot_map(node_spec=custom_map_spec, line_spec=None, solutions=mhmga_indices)

        custom_storage_spec = [
            MetricSpec(
                title="Power Capacity",
                unit="GW",
                assets=("storages",),
                metric="power_capacity",
                asset_filter=is_rechargeable_storage,
            ),
            MetricSpec(
                title="Energy Capacity",
                unit="GWh",
                assets=("storages",),
                metric="energy_capacity",
                asset_filter=is_rechargeable_storage,
            ),
            MetricSpec(
                title="Discharge Energy",
                unit="TWh/yr",
                assets=("storages",),
                metric="discharge",
                asset_filter=is_rechargeable_storage,
                include_balances=("storage_losses"),
                annualize=True,
            ),
        ]
        scenario.display.plot_summary(custom_storage_spec, solutions=[0], chart_type="pie")


def plot_heatmaps(
    scenario,
    mga_rel=None,
    mga_abs=None,
):
    if mga_rel is None:
        mga_rel = scenario.config.mga_noptimal_rel[-1]
        mga_rel += 1
    if mga_abs is not None:
        raise NotImplementedError("absolute threshold relaxation not implemented yet.")

    # Explore full historical MGA ensemble in Relative or Absolute space
    scenario.explorer = SpaceExplorer(scenario, max_relaxation=1.11, precision=3)

    # Multi-panel surface (min, median, max rechargeable storage energy across solar vs wind)
    scenario.explorer.plot_surface(
        x="solar",
        y="wind",
        z="rechargable_e",
        aggs=("min", "median", "max"),
        space="abs",
        threshold=mga_rel,
        isolines=[1.02, 1.05, 1.10],
    )

    # Pairwise trade-off grid with Pareto frontier
    scenario.explorer.plot_pairgrid(
        vars=["solar", "wind", "nuke_all", "new_phes_e", "trans"],
        z="ocgt",
        agg="min",
        space="rel",
        threshold=1.11,
        show_pareto=False,
        show_diagonal=False
    )

    # Pairwise trade-off grid with Pareto frontier
    scenario.explorer.plot_pairgrid(
        vars=["solar", "wind", "nuke_all", "new_phes_e", "trans"],
        z="ocgt",
        agg="min",
        space="rel",
        threshold=mga_rel,
        show_pareto=False,
        show_diagonal=False
    )

    scenario.explorer.plot_surface(
        x="cl_recharg_e",
        y="trans",
        z="ocgt",
        aggs=('min'),
        space="rel",
        threshold=mga_rel,
    )

    # Capacity slack vs cost relaxation ribbons
    scenario.explorer.plot_slack_ribbons(
        vars=["solar", "wind", "bess", "phes", "trans"],
        max_threshold=mga_rel,
        space="abs",
    )


def plot_behaviours(scenario, idx: int = 0):
    # --- Operational Behaviour Traces ---
    if scenario.config.type == "single_time":
        active_sol = getattr(scenario, "solution", None) or getattr(scenario, "solutionTensor", None)
    else:
        nopt = getattr(scenario, "noptima", None) or getattr(scenario, "noptimaTensors", None)
        active_sol = nopt[idx] if nopt is not None else None
    if active_sol is None:
        raise ValueError(f"No evaluated solution found on scenario '{scenario.name}'.")
    behav = Behaviour(scenario, active_sol, units="GW")

    # 1. Time-of-day average behaviour (discharge vs charging) of all storages
    behav.plot_daily_average(
        technologies="storages",
        periods=["winter", "summer"],
        metric="dispatch_and_charge",
        assets=("storages",),
        group_by="subtech",
        chart_type="stacked",
        include_demand=False,
    )

    # 2. Seasonal comparison (Winter vs Summer) of all technologies + system demand
    behav.plot_daily_average(
        technologies="all",
        periods=["winter", "summer"],
        metric="dispatch_and_charge",
        group_by="subtech",
        chart_type="stacked",
        include_demand=True,
        include_curtailment=True,
    )

    # 3. Monthly average diurnal profile for specific VRE & storage technologies
    behav.plot_daily_average(
        technologies=["solar", "wind", "bess", "phes"],
        periods=["jan", "apr", "jul", "oct"],
        metric="power",
        chart_type="line",
        include_demand=False,
    )

    # 4. Raw (unaveraged) dispatch & charging trace over a 2-week winter window
    behav.plot_raw_trace(
        technologies="all",
        period=(720, 1056),  # Hours 720..1056 (2 weeks in early February)
        metric="dispatch_and_charge",
        chart_type="stacked",
        include_demand=True,
        include_curtailment=True,
    )

    # 5. Raw state-of-charge (storage_level in GWh) across the full horizon for rechargeable storages
    # Reuse `behav.solution` so a SolutionTensor is not converted to scalar a second time.
    behav_gwh = Behaviour(scenario, behav.solution, units="GWh")
    behav_gwh.plot_raw_trace(
        technologies="rechargeable_storage",
        period="all",
        metric="storage_level",
        assets=("storages",),
        chart_type="line",
        include_demand=False,
    )

    # 6. Nodal/Regional seasonal comparison (e.g., Germany & France in Winter vs Summer)
    behav.plot_daily_average(
        technologies="all",
        periods=["winter", "summer"],
        nodes=["DEU", "CHE"],
        include_demand=True,
        include_curtailment=True,
    )

    # 7. System-wide co-located storage-charging-storage: Diurnal profile (Presentation 1)
    behav.plot_storage_cross_charging(
        nodes=None,               # System-wide sum of node-level overlaps
        period="all",
        view="daily_average",
        group_by="subtech",
        rechargeable_only=True,
    )

    # 8. System-wide co-located storage-charging-storage: Pairwise GWh/yr matrix (Presentation 2)
    behav.plot_storage_cross_charging(
        nodes=None,
        period="all",
        view="pair_matrix",
        group_by="subtech",
        rechargeable_only=True,
    )

    behav.plot_storage_charging_sources(
        storages="all",
        sources="all",
        period="all",
        view="stacked_bar",
        storage_group_by="subtech",
        rechargeable_only=True,
        normalize=True,
    )

    behav.plot_storage_charging_sources(
        storages="all",
        sources="all",
        period="all",
        view="matrix",
        storage_group_by="subtech",
        rechargeable_only=True,
    )

    if scenario.name not in ("7pczc", "zerocarbon"):
        # 9. Print tabular summary of Gas run hours/yr, duty cycle (%), overall CF (%),
        #    and average output (GW & % CF) while online across the top gas-capacity countries
        gas_summary_by_node, _ = behav.compute_capacity_factor_metrics(
            technologies="ocgt",
            period="all",
            assets=("generators",),
            group_by="node",
        )
        print("\n--- Fossil Gas Operational Summary by Node (Top 10 by Capacity) ---")
        print(
            gas_summary_by_node.sort_values("capacity_gw", ascending=False)
            .head(10)
            .round(2)
            .to_string()
        )

    # 10. 3-Panel System Dashboard for Gas & Peakers (Bioenergy + Fossil Gas):
    #    Panel 1: Run hours/yr, Duty Cycle (%), CF While On (%), Overall CF (%)
    #    Panel 2: Time-of-day % of fleet online
    #    Panel 3: Time-of-day average output while online (solid) vs unconditional (dashed)
    behav.plot_capacity_factors(
        technologies=["new_phes", "hydro", "ocgt"],
        periods="all",
        assets=("generators", "storages"),
        group_by="subtech",
        view="dashboard",
        aggregate=False,
        output_mode="cf_pct",  # Set to "power" to plot GW instead of % of nameplate
    )

    # 11. Seasonal diurnal comparison (Winter vs Summer) of Gas across major nodes
    behav.plot_capacity_factors(
        technologies="ocgt",
        periods=["winter", "summer"],
        nodes="all",
        assets=("generators",),
        group_by="node",
        aggregate=True,
        view="diurnal",
        output_mode="power",   # Shows GW output while on (solid) vs overall (dashed)
    )

    # 12. Seasonal diurnal comparison (Winter vs Summer) of Gas across major nodes
    behav.plot_capacity_factors(
        technologies="nuke_all",
        periods="all",
        nodes="all",
        assets=("generators",),
        group_by="node",
        aggregate=True,
        view="dashboard",
        output_mode="power",
    )

    plt.show()


if __name__ == "__main__":
    RUN_MODE = r"results\firmeur_dach_5yr_20261211_145249"

    start_time = time.time()
    model = Model(model_location=RUN_MODE)
    print(f"Model build time: {time.time() - start_time:.4f} seconds")

    for name in ("7percent", "7pczc", "test"):
        scenario = model.scenarios[name]

        if not os.path.exists(scenario.solution_dir):
            continue

        scenario.load_datafiles()
        xs = get_x(scenario, RUN_MODE)

        indices = None
        if scenario.config.type.startswith("mhmga"):
            # indices = get_diverse_indices(scenario, xs, 5)
            indices = list(range(len(xs)))
            # indices = [0]

        scenario.build_and_evaluate_solutions(xs, mhmga_indices=indices, skip_duplicates=True)
        # run_statistics(scenario, write=True)
        # raise KeyboardInterrupt

        run_cost_monte_carlo(scenario, n_samples=10_000, rel_halfwidth=0.2)
        plot_solutions(scenario, mga_rel=1.11)
        plot_heatmaps(scenario, mga_rel=1.1)
        plot_behaviours(scenario)
        plt.show()
