from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple
import numpy as np

from firm_ce.common.typing import npfloat, npintp
from firm_ce.optimisation.directions import resolve_firm_extrema_directions
from firm_ce.scalar.wrappers import (
    evaluate_vectorised_xs as default_st_obj,
    mga_scalar_wrapper_scaled,
    mga_wrapper as default_mga_obj,
    mga_wrapper_with_details,
)
from firm_ce.tensor.solution import (
    AGG_NODE,
    AGG_NONE,
    AGG_TECH_GROUP,
    AGG_UNIT_TYPE,
    N_ENERGY_COMPONENTS,
    NORM_ABSOLUTE,
    NORM_RELATIVE,
)
from firm_ce.tensor.wrappers import (
    create_solution_pool,
    mga_tensor_wrapper,
    mga_tensor_wrapper_scaled,
    mga_tensor_wrapper_with_details,
)


@dataclass(frozen=True)
class ObjectiveBundle:
    func: Callable
    fargs: Tuple[Any, ...]
    return_scaled: bool = False
    space_scaler: Optional[np.ndarray] = None
    scaled_ndim: Optional[int] = None
    details: Optional[np.ndarray] = None
    extrema_directions: Optional[np.ndarray] = None


def _get_default_args(scenario, config) -> Tuple:
    return (
        scenario.static,
        scenario.fleet,
        scenario.network,
        config.balancing_type,
        config.fixed_costs_threshold,
    )


def _allocate_details_array(scenario, config, extrema_count: int) -> np.ndarray:
    total_niches = 1 + extrema_count + config.mga_start_div_niches + sum(config.mga_new_div_niches)
    return np.empty(
        (
            total_niches,
            max(config.mga_pop_size),
            scenario.details_length,
        ),
        dtype=npfloat,
    )


def _resolve_energy_space_dims(
    scenario,
    config,
    n_components: int,
    n_tech_group_components: Optional[int] = None,
) -> Tuple[npintp, npintp, npintp]:
    norm_str = getattr(config, "mga_space_norm", config.parameterisation).lower()
    agg_str = getattr(config, "mga_space_agg", "unit_type").lower().replace("-", "_")

    norm_code = NORM_RELATIVE if norm_str == "relative" else NORM_ABSOLUTE
    n_nodes = len(scenario.network.nodes)

    if agg_str == "unit_type":
        agg_code = AGG_UNIT_TYPE
        scaled_ndim = n_components
    elif agg_str == "tech_group":
        agg_code = AGG_TECH_GROUP
        scaled_ndim = n_tech_group_components if n_tech_group_components is not None else n_components
    elif agg_str == "node":
        agg_code = AGG_NODE
        scaled_ndim = n_nodes
    elif agg_str == "none":
        agg_code = AGG_NONE
        scaled_ndim = n_nodes * n_components
    else:
        raise ValueError(f"Unknown mga_space_agg '{agg_str}'.")

    return npintp(norm_code), npintp(agg_code), npintp(scaled_ndim)


def build_objective_bundle(scenario, config) -> ObjectiveBundle:
    """
    Routes to the correct objective function, argument tuple, `return_scaled` flag,
    `space_scaler` matrix, and `details` buffer based on config type, backend,
    and the 3-axis MGA fitness space configuration.
    """
    backend = getattr(config, "backend", "scalar").lower()
    opt_type = config.type.lower()
    save_details = getattr(config, "save_details", False)

    if opt_type == "single_time":
        if backend in ("scalar", "tensor"):
            return ObjectiveBundle(func=default_st_obj, fargs=_get_default_args(scenario, config))
        raise ValueError(f"Unknown backend '{backend}' for {opt_type}.")

    elif opt_type.startswith("mhmga"):
        space_basis = getattr(config, "mga_space_basis", "capacity").lower()

        if space_basis == "capacity":
            space_scaler = scenario.build_capacity_space_scaler()
            scaled_ndim = space_scaler.shape[1] if space_scaler.ndim == 2 else len(scenario.lower_bounds_abs)
            extrema_directions = resolve_firm_extrema_directions(scenario, config, int(scaled_ndim))
            details_buf = _allocate_details_array(scenario, config, extrema_directions.shape[0]) if save_details else None

            if backend == "scalar":
                if save_details:
                    return ObjectiveBundle(
                        func=mga_wrapper_with_details,
                        fargs=(*_get_default_args(scenario, config), details_buf),
                        return_scaled=False,
                        space_scaler=space_scaler,
                        scaled_ndim=scaled_ndim,
                        details=details_buf,
                        extrema_directions=extrema_directions,
                    )
                return ObjectiveBundle(
                    func=default_mga_obj,
                    fargs=_get_default_args(scenario, config),
                    return_scaled=False,
                    space_scaler=space_scaler,
                    scaled_ndim=scaled_ndim,
                    extrema_directions=extrema_directions,
                )

            elif backend == "tensor":
                pool = create_solution_pool(scenario.x0, scenario.staticTensor)
                if save_details:
                    return ObjectiveBundle(
                        func=mga_tensor_wrapper_with_details,
                        fargs=(scenario.staticTensor, pool, details_buf),
                        return_scaled=False,
                        space_scaler=space_scaler,
                        scaled_ndim=scaled_ndim,
                        details=details_buf,
                        extrema_directions=extrema_directions,
                    )
                return ObjectiveBundle(
                    func=mga_tensor_wrapper,
                    fargs=(scenario.staticTensor, pool),
                    return_scaled=False,
                    space_scaler=space_scaler,
                    scaled_ndim=scaled_ndim,
                    extrema_directions=extrema_directions,
                )

        elif space_basis == "energy":
            nodal_demand_totals = scenario.get_nodal_demand_totals()

            if backend == "tensor":
                pool = create_solution_pool(scenario.x0, scenario.staticTensor)
                norm_code, agg_code, scaled_ndim = _resolve_energy_space_dims(
                    scenario,
                    config,
                    N_ENERGY_COMPONENTS,
                    int(scenario.staticTensor.N_energy_tech_groups),
                )
                extrema_directions = resolve_firm_extrema_directions(scenario, config, int(scaled_ndim))
                details_buf = _allocate_details_array(scenario, config, extrema_directions.shape[0]) if save_details else None
                det_arg = details_buf if save_details else np.empty((1, 1, 1), dtype=npfloat)

                fargs = (
                    scenario.staticTensor,
                    pool,
                    nodal_demand_totals,
                    norm_code,
                    agg_code,
                    scaled_ndim,
                    bool(save_details),
                    det_arg,
                )
                return ObjectiveBundle(
                    func=mga_tensor_wrapper_scaled,
                    fargs=fargs,
                    return_scaled=True,
                    space_scaler=None,
                    scaled_ndim=scaled_ndim,
                    details=details_buf,
                    extrema_directions=extrema_directions,
                )

            elif backend == "scalar":
                agg_str = getattr(config, "mga_space_agg", "unit_type").lower().replace("-", "_")
                if agg_str == "tech_group":
                    n_gen_types = len({getattr(g, "tech_group", g.unit_type) for g in scenario.fleet.generators.values()})
                    n_sto_types = len({getattr(s, "tech_group", s.unit_type) for s in scenario.fleet.storages.values()})
                else:
                    n_gen_types = len({g.unit_type for g in scenario.fleet.generators.values()})
                    n_sto_types = len({s.unit_type for s in scenario.fleet.storages.values()})
                n_energy_types = n_gen_types + n_sto_types + 1

                norm_code, agg_code, scaled_ndim = _resolve_energy_space_dims(scenario, config, n_energy_types)
                extrema_directions = resolve_firm_extrema_directions(scenario, config, int(scaled_ndim))
                details_buf = _allocate_details_array(scenario, config, extrema_directions.shape[0]) if save_details else None
                det_arg = details_buf if save_details else np.empty((1, 1, 1), dtype=npfloat)

                fargs = (
                    *_get_default_args(scenario, config),
                    nodal_demand_totals,
                    norm_code,
                    agg_code,
                    npintp(n_gen_types),
                    npintp(n_energy_types),
                    scaled_ndim,
                    bool(save_details),
                    det_arg,
                )
                return ObjectiveBundle(
                    func=mga_scalar_wrapper_scaled,
                    fargs=fargs,
                    return_scaled=True,
                    space_scaler=None,
                    scaled_ndim=scaled_ndim,
                    details=details_buf,
                    extrema_directions=extrema_directions,
                )

        raise ValueError(f"Unsupported backend='{backend}' or mga_space_basis='{space_basis}'.")

    else:
        raise ValueError(f"Unsupported optimisation type: {opt_type}")


def build_objective(scenario, config) -> Tuple[Callable, Tuple[Any, ...]]:
    bundle = build_objective_bundle(scenario, config)
    return bundle.func, bundle.fargs
