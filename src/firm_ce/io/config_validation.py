# flake8: noqa: B023
import os
import numpy as np

from firm_ce.common.helpers import parse_comma_separated
from firm_ce.system.config import expected_mga_hyperparameters, parse_and_validate_mga


def validate_bool(val):
    return str(val).lower() in ("true", "false", "t", "f", "1", "0", "1.0", "0.0", "yes", "no", "y", "n")


def validate_restart_optimisation(val):
    if validate_bool(val):
        return True
    return isinstance(val, str) and len(val.strip()) > 0


def validate_range(val, min_val, max_val=None, inclusive=True):
    try:
        val = float(val)
        if inclusive:
            return min_val <= val <= max_val if max_val is not None else min_val <= val
        else:
            return min_val < val < max_val if max_val is not None else min_val < val
    except (TypeError, ValueError):
        return False


def validate_positive_int(val):
    parsed = parse_strict_int(val)
    return parsed is not None and parsed > 0


def parse_strict_int(val):
    if isinstance(val, (bool, np.bool_)) or is_nan(val) or val is None:
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return int(val) if val.is_integer() else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def validate_enum(val, options):
    return val in options


def is_nan(val):
    return isinstance(val, float) and np.isnan(val)


def parse_list(val, lower=True):
    return parse_comma_separated(val, lower) if not is_nan(val) else []


def validate_model_config(config_dict, model_logger):
    flag = True
    validators = {
        "backend": lambda v: str(v).lower() in ("tensor", "scalar"),
        "parameterisation": lambda v: str(v).lower() in ("relative", "absolute"),
        "mutation": lambda v: validate_range(v, 0, 2, inclusive=False),
        "iterations": validate_positive_int,
        "population": validate_positive_int,
        "restart_optimisation": validate_restart_optimisation,
        "save_details": validate_bool,
        "model_location": lambda v: isinstance(v, str),
        "recombination": lambda v: validate_range(v, 0, 1),
        "type": lambda v: validate_enum(
            v,
            ["single_time", "mhmga"],
        ),
        "model_name": None,
        "balancing_type": lambda v: validate_enum(v, ["simple", "full"]),
        "simple_blocks_per_day": validate_positive_int,
        "fixed_costs_threshold": lambda v: validate_range(v, 0),
        "limit_timesteps": validate_positive_int,
        "demand_multiple": lambda v: validate_range(v, 0.0, inclusive=False),
        "interval_aggregation": lambda v: validate_range(v, 1.0),
        "mga_steps": validate_positive_int,
        "mga_space_basis": lambda v: str(v).lower() in ("capacity", "energy"),
        "mga_space_norm": lambda v: str(v).lower() in ("relative", "absolute"),
        "mga_space_agg": lambda v: str(v).lower().replace("-", "_") in ("unit_type", "tech_group", "node", "none"),
    }

    known_keys = set(validators.keys()) | set(expected_mga_hyperparameters.keys())

    for item in config_dict.values():
        name = item["name"]
        value = item["value"]

        if name not in known_keys:
            model_logger.error(f"Unknown configuration parameter '{name}' in config.csv.")
            flag = False
            continue

        if name in expected_mga_hyperparameters or validators.get(name) is None:
            continue

        try:
            if not validators[name](value):
                model_logger.error(f"Invalid value for '{name}': {value}")
                flag = False
        except Exception as e:
            model_logger.exception(f"Exception during validation of '{name}': {e}")
            flag = False

    mga_flag = parse_and_validate_mga(config_dict, model_logger)

    return flag and mga_flag


def validate_scenarios(scenarios_dict, model_logger):
    flag = True
    scenarios_list = []

    for item in scenarios_dict.values():
        name = item["scenario_name"]
        if name in scenarios_list:
            model_logger.error(f"Duplicate scenario name '{name}'")
            flag = False
        scenarios_list.append(name.lower())

        if not validate_range(item["resolution"], 0):
            model_logger.error("'resolution' must be float greater than 0")
            flag = False

        if not validate_range(item["allowance"], 0, 1):
            model_logger.error("'allowance' must be float in range [0,1]")
            flag = False

        start_year = parse_strict_int(item.get("start_year"))
        if start_year is None or (start_year != -1 and start_year < 1):
            model_logger.error(f"Scenario '{name}': 'start_year' must be a positive integer (>= 1) or -1")
            flag = False

        start_month = parse_strict_int(item.get("start_month"))
        if start_month is None or (start_month != -1 and not (1 <= start_month <= 12)):
            model_logger.error(f"Scenario '{name}': 'start_month' must be an integer in range [1, 12] or -1")
            flag = False

        number_of_years = parse_strict_int(item.get("number_of_years"))
        if number_of_years is None or (number_of_years != -1 and number_of_years < 1):
            model_logger.error(f"Scenario '{name}': 'number_of_years' must be a positive integer (>= 1) or -1")
            flag = False

    return scenarios_list, flag


def validate_nodes(nodes_dict, scenarios_list, model_logger):
    flag = True
    scenario_nodes = {s: [] for s in scenarios_list}

    node_names = []
    for item in nodes_dict.values():
        name = item["name"]
        if name in node_names:
            model_logger.error(f"Duplicate node name '{name}'")
            flag = False
        node_names.append(name)

        scenarios = parse_comma_separated(item["scenarios"])
        if scenarios == ["all"]:
            for scenario in scenario_nodes.keys():
                scenario_nodes[scenario].append(name)
        else:
            for scenario in scenarios:
                if scenario not in scenarios_list:
                    model_logger.error(f"Scenario '{scenario}' of node '{name}' not in scenarios.csv")
                    flag = False

                scenario_nodes[scenario].append(name)

        if not validate_range(item["internal_loss"], 0, 1):
            model_logger.error(f"'internal_loss' of node '{name}' must be float in range [0,1]")
            flag = False

    return scenario_nodes, flag


def validate_fuels(fuels_dict, scenarios_list, model_logger):
    flag = True
    scenario_fuels = {scenario: [] for scenario in scenarios_list}

    for idx, item in fuels_dict.items():
        if not validate_range(item["emissions"], 0):
            model_logger.error("'emissions' must be float greater than or equal to 0")
            flag = False

        if not validate_range(item["cost"], 0):
            model_logger.error("'cost' must be float greater than or equal to 0")
            flag = False

        scenarios = parse_list(item["scenarios"])
        if scenarios == ["all"]:
            for scenario in scenarios_list:
                scenario_fuels[scenario].append(item["name"])
        else:
            for scenario in scenarios:
                if scenario in scenarios_list:
                    scenario_fuels[scenario].append(item["name"])
                else:
                    model_logger.warning(f"scenario '{scenario}' for fuel.id {idx} not defined in scenarios.csv")

    return scenario_fuels, flag


def validate_lines(lines_dict, scenarios_list, scenario_nodes, model_logger):
    flag = True
    scenario_lines = {s: [] for s in scenarios_list}
    scenario_minor_lines = {s: [] for s in scenarios_list}

    for idx, item in lines_dict.items():
        numeric_fields = {
            "length": int,
            "capex": float,
            "transformer_capex": float,
            "fom": float,
            "vom": float,
            "lifetime": int,
            "discount_rate": float,
            "loss_factor": float,
            "initial_capacity": float,
            "max_build": float,
            "min_build": float,
        }

        for field, cast in numeric_fields.items():
            try:
                val = cast(item[field])
                if "discount_rate" == field:
                    if not (0 <= val <= 1):
                        raise ValueError
                else:
                    if val < 0:
                        raise ValueError
            except ValueError:
                model_logger.error(f"'{field}' must be a valid {cast.__name__} in appropriate range")
                flag = False

        if float(item["min_build"]) > float(item["max_build"]):
            model_logger.error("'min_build' must be less than or equal to 'max_build'")
            flag = False

        def _validate_line(flag):
            scenario_lines[scenario].append(item["name"])

            if any(is_nan(item[n]) for n in ["node_start", "node_end"]):
                scenario_minor_lines[scenario].append(item["name"])

            for endpoint in ["node_start", "node_end"]:
                node_val = item[endpoint]
                if (node_val not in scenario_nodes[scenario]) and not is_nan(node_val):
                    model_logger.error(
                        f"'{endpoint}' {node_val} for line {item['name']} is not defined in scenario '{scenario}'"
                    )
                    return False
            return flag

        scenarios = parse_list(item["scenarios"])
        if scenarios == ["all"]:
            for scenario in scenarios_list:
                flag = _validate_line(flag)
        else:
            for scenario in scenarios:
                if scenario in scenarios_list:
                    flag = _validate_line(flag)
                else:
                    model_logger.warning(f"scenario '{scenario}' for line.id {idx} not defined in scenarios.csv")

    return scenario_lines, scenario_minor_lines, flag


def validate_generators(generators_dict, scenarios_list, scenario_fuels, scenario_lines, scenario_nodes, model_logger):
    flag = True
    scenario_generators = {s: [] for s in scenarios_list}
    scenario_baseload = {s: [] for s in scenarios_list}

    for idx, item in generators_dict.items():
        for field in [
            "capex",
            "fom",
            "vom",
            "heat_rate_base",
            "heat_rate_incr",
            "initial_capacity",
            "max_build",
            "min_build",
        ]:
            if not validate_range(item[field], 0):
                model_logger.error(f"'{field}' must be float greater than or equal to 0")
                flag = False

        if not validate_range(item["discount_rate"], 0, 1):
            model_logger.error("'discount_rate' must be float in range [0,1]")
            flag = False

        if "is_baseload" in item and not validate_bool(item["is_baseload"]):
            model_logger.error(f"'is_baseload' for generator {item['name']} must be boolean")
            flag = False

        for bounded_frac in ["min_operating", "availability"]:
            if bounded_frac in item and not validate_range(item[bounded_frac], 0, 1):
                model_logger.error(f"'{bounded_frac}' for generator {item['name']} must be float in range [0,1]")
                flag = False

        if float(item["min_build"]) > float(item["max_build"]):
            model_logger.error("'min_build' must be less than or equal to 'max_build'")
            flag = False

        def _validate_generator(flag):
            if item["name"] in scenario_generators[scenario]:
                model_logger.error(f"Duplicate generator name '{item['name']}' in scenario {scenario}")
                flag = False
            else:
                scenario_generators[scenario].append(item["name"])

            if item["unit_type"] == "baseload":
                scenario_baseload[scenario].append(item["name"])

            if item["node"] not in scenario_nodes[scenario]:
                model_logger.error(
                    f"'node' {item['node']} for generator {item['name']} is not defined in scenario {scenario}"
                )
                flag = False

            if item["fuel"] not in scenario_fuels[scenario]:
                model_logger.error(
                    f"'fuel' {item['fuel']} for generator {item['name']} is not defined in scenario {scenario}"
                )
                flag = False

            if item["line"] not in scenario_lines[scenario]:
                model_logger.error(
                    f"'line' {item['line']} for generator {item['name']} is not defined in scenario {scenario}"
                )
                flag = False
            return flag

        scenarios = parse_list(item["scenarios"])
        if scenarios == ["all"]:
            for scenario in scenarios_list:
                flag = _validate_generator(flag)
        else:
            for scenario in scenarios:
                if scenario in scenarios_list:
                    flag = _validate_generator(flag)
                else:
                    model_logger.warning(
                        f"scenario '{scenario}' for generator.id {idx} not defined in scenarios.csv"
                    )

    return scenario_generators, scenario_baseload, flag


def validate_storages(storages_dict, scenarios_list, scenario_nodes, scenario_lines, model_logger):
    flag = True
    scenario_storages = {s: [] for s in scenarios_list}

    for idx, item in storages_dict.items():
        for field in [
            "capex_p",
            "capex_e",
            "fom",
            "vom",
            "initial_cha_capacity",
            "initial_discha_capacity",
            "initial_energy_capacity",
            "max_build_p",
            "min_build_p",
            "max_build_e",
            "min_build_e",
        ]:
            if not validate_range(item[field], 0):
                model_logger.error(f"'{field}' must be float >= 0")
                flag = False

        for bounded in [("min_build_p", "max_build_p"), ("min_build_e", "max_build_e")]:
            if float(item[bounded[0]]) > float(item[bounded[1]]):
                model_logger.error(f"'{bounded[0]}' must be <= '{bounded[1]}'")
                flag = False

        for field in ["lifetime", "duration"]:
            if int(item[field]) < 0:
                model_logger.error(f"'{field}' must be int >= 0")
                flag = False

        for efficiency in ["charge_efficiency", "discharge_efficiency"]:
            if not validate_range(item[efficiency], 0, 1):
                model_logger.error(f"'{efficiency}' must be float in [0,1]")
                flag = False

        if not validate_range(item["discount_rate"], 0, 1):
            model_logger.error(f"'{item['discount_rate']}' must be float in [0,1]")
            flag = False

        if "initial_soc" in item and not validate_range(item["initial_soc"], 0, 1):
            model_logger.error(f"'initial_soc' for storage {item['name']} must be float in [0,1]")
            flag = False

        def _validate_storage(flag):
            if item["name"] in scenario_storages[scenario]:
                model_logger.error(f"Duplicate storage name '{item['name']}' in scenario {scenario}")
                flag = False
            else:
                scenario_storages[scenario].append(item["name"])

            if item["node"] not in scenario_nodes[scenario]:
                model_logger.error(
                    f"'node' {item['node']} for storage {item['name']} is not defined in scenario {scenario}"
                )
                flag = False

            if item["line"] not in scenario_lines[scenario]:
                model_logger.error(
                    f"'line' {item['line']} for storage {item['name']} is not defined in scenario {scenario}"
                )
                flag = False
            return flag

        scenarios = parse_list(item["scenarios"])
        if scenarios == ["all"]:
            for scenario in scenarios_list:
                flag = _validate_storage(flag)
        else:
            for scenario in scenarios:
                if scenario in scenarios_list:
                    flag = _validate_storage(flag)
                else:
                    model_logger.warning(f"scenario '{scenario}' for storage.id {idx} not defined in scenarios.csv")

    return scenario_storages, flag


def validate_initial_guess(
    x0s_dict,
    scenarios_list,
    model_logger,
):
    flag = True
    initial_guess_scenarios = []

    for item in x0s_dict.values():
        scenario = item["scenario"].lower()

        if scenario not in scenarios_list:
            model_logger.warning(f"scenario '{scenario}' in initial_guess.csv not defined in scenarios.csv")

        initial_guess_scenarios.append(scenario)

    for scenario in scenarios_list:
        if scenario not in initial_guess_scenarios:
            model_logger.error(f"scenario '{scenario}' is defined in scenarios.csv but missing from initial_guess.csv")
            flag = False

    return flag


def validate_datafiles_config(scenario_filenames, scenario_datafile_types, model_logger, datafiles_directory: str):
    valid_types = {"demand", "generation", "reservoir_inflow", "flexible_annual_limit", "inflow", "fuel_constraint"}
    all_filenames = set(os.listdir(datafiles_directory))
    flag = True

    for fn in scenario_filenames:
        if fn not in all_filenames:
            model_logger.error(f"Missing file data/{fn}")
            flag = False

    for dtype in scenario_datafile_types:
        if not dtype or dtype not in valid_types:
            model_logger.error(f"Invalid or missing datafile_type '{dtype}'")
            flag = False

    return flag


def validate_config(model_data) -> bool:
    config_flag = True
    model_logger = model_data.logger

    if not validate_model_config(model_data.config, model_logger):
        model_logger.error("config.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("config.csv validated!")

    scenarios_list, flag = validate_scenarios(model_data.scenarios, model_logger)
    if not flag:
        model_logger.error("scenarios.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("scenarios.csv validated!")

    scenario_nodes, flag = validate_nodes(model_data.nodes, scenarios_list, model_logger)
    if not flag:
        model_logger.error("nodes.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("nodes.csv validated!")

    scenario_fuels, flag = validate_fuels(model_data.fuels, scenarios_list, model_logger)
    if not flag:
        model_logger.error("fuels.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("fuels.csv validated!")

    scenario_lines, scenario_minor_lines, flag = validate_lines(
        model_data.lines, scenarios_list, scenario_nodes, model_logger
    )
    if not flag:
        model_logger.error("lines.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("lines.csv validated!")

    scenario_generators, scenario_baseload, flag = validate_generators(
        model_data.generators, scenarios_list, scenario_fuels, scenario_lines, scenario_nodes, model_logger
    )
    if not flag:
        model_logger.error("generators.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("generators.csv validated!")

    scenario_storages, flag = validate_storages(
        model_data.storages, scenarios_list, scenario_nodes, scenario_lines, model_logger
    )
    if not flag:
        model_logger.error("storages.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("storages.csv validated!")

    if not validate_initial_guess(
        model_data.x0s,
        scenarios_list,
        model_logger,
    ):
        model_logger.error("initial_guess.csv contains errors.")
        config_flag = False
    else:
        model_logger.info("initial_guess.csv validated!")

    return config_flag


def validate_data(all_datafiles, scenario_name, model_logger, datafiles_directory: str):
    flag = True
    scenario_filenames = []
    scenario_datafile_types = []

    for item in all_datafiles.values():
        scenario_list = parse_comma_separated(item["scenarios"])
        if scenario_name in scenario_list:
            scenario_filenames.append(item["filename"])
            scenario_datafile_types.append(item["datafile_type"])

    if not validate_datafiles_config(scenario_filenames, scenario_datafile_types, model_logger, datafiles_directory):
        model_logger.error(f"datafiles.csv contains errors for scenario {scenario_name}.")
        flag = False
    else:
        model_logger.info(f"datafiles.csv validated for scenario {scenario_name}!")

    return flag
