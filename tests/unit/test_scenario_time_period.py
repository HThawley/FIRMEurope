import logging
from types import SimpleNamespace

import numpy as np
import pytest

from firm_ce.analysis.behaviour_calc import BehaviourAnalyzer, DAYS_NON_LEAP
from firm_ce.analysis.mga4all import MGA4AllExporter
from firm_ce.common.exceptions import ValidationError
from firm_ce.io.config_validation import validate_scenarios
from firm_ce.io.data_model import ModelData
from firm_ce.io.traces import peek_scenario_data_bounds, select_datafile, trim_with_period
from firm_ce.system.config import ModelConfig
from firm_ce.system.parameters import construct_ScenarioParameters_object, resolve_scenario_period
from firm_ce.system.scenario import Scenario


def _make_dummy_logger():
    logger = logging.getLogger("test_scenario_time_period")
    logger.handlers.clear()
    logger.addHandler(logging.NullHandler())
    return logger


def _make_multiyear_hourly_datafile(years=(2009, 2010, 2011)):
    year_list, month_list, day_list, val_list = [], [], [], []
    counter = 0.0
    for yr in years:
        for m_idx, n_days in enumerate(DAYS_NON_LEAP):
            month = m_idx + 1
            for d in range(1, n_days + 1):
                for _h in range(24):
                    year_list.append(yr)
                    month_list.append(month)
                    day_list.append(d)
                    val_list.append(counter)
                    counter += 1.0

    return SimpleNamespace(
        name="synthetic_load.csv",
        type="demand",
        units="GW",
        data={
            "year": np.array(year_list, dtype=np.int64),
            "month": np.array(month_list, dtype=np.int64),
            "day": np.array(day_list, dtype=np.int64),
            "n0": np.array(val_list, dtype=np.float64),
        },
    )


def _make_annual_fuel_datafile(years=(2009, 2010, 2011)):
    return SimpleNamespace(
        name="synthetic_fuel.csv",
        type="fuel_constraint",
        units="GWh",
        data={
            "year": np.array(years, dtype=np.int64),
            "biomass": np.array([100.0 + idx for idx in range(len(years))], dtype=np.float64),
        },
    )


def test_validate_scenarios_accepts_valid_integers():
    scenarios = {
        0: {
            "scenario_name": "may_hydro_year",
            "resolution": 1,
            "allowance": 0.00002,
            "start_year": 2009,
            "start_month": 5,
            "number_of_years": 2,
        },
        1: {
            "scenario_name": "float_upcast_int",
            "resolution": 1.0,
            "allowance": 0.0,
            "start_year": 2010.0,
            "start_month": 1.0,
            "number_of_years": 1.0,
        },
        2: {
            "scenario_name": "auto_sentinels",
            "resolution": 1,
            "allowance": 0.00002,
            "start_year": -1,
            "start_month": -1,
            "number_of_years": -1,
        },
    }
    names, ok = validate_scenarios(scenarios, _make_dummy_logger())
    assert ok is True
    assert names == ["may_hydro_year", "float_upcast_int", "auto_sentinels"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"number_of_years": 1.5},
        {"number_of_years": "1.5"},
        {"number_of_years": -1.5},
        {"number_of_years": 0},
        {"number_of_years": -2},
        {"number_of_years": True},
        {"start_month": 0},
        {"start_month": -2},
        {"start_month": 13},
        {"start_month": 5.5},
        {"start_year": 0},
        {"start_year": -2},
        {"start_year": "2010.5"},
        {"start_year": np.nan},
    ],
)
def test_validate_scenarios_rejects_non_integer_or_out_of_range(overrides):
    base = {
        "scenario_name": "bad_scen",
        "resolution": 1,
        "allowance": 0.00002,
        "start_year": 2010,
        "start_month": 5,
        "number_of_years": 1,
    }
    base.update(overrides)
    _names, ok = validate_scenarios({0: base}, _make_dummy_logger())
    assert ok is False


def test_construct_scenario_parameters_may_start():
    scen_dict = {
        "resolution": "1",
        "allowance": "0.00002",
        "start_year": "2009",
        "start_month": "5",
        "number_of_years": "2",
    }
    params = construct_ScenarioParameters_object(scen_dict, node_count=3)

    assert int(params.start_year) == 2009
    assert int(params.start_month) == 5
    assert int(params.first_year) == 2009
    assert int(params.final_year) == 2010
    assert int(params.year_count) == 2
    assert int(params.intervals_count) == 2 * 8760
    assert list(params.year_first_t) == [0, 8760]
    assert int(params.year_of_interval[0]) == 0
    assert int(params.year_of_interval[8759]) == 0
    assert int(params.year_of_interval[8760]) == 1
    assert int(params.year_of_interval[-1]) == 1


def test_select_datafile_slices_may_to_april_window_and_annual_fuels():
    ts_df = _make_multiyear_hourly_datafile(years=(2009, 2010, 2011))
    fuel_df = _make_annual_fuel_datafile(years=(2009, 2010, 2011))
    datafiles = {"ts": ts_df, "fuel": fuel_df}

    # Jan-Apr 2009 has (31 + 28 + 31 + 30) * 24 = 120 * 24 = 2880 hours
    may_offset = 120 * 24

    sliced = select_datafile("demand", "n0", datafiles, period=(2009, 5, 1))
    assert len(sliced) == 8760
    assert sliced[0] == pytest.approx(float(may_offset))
    assert sliced[-1] == pytest.approx(float(may_offset + 8760 - 1))

    sliced_2yr = select_datafile("demand", "n0", datafiles, period=(2009, 5, 2))
    assert len(sliced_2yr) == 2 * 8760
    assert sliced_2yr[0] == pytest.approx(float(may_offset))
    assert sliced_2yr[-1] == pytest.approx(float(may_offset + 2 * 8760 - 1))

    fuels = select_datafile("fuel_constraint", "biomass", datafiles, period=(2009, 5, 2))
    assert np.allclose(fuels, [100.0, 101.0])


def test_select_datafile_raises_when_period_exceeds_available_months():
    ts_df = _make_multiyear_hourly_datafile(years=(2009, 2010))
    datafiles = {"ts": ts_df}

    # May 2010 for 1 year requires May 2010 .. Apr 2011, but data ends Dec 2010
    with pytest.raises(ValidationError, match="does not cover requested period 2010-05 to 2011-04"):
        select_datafile("demand", "n0", datafiles, period=(2010, 5, 1))


def test_trim_with_period_helper():
    years = np.array([2010, 2010, 2011, 2011])
    months = np.array([4, 5, 4, 5])
    vals = np.array([10.0, 20.0, 30.0, 40.0])
    out = trim_with_period(vals, years, months, (2010, 5, 1))
    assert np.allclose(out, [20.0, 30.0])


def test_calendar_and_timestamp_builders_respect_start_month():
    static = SimpleNamespace(
        resolution=1.0,
        intervals_count=8760,
        start_year=2010,
        start_month=5,
        first_year=2010,
        final_year=2010,
        year_count=1,
        year_first_t=np.array([0], dtype=int),
        year_of_interval=np.zeros(8760, dtype=int),
    )

    # Verify MGA4AllExporter timestamp rollout across Dec -> Jan boundary
    exporter = object.__new__(MGA4AllExporter)
    exporter.static = static
    exporter.resolution = 1.0
    ts = exporter._build_full_timestamps()

    assert len(ts) == 8760
    assert ts[0] == "01/05/2010 00:00"
    # May..Dec has 31+30+31+31+30+31+31+31 = 245 days = 5880 hours
    assert ts[5880 - 1] == "31/12/2010 23:00"
    assert ts[5880] == "01/01/2011 00:00"
    assert ts[-1] == "30/04/2011 23:00"

    # Verify BehaviourAnalyzer month_of_interval mapping
    beh = object.__new__(BehaviourAnalyzer)
    beh.static = static
    beh.resolution = 1.0
    beh.intervals_count = 8760
    beh.start_year = 2010
    beh.start_month = 5
    beh.first_year = 2010
    beh.year_count = 1
    months, _tod, _hrs = beh._build_calendar_arrays()

    assert int(months[0]) == 5
    assert int(months[5880 - 1]) == 12
    assert int(months[5880]) == 1
    assert int(months[-1]) == 4


def test_resolve_scenario_period_sentinel_combinations():
    # Data covers 1982-01 through 2016-12, annual fuel 1982..2016
    bounds_jan = (1982 * 12 + 0, 2016 * 12 + 11, 1982, 2016)

    assert resolve_scenario_period(-1, -1, -1, bounds_jan) == (1982, 1, 35)
    assert resolve_scenario_period(-1, 5, -1, bounds_jan) == (1982, 5, 34)
    assert resolve_scenario_period(-1, 5, 1, bounds_jan) == (1982, 5, 1)
    assert resolve_scenario_period(2007, -1, -1, bounds_jan) == (2007, 1, 10)
    assert resolve_scenario_period(2007, 5, -1, bounds_jan) == (2007, 5, 9)

    # Mid-year dataset starting 1982-07 through 2016-12
    bounds_jul = (1982 * 12 + 6, 2016 * 12 + 11, 1982, 2016)
    assert resolve_scenario_period(-1, -1, -1, bounds_jul) == (1982, 7, 34)
    assert resolve_scenario_period(-1, 5, -1, bounds_jul) == (1983, 5, 33)
    assert resolve_scenario_period(1982, -1, 1, bounds_jul) == (1982, 7, 1)
    assert resolve_scenario_period(1985, -1, 1, bounds_jul) == (1985, 1, 1)

    # Fewer than 12 months remaining from 2016-05 -> error
    with pytest.raises(ValidationError, match="cannot fit at least 1 complete year"):
        resolve_scenario_period(2016, 5, -1, bounds_jan)


def test_repo_config_validates_and_resolves_sentinels(tmp_path):
    md = ModelData("inputs/config", "inputs/data")
    md.logger = _make_dummy_logger()
    md.results_dir = str(tmp_path)
    assert md.validate() is True

    bounds = peek_scenario_data_bounds(md.datafiles, "7percent", "inputs/data")
    assert bounds == (1982 * 12 + 0, 2016 * 12 + 11, 1982, 2016)

    cfg = ModelConfig(md.config)
    for scen_id, scen_row in md.scenarios.items():
        scen = Scenario(md, cfg, scen_id)
        exp_yr, exp_mo, exp_nyr = resolve_scenario_period(
            int(scen_row["start_year"]),
            int(scen_row["start_month"]),
            int(scen_row["number_of_years"]),
            bounds,
        )
        assert int(scen.static.start_year) == exp_yr
        assert int(scen.static.start_month) == exp_mo
        assert int(scen.static.year_count) == exp_nyr
        assert int(scen.static.intervals_count) == exp_nyr * 8760
