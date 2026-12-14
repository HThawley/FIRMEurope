# type: ignore
import calendar
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from firm_ce.common.constants import JIT_ENABLED, LEAPDAYS
from firm_ce.common.exceptions import ValidationError
from firm_ce.common.jit_overload import jitclass
from firm_ce.common.typing import nbfloat, nbintp, npfloat, npint, npintp

if JIT_ENABLED:
    scenario_parameters_spec = [
        ("resolution", nbfloat),
        ("allowance", nbfloat),
        ("start_year", nbintp),
        ("start_month", nbintp),
        ("first_year", nbintp),
        ("final_year", nbintp),
        ("year_count", nbintp),
        ("leap_year_count", nbintp),
        ("year_first_t", nbintp[:]),
        ("year_of_interval", nbintp[:]),
        ("intervals_count", nbintp),
        ("node_count", nbintp),
        ("fom_scalar", nbfloat),
        ("year_float", nbfloat),
        ("year_energy_demand", nbfloat[:]),
        ("mean_annual_demand_mwh", nbfloat),
        ("demand_sum_mwh", nbfloat),
    ]
else:
    scenario_parameters_spec = []


@jitclass(scenario_parameters_spec)
class ScenarioParameters:
    def __init__(
        self,
        resolution: nbfloat,
        allowance: nbfloat,
        start_year: nbintp,
        start_month: nbintp,
        year_count: nbintp,
        leap_year_count: nbintp,
        year_first_t: nbintp[:],
        year_of_interval: nbintp[:],
        intervals_count: nbintp,
        node_count: nbintp,
    ):
        self.resolution = resolution  # length of time interval in hours
        self.allowance = allowance  # % annual demand allowed as unserved energy
        self.start_year = start_year  # YYYY of horizon start
        self.start_month = start_month  # MM (1..12) of horizon start
        self.first_year = start_year  # first simulation-year label
        self.final_year = start_year + year_count - 1  # final simulation-year label
        self.year_count = year_count
        self.leap_year_count = leap_year_count if LEAPDAYS else 0
        self.year_first_t = year_first_t
        self.year_of_interval = year_of_interval
        self.intervals_count = intervals_count
        self.node_count = node_count
        if LEAPDAYS:
            self.fom_scalar = (
                year_count + leap_year_count / 365
            ) / year_count  # Scale average annual fom to account for leap days for PLEXOS consistency
        else:
            self.fom_scalar = 1.0
        self.year_float = self.year_count * self.fom_scalar
        self.year_energy_demand = np.zeros(self.year_count, dtype=npfloat)
        self.mean_annual_demand_mwh = 0.0
        self.demand_sum_mwh = 0.0


if JIT_ENABLED:
    ScenarioParameters_InstanceType = ScenarioParameters.class_type.instance_type
else:
    ScenarioParameters_InstanceType = ScenarioParameters


def determine_interval_parameters(
    start_year: int,
    start_month: int,
    year_count: int,
    resolution: float,
) -> Tuple[int, NDArray, int]:
    """
    Calculate parameters associated with time intervals across `year_count` 12-month
    simulation years starting at `(start_year, start_month)`, accounting for leap years.
    """
    year_first_t = np.zeros(year_count, dtype=npintp)

    leap_days = 0
    for i in range(year_count):
        first_t = int(i * (8760 // resolution))

        if LEAPDAYS:
            year_first_t[i] = first_t + int(leap_days * (24 // resolution))
            feb_year = (start_year + i) if start_month <= 2 else (start_year + i + 1)
            if calendar.isleap(feb_year):
                leap_days += 1
        else:
            year_first_t[i] = first_t

    hours_total = year_count * 8760 + leap_days * 24
    intervals_count = int(hours_total // resolution)

    return leap_days, year_first_t, intervals_count


def determine_year_of_interval(
    year_first_t: NDArray,
    intervals_count: int,
) -> NDArray:
    """
    Maps each time interval to its zero-indexed simulation year, using the
    year-boundary markers computed in `determine_interval_parameters`.
    """
    t_indices = np.arange(intervals_count)
    year_of_interval = np.searchsorted(year_first_t, t_indices, side="right") - 1

    return year_of_interval.astype(npintp)


def resolve_scenario_period(
    start_year: int,
    start_month: int,
    number_of_years: int,
    data_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[int, int, int]:
    """
    Resolves `-1` auto/all sentinels in `(start_year, start_month, number_of_years)` against
    available datafile bounds `(ts_min_ym, ts_max_ym, ann_min_year, ann_max_year)`.
    """
    if start_year != -1 and start_month != -1 and number_of_years != -1:
        return start_year, start_month, number_of_years

    if data_bounds is None:
        raise ValidationError("Cannot resolve '-1' time-period sentinel without datafile date bounds.")

    ts_min_ym, ts_max_ym, ann_min_year, ann_max_year = data_bounds
    if ts_min_ym is None or ts_max_ym is None:
        if ann_min_year is not None and ann_max_year is not None:
            ts_min_ym = ann_min_year * 12
            ts_max_ym = ann_max_year * 12 + 11
        else:
            raise ValidationError("Cannot resolve '-1' time-period sentinel: no datafiles found for scenario.")

    eff_min_ym = ts_min_ym
    if ann_min_year is not None and ann_min_year * 12 > eff_min_ym:
        eff_min_ym = ann_min_year * 12

    min_yr, min_m0 = divmod(eff_min_ym, 12)
    min_mo = min_m0 + 1
    max_yr, max_m0 = divmod(ts_max_ym, 12)
    max_mo = max_m0 + 1

    if start_year == -1 and start_month == -1:
        res_year, res_month = min_yr, min_mo
    elif start_year == -1:
        res_month = start_month
        res_year = min_yr if min_mo <= res_month else (min_yr + 1)
    elif start_month == -1:
        res_year = start_year
        if res_year < min_yr or res_year > max_yr:
            raise ValidationError(
                f"Requested start_year={res_year} is outside available data range "
                f"({min_yr:04d}-{min_mo:02d} to {max_yr:04d}-{max_mo:02d})."
            )
        res_month = min_mo if res_year == min_yr else 1
    else:
        res_year, res_month = start_year, start_month

    if number_of_years == -1:
        start_ym = res_year * 12 + (res_month - 1)
        if start_ym < eff_min_ym:
            raise ValidationError(
                f"Resolved start date {res_year:04d}-{res_month:02d} precedes available data start "
                f"{min_yr:04d}-{min_mo:02d}."
            )
        avail_months = ts_max_ym - start_ym + 1
        max_ts_years = avail_months // 12
        if ann_max_year is not None:
            max_ann_years = ann_max_year - res_year + 1
            res_years = min(max_ts_years, max_ann_years)
        else:
            res_years = max_ts_years

        if res_years < 1:
            raise ValidationError(
                f"Available data ({min_yr:04d}-{min_mo:02d} to {max_yr:04d}-{max_mo:02d}) "
                f"cannot fit at least 1 complete year starting from {res_year:04d}-{res_month:02d}."
            )
    else:
        res_years = number_of_years

    return res_year, res_month, res_years


def construct_ScenarioParameters_object(
    scenario_data_dict: Dict[str, str],
    node_count: int,
    limit_timesteps: int = None,
    interval_aggregation: int = 1,
    data_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> ScenarioParameters_InstanceType:
    """
    Initialises a static ScenarioParameters jitclass instance from scenario config data.
    """
    resolution = float(scenario_data_dict.get("resolution", 0.0))
    allowance = float(scenario_data_dict.get("allowance", 0.0))

    raw_start_year = int(float(scenario_data_dict.get("start_year", -1)))
    raw_start_month = int(float(scenario_data_dict.get("start_month", -1)))
    raw_number_of_years = int(float(scenario_data_dict.get("number_of_years", -1)))
    start_year, start_month, number_of_years = resolve_scenario_period(
        raw_start_year, raw_start_month, raw_number_of_years, data_bounds=data_bounds
    )

    if limit_timesteps is not None:
        intervals_count = limit_timesteps
        year_count = int(intervals_count * resolution // 8759 + 1)
        leap_year_count, year_first_t, _ = determine_interval_parameters(
            start_year,
            start_month,
            year_count,
            resolution,
        )
        year_first_t = year_first_t[year_first_t < limit_timesteps]
        year_count = max(1, len(year_first_t))
    else:
        year_count = number_of_years
        leap_year_count, year_first_t, intervals_count = determine_interval_parameters(
            start_year,
            start_month,
            year_count,
            resolution,
        )

    if interval_aggregation > 1:
        resolution = resolution * interval_aggregation
        intervals_count = int(np.ceil(intervals_count / interval_aggregation))
        year_first_t = year_first_t // interval_aggregation

    year_of_interval = determine_year_of_interval(year_first_t, intervals_count)

    return ScenarioParameters(
        npfloat(resolution),
        npfloat(allowance),
        npintp(start_year),
        npintp(start_month),
        npint(year_count),
        npint(leap_year_count),
        npintp(year_first_t),
        npintp(year_of_interval),
        npint(intervals_count),
        npint(node_count),
    )
