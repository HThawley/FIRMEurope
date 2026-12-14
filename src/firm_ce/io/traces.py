# type: ignore
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from firm_ce.common.constants import LEAPDAYS
from firm_ce.common.exceptions import ValidationError
from firm_ce.common.helpers import parse_comma_separated
from firm_ce.common.typing import npfloat
from firm_ce.io.file_manager import DataFile
from firm_ce.scalar.entities.components import Fleet_InstanceType
from firm_ce.scalar.entities.topology import Network_InstanceType
from firm_ce.scalar.methods import fuel_m, generator_m, node_m, storage_m


unit_multiples = {
    "C": 1.0,  # CF - capacity factor
    "c": 1.0,  # CF - capacity factor
    "-": 1.0,  # unitless (capacity factor)
    "G": 1.0,  # maths will be done in GW|GWh
    "M": 0.001,
    "k": 0.000_001,
    "T": 1000.0,
}


def aggregate_trace(trace: np.ndarray, factor: int, method: str) -> np.ndarray:
    """
    Aggregates a 1D time-series array by a given integer factor.
    """
    if factor <= 1:
        return trace

    n_full = len(trace) // factor
    remainder = len(trace) % factor

    # Fast path for perfect divisibility
    if remainder == 0:
        reshaped = trace.reshape(-1, factor)
        if method == "mean":
            return reshaped.mean(axis=1)
        elif method == "sum":
            return reshaped.sum(axis=1)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    # Handle non-divisible traces
    full_part = trace[: n_full * factor].reshape(-1, factor)
    rem_part = trace[n_full * factor :]

    if method == "mean":
        agg_full = full_part.mean(axis=1)
        agg_rem = np.array([rem_part.mean()])
        return np.concatenate((agg_full, agg_rem))
    elif method == "sum":
        agg_full = full_part.sum(axis=1)
        # Scale the remainder sum to match the expected window length
        agg_rem = np.array([rem_part.sum() / remainder * factor])
        return np.concatenate((agg_full, agg_rem))
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


PeriodTuple = Tuple[int, int, int]
DataBoundsTuple = Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]

_SMALL_CSV_MAX_BYTES = 2 * 1024 * 1024


def peek_csv_date_bounds(filepath: Path, is_annual: bool = False) -> Tuple[bool, int, int]:
    """
    Rapidly inspects a CSV datafile's date coverage without loading full time-series arrays.
    Returns `(has_month, min_bound, max_bound)` where bounds are `year * 12 + (month - 1)`
    when `has_month` is True, or `year` when `has_month` is False.
    """
    filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(f"File {filepath} does not exist.")

    file_size = os.path.getsize(filepath)
    if file_size == 0:
        raise ValidationError(f"Datafile '{filepath.name}' is empty.")

    with open(filepath, "rb") as f:
        header_raw = f.readline().decode("utf-8-sig").strip()
        if not header_raw:
            raise ValidationError(f"Datafile '{filepath.name}' has an empty header.")
        raw_cols = [c.strip() for c in header_raw.split(",")]
        lower_cols = [c.lower() for c in raw_cols]

        if "year" not in lower_cols:
            raise ValidationError(f"Datafile '{filepath.name}' is missing a 'Year' column.")
        year_idx = lower_cols.index("year")
        has_month = (not is_annual) and ("month" in lower_cols)
        month_idx = lower_cols.index("month") if has_month else None

        if file_size <= _SMALL_CSV_MAX_BYTES:
            usecols = [raw_cols[year_idx]] + ([raw_cols[month_idx]] if has_month else [])
            df = pd.read_csv(filepath, usecols=usecols)
            if df.empty:
                raise ValidationError(f"Datafile '{filepath.name}' contains no data rows.")
            yrs = np.rint(df[raw_cols[year_idx]].to_numpy(dtype=np.float64)).astype(np.int64)
            if has_month:
                mos = np.rint(df[raw_cols[month_idx]].to_numpy(dtype=np.float64)).astype(np.int64)
                yms = yrs * 12 + (mos - 1)
                return True, int(yms.min()), int(yms.max())
            return False, int(yrs.min()), int(yrs.max())

        # Large chronological CSV fast-path: read first non-empty row and seek to last non-empty row
        first_line = ""
        while True:
            raw = f.readline()
            if not raw:
                raise ValidationError(f"Datafile '{filepath.name}' contains no data rows.")
            stripped = raw.strip()
            if stripped:
                first_line = stripped.decode("utf-8-sig")
                break

        chunk_size = min(file_size, 65536)
        last_line = first_line
        while True:
            f.seek(file_size - chunk_size)
            tail_bytes = f.read(chunk_size)
            non_empty = [ln.strip() for ln in tail_bytes.splitlines() if ln.strip()]
            if len(non_empty) >= 2 or chunk_size == file_size:
                last_line = non_empty[-1].decode("utf-8-sig")
                break
            chunk_size = min(file_size, chunk_size * 2)

    first_parts = first_line.split(",")
    last_parts = last_line.split(",")
    y0 = int(float(first_parts[year_idx]))
    y1 = int(float(last_parts[year_idx]))
    if has_month:
        m0 = int(float(first_parts[month_idx]))
        m1 = int(float(last_parts[month_idx]))
        ym0 = y0 * 12 + (m0 - 1)
        ym1 = y1 * 12 + (m1 - 1)
        return True, min(ym0, ym1), max(ym0, ym1)
    return False, min(y0, y1), max(y0, y1)


def peek_scenario_data_bounds(
    datafiles_cfg: Dict[str, Dict[str, str]],
    scenario_name: str,
    data_directory: str,
    cache: Optional[Dict[Tuple[str, bool], Tuple[bool, int, int]]] = None,
) -> DataBoundsTuple:
    """
    Computes the common available date intersection `(ts_min_ym, ts_max_ym, ann_min_year, ann_max_year)`
    across all datafiles active for `scenario_name`.
    """
    scen_key = scenario_name.lower()
    ts_min_ym: Optional[int] = None
    ts_max_ym: Optional[int] = None
    ann_min_year: Optional[int] = None
    ann_max_year: Optional[int] = None

    for item in datafiles_cfg.values():
        scenarios = parse_comma_separated(item["scenarios"])
        if scen_key not in scenarios and scenarios != ["all"]:
            continue

        dtype = str(item.get("datafile_type", "")).lower()
        is_annual = dtype in ("fuel_constraint", "flexible_annual_limit")
        filepath = Path(data_directory).joinpath(item["filename"])
        cache_key = (str(filepath), is_annual)

        if cache is not None and cache_key in cache:
            has_month, b_min, b_max = cache[cache_key]
        else:
            has_month, b_min, b_max = peek_csv_date_bounds(filepath, is_annual=is_annual)
            if cache is not None:
                cache[cache_key] = (has_month, b_min, b_max)

        if has_month:
            ts_min_ym = b_min if ts_min_ym is None else max(ts_min_ym, b_min)
            ts_max_ym = b_max if ts_max_ym is None else min(ts_max_ym, b_max)
        else:
            ann_min_year = b_min if ann_min_year is None else max(ann_min_year, b_min)
            ann_max_year = b_max if ann_max_year is None else min(ann_max_year, b_max)

    return ts_min_ym, ts_max_ym, ann_min_year, ann_max_year


def _as_int64(arr: NDArray) -> NDArray[np.int64]:
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    return np.rint(arr).astype(np.int64)


def _format_ym(ym: int) -> str:
    yr, m0 = divmod(int(ym), 12)
    return f"{yr:04d}-{m0 + 1:02d}"


def _get_datafile_period_mask(
    datafile: DataFile,
    period: Optional[PeriodTuple],
    is_annual: bool,
    limit_timesteps: Optional[int],
) -> Optional[NDArray[np.bool_]]:
    if period is None:
        return None

    cache = getattr(datafile, "_period_mask_cache", None)
    if cache is None:
        cache = {}
        datafile._period_mask_cache = cache

    cache_key = (period, is_annual, limit_timesteps is not None)
    if cache_key in cache:
        return cache[cache_key]

    start_year, start_month, number_of_years = period
    year_trace = _as_int64(datafile.data["year"])

    if is_annual or "month" not in datafile.data:
        end_year_excl = start_year + number_of_years
        mask = (year_trace >= start_year) & (year_trace < end_year_excl)
        matched = int(mask.sum())
        if matched != number_of_years:
            avail = (
                f"{int(year_trace.min())}..{int(year_trace.max())}"
                if year_trace.size > 0
                else "empty"
            )
            raise ValidationError(
                f"Annual datafile '{datafile.name}' does not cover requested simulation years "
                f"{start_year}..{end_year_excl - 1} (expected {number_of_years} entries, matched {matched}; "
                f"available: {avail})."
            )
        cache[cache_key] = mask
        return mask

    month_trace = _as_int64(datafile.data["month"])
    start_ym = start_year * 12 + (start_month - 1)
    end_ym = start_ym + number_of_years * 12
    trace_ym = year_trace * 12 + (month_trace - 1)

    if limit_timesteps is not None:
        if trace_ym.size == 0 or int(trace_ym.max()) < start_ym:
            avail = (
                f"{_format_ym(trace_ym.min())} to {_format_ym(trace_ym.max())}"
                if trace_ym.size > 0
                else "empty"
            )
            raise ValidationError(
                f"Datafile '{datafile.name}' does not contain start date {_format_ym(start_ym)} "
                f"(available: {avail})."
            )
        mask = trace_ym >= start_ym
    else:
        if trace_ym.size == 0 or int(trace_ym.min()) > start_ym or int(trace_ym.max()) < (end_ym - 1):
            avail = (
                f"{_format_ym(trace_ym.min())} to {_format_ym(trace_ym.max())}"
                if trace_ym.size > 0
                else "empty"
            )
            raise ValidationError(
                f"Datafile '{datafile.name}' does not cover requested period "
                f"{_format_ym(start_ym)} to {_format_ym(end_ym - 1)} (available: {avail})."
            )
        mask = (trace_ym >= start_ym) & (trace_ym < end_ym)

    if not LEAPDAYS and "day" in datafile.data:
        day_trace = _as_int64(datafile.data["day"])
        mask = mask & ~((month_trace == 2) & (day_trace == 29))

    cache[cache_key] = mask
    return mask


def select_datafile(
    datafile_type: str,
    object_name: str,
    datafiles_imported_dict: Dict[str, DataFile],
    limit_timesteps: int = None,
    period: PeriodTuple = None,
    error_on_fail: bool = True,
    interval_aggregation: int = 1,
) -> NDArray[npfloat]:
    """
    Locates and returns a data trace of a specified datafile_type associated with
    either a Generator, Storage, Fuel, or Node object based upon the object's name.
    """
    matching_datafiles = [df for df in datafiles_imported_dict.values() if df.type == datafile_type]
    is_annual = datafile_type in ("fuel_constraint", "flexible_annual_limit")

    trace = np.empty((0,), dtype=npfloat)
    for datafile in matching_datafiles:
        if object_name in datafile.data.keys():
            trace = np.array(datafile.data[object_name], dtype=npfloat)
            mask = _get_datafile_period_mask(
                datafile,
                period,
                is_annual=is_annual,
                limit_timesteps=None if is_annual else limit_timesteps,
            )
            if mask is not None:
                trace = trace[mask]

            if limit_timesteps is not None and not is_annual:
                if len(trace) < limit_timesteps:
                    raise ValidationError(
                        f"Datafile '{datafile.name}' has only {len(trace)} timesteps from requested start date, "
                        f"fewer than limit_timesteps={limit_timesteps}."
                    )
                trace = trim_with_timesteps(trace, limit_timesteps)

            trace *= unit_multiples[datafile.units[0]]

            if interval_aggregation > 1 and not is_annual:
                method = "sum" if datafile_type == "inflow" else "mean"
                trace = aggregate_trace(trace, interval_aggregation, method)

            return trace

    if error_on_fail:
        raise ValidationError(f"No matching datafiles: {datafile_type=}, {object_name=}")

    return trace


def trim_with_timesteps(
    data: NDArray[npfloat],
    limit_timesteps: int,
) -> NDArray[npfloat]:
    """
    Trims the data array to only include the first `limit_timesteps` entries.
    """
    return data[:limit_timesteps]


def trim_with_period(
    data: NDArray[npfloat],
    year_trace: NDArray,
    month_trace: Optional[NDArray],
    period: PeriodTuple,
    day_trace: Optional[NDArray] = None,
) -> NDArray[npfloat]:
    """
    Trims a 1D data array to `[start_year-start_month, (start_year + number_of_years)-start_month)`.
    If `month_trace` is None, treats `data` as an annual series over `[start_year, start_year + number_of_years)`.
    """
    start_year, start_month, number_of_years = period
    years_i64 = _as_int64(year_trace)
    if month_trace is None:
        mask = (years_i64 >= start_year) & (years_i64 < start_year + number_of_years)
        return data[mask]

    months_i64 = _as_int64(month_trace)
    start_ym = start_year * 12 + (start_month - 1)
    end_ym = start_ym + number_of_years * 12
    trace_ym = years_i64 * 12 + (months_i64 - 1)
    mask = (trace_ym >= start_ym) & (trace_ym < end_ym)
    if not LEAPDAYS and day_trace is not None:
        days_i64 = _as_int64(day_trace)
        mask = mask & ~((months_i64 == 2) & (days_i64 == 29))
    return data[mask]


def load_datafiles_to_fuels(
    fleet: Fleet_InstanceType,
    datafiles_imported_dict: Dict[str, DataFile],
    period: PeriodTuple = None,
    interval_aggregation: int = 1,
) -> None:
    for fuel in fleet.fuels.values():
        fuel_m.load_data(
            fuel,
            select_datafile(
                "fuel_constraint",
                fuel.name,
                datafiles_imported_dict,
                None,
                period,
                interval_aggregation=interval_aggregation,
            ),
        )

    return None


def load_datafiles_to_generators(
    fleet: Fleet_InstanceType,
    datafiles_imported_dict: Dict[str, DataFile],
    resolution: float,
    limit_timesteps: int = None,
    period: PeriodTuple = None,
    interval_aggregation: int = 1,
) -> None:
    """
    Iterates through all generators in the fleet and loads their time-series data to each
    instance.
    """
    for generator in fleet.generators.values():
        generator_m.load_data(
            generator,
            select_datafile(
                "generation",
                generator.name,
                datafiles_imported_dict,
                limit_timesteps,
                period,
                not (generator.is_flexible or generator.is_baseload),
                interval_aggregation=interval_aggregation,
            ),
            resolution,
        )

    return None


def load_datafiles_to_storages(
    fleet: Fleet_InstanceType,
    datafiles_imported_dict: Dict[str, DataFile],
    limit_timesteps: int = None,
    period: PeriodTuple = None,
    interval_aggregation: int = 1,
) -> None:
    """
    Iterates through all storages in the fleet and loads their time-series data to each
    instance which takes a datafile.
    """
    for storage in fleet.storages.values():
        if storage.inflows:
            storage_m.load_data(
                storage,
                select_datafile(
                    "inflow",
                    storage.name,
                    datafiles_imported_dict,
                    limit_timesteps,
                    period,
                    interval_aggregation=interval_aggregation,
                ),
            )
    return None


def load_datafiles_to_network(
    network: Network_InstanceType,
    datafiles_imported_dict: Dict[str, DataFile],
    limit_timesteps: int = None,
    period: PeriodTuple = None,
    demand_multiple: float = 1.0,
    interval_aggregation: int = 1,
) -> None:
    """
    Iterates through all nodes in the network and loads their time-series 'demand' data to each
    instance.
    """
    for node in network.nodes.values():
        node_m.load_data(
            node,
            select_datafile(
                "demand",
                node.name,
                datafiles_imported_dict,
                limit_timesteps,
                period,
                interval_aggregation=interval_aggregation,
            ),
            npfloat(demand_multiple),
        )
    return None


def unload_data_from_fuels(fleet: Fleet_InstanceType):
    for fuel in fleet.fuels.values():
        fuel_m.unload_data(fuel)
    return None


def unload_data_from_generators(fleet: Fleet_InstanceType):
    for generator in fleet.generators.values():
        generator_m.unload_data(generator)
    return None


def unload_data_from_storages(fleet: Fleet_InstanceType):
    for storage in fleet.storages.values():
        if storage.inflows:
            storage_m.unload_data(storage)
    return None


def unload_data_from_network(network: Network_InstanceType):
    for node in network.nodes.values():
        node_m.unload_data(node)
    return None
