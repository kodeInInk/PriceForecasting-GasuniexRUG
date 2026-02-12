import netCDF4 as nc
import numpy as np
import pandas as pd
import warnings
from .exceptions import DataRemovedWarning, NoValidDaysError
from datetime import timedelta

IGNORED_VARS = [
    "time",
    "station",
    "wsi",
    "stationname",
    "lat",
    "lon",
    "height",
    "projection",
]
BOOL_VARS = ["fog", "rainfall", "snow", "thunder", "ice_formation"]


def get_hourly_columns(base_col: str) -> list[str]:
    return [f"{base_col}_{hour:02d}" for hour in range(24)]


def combine_hours_to_days(df: pd.DataFrame, cutoff_hour: int) -> pd.DataFrame:
    """
    Combines hourly data into daily rows, handling missing hours.
    This function takes a DataFrame with a 'TimeStamp' column containing timestamp information,
    groups the data by day, and reshapes each day's hourly data into a single row with columns
    for each hour. If a day is missing more than one hour of data, it is skipped. If exactly one
    hour is missing, the missing hour is filled by duplicating the next available row for that day.

    Args:
        df (pd.DataFrame: Input DataFrame containing a 'TimeStamp' column and hourly data.
        cutoff_hour (int): The hour at which the day is considered to start (0-23).
    Returns:
        pd.DataFrame: DataFrame where each row represents a day and each column represents an hour's data.
        Columns are named as "<original_column>_<hour>".
    Warns:
        DataRemovedWarning: If a day is missing more than one hour of data, a warning is issued and the day is skipped.
    """

    # Assumes df['TimeStamp'] contains timestamp information
    if "TimeStamp" in df.columns:
        df = df.set_index("TimeStamp", drop=True)
    grouped = []
    df.index = df.index - timedelta(hours=cutoff_hour)
    for date, group in df.groupby(df.index.date):
        print(date, group)
        # if fewer than 24 rows, fill missing hour
        if len(group) < 24:
            missing = 24 - len(group)
            if missing > 1:  # day considered incomplete and is discarded
                warnings.warn(
                    f"Day {date} is missing more than 1h, likely caused by having a cutoff other than 00:00; Skipping day",
                    DataRemovedWarning,
                )
                continue

            # full 24-hour index
            full_index = pd.date_range(
                group.index.min().normalize(), periods=24, freq="h"
            )
            missing_indices = full_index.difference(group.index)
            for missing_index in missing_indices:
                # Try to use the hour before, otherwise use the hour after
                before_index = missing_index - pd.Timedelta(hours=1)
                after_index = missing_index + pd.Timedelta(hours=1)

                if before_index in group.index:
                    fill_row = group.loc[before_index].copy()
                elif after_index in group.index:
                    fill_row = group.loc[after_index].copy()
                else:
                    continue

                fill_row.name = missing_index
                group.loc[missing_index] = fill_row

            group = group.sort_index()

        # Reshape to 1 row
        row = group.pivot_table(
            index=pd.DatetimeIndex(
                group.index.date, name="TimeStamp"
            ),  # make named Index,
            columns=group.index.hour,
            values=group.columns,
        )

        row.columns = [f"{col}_{hour:02d}" for col, hour in row.columns]
        grouped.append(row)

    if len(grouped) == 0:
        raise NoValidDaysError()
    result = pd.concat(grouped)

    return result


def load_netcdf_file(file_path: str) -> pd.DataFrame:
    dataset = nc.Dataset(file_path)

    def reformat_long_name(name: str) -> str:
        return name.replace(" ", "_").lower()

    df = pd.DataFrame(
        {
            reformat_long_name(dataset.variables[var].long_name): dataset.variables[
                var
            ][:].flatten()
            for var in dataset.variables
            if var not in IGNORED_VARS
        }
    )

    # Fix boolean columns
    df = df.replace(
        {var: {pd.NA: 1} for var in BOOL_VARS}
    )  # 0 means False, anything else is True

    return df


def load_netcdf_as_datapoint(file_path: str) -> pd.DataFrame:
    df = load_netcdf_file(file_path)
    df = df.mean(axis=0).to_frame().T
    return df
