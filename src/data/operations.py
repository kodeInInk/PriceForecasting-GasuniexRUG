from abc import ABC, abstractmethod
import pandas as pd
from typing import Callable, List, Any
import holidays
import numpy as np
from warnings import warn
from src.utils.exceptions import DataRemovedWarning


class Operation(ABC):
    """
    Abstract base class for data transformation operations.
    Operations are applied **once** in the init of a Dataset. This means they
    are useful for things like combining or dropping columns that are more efficient
    to do once rather than every time a batch is sampled. This is especially not useful
    for things with randomness, as it is never re-applied.
    """

    @abstractmethod
    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame: ...


class DropColumns(Operation):
    """
    Operation to drop specified columns from a DataFrame.

    Args:
        columns (list[str]): List of column names to drop.
    """

    def __init__(self, columns: list[str]):
        if columns is None or len(columns) == 0:
            raise ValueError("No columns specified to drop.")
        self.columns = columns

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [col for col in self.columns if col in dataframe.columns]
        return dataframe.drop(columns=drop_cols)


class CombineColumns(Operation):
    """
    Operation to combine multiple columns into a single column by summing their values.

    Args:
        new_column (str): Name of the new column to create.
        columns_to_combine (list[str]): List of column names to combine.
        method (str): Method to combine columns ('sum' or 'mean'). Default is 'sum'.
    """

    def __init__(
        self,
        new_column: str,
        columns_to_combine: list[str],
        method: str = "sum",
        drop_existing: bool = True,
    ):
        if columns_to_combine is None or len(columns_to_combine) < 2:
            raise ValueError("At least two columns must be provided to combine.")
        self.new_column = new_column
        self.columns_to_combine = columns_to_combine
        self.method = method
        self.drop_existing = drop_existing

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if self.method == "sum":
            dataframe[self.new_column] = dataframe[self.columns_to_combine].sum(axis=1)
        elif self.method == "mean":
            dataframe[self.new_column] = dataframe[self.columns_to_combine].mean(axis=1)
        elif self.method == "L2":
            dataframe[self.new_column] = np.sqrt(
                dataframe[self.columns_to_combine].pow(2).sum(axis=1)
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")
        if self.drop_existing:
            return dataframe.drop(columns=self.columns_to_combine)
        else:
            return dataframe


class CompareColumns(Operation):
    """
    Operation to combine multiple columns into a single column by comparing their values and
    taking a max, min, stdev, or a custom function of the two.

    Args:
        new_column (str): Name of the new column to create.
        columns_to_combine (list[str]): List of column names to combine.
        method (str): Method to combine columns. There are three built-in methods:
            'max': takes the maximum value across the columns.
            'min': takes the minimum value across the columns.
            'stdev': takes the standard deviation across the columns. Requires exactly two columns.
        remove_originals (bool): Whether to remove the original columns after combining. Default is True.
    """

    def __init__(
        self,
        new_column: str,
        columns_to_compare: list[str],
        method: str = "max",
        drop_existing: bool = True,
    ):
        if columns_to_compare is None or len(columns_to_compare) < 2:
            raise ValueError("At least two columns must be provided to compare.")
        self.new_column = new_column
        self.columns_to_combine = columns_to_compare
        self.method = method
        self.drop_existing = drop_existing

    def apply(self, dataframe: pd.DataFrame) -> Any:
        if self.method == "max":
            dataframe[self.new_column] = dataframe[self.columns_to_combine].max(axis=1)
        elif self.method == "min":
            dataframe[self.new_column] = dataframe[self.columns_to_combine].min(axis=1)
        elif self.method == "stdev":
            if len(self.columns_to_combine) != 2:
                raise ValueError("Standard deviation requires exactly two columns.")
            dataframe[self.new_column] = dataframe[self.columns_to_combine].std(axis=1)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        if self.drop_existing:
            dataframe = dataframe.drop(columns=self.columns_to_combine)
        return dataframe


class Sequence(Operation):
    """
    Operation to apply multiple operations in sequence.

    Args:
        operations (list[Operation]): List of Operation instances to apply.
    """

    def __init__(self, operations: list[Operation]):
        if operations is None or len(operations) == 0:
            raise ValueError("At least one operation must be provided.")
        self.operations = operations

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        for operation in self.operations:
            dataframe = operation.apply(dataframe)
        return dataframe


class IndexShift(Operation):
    """
    Operation to shift the DataFrame datetime index by a specified number of periods.

    Args:
        periods (pd.Timedelta): Number of periods to shift the index. Positive values shift forward, negative values shift backward.
    """

    def __init__(self, periods: pd.Timedelta):
        if periods == pd.Timedelta(0):
            raise ValueError("Periods must be non-zero for index shift.")
        self.periods = periods

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        dataframe.index = dataframe.index + self.periods
        return dataframe


class KeepIndex(Operation):
    """
    Operation to keep only the DataFrame rows with indices in the specified list.

    Args:
        indices (list[pd.Timestamp]): List of datetime indices to keep.
    """

    def __init__(self, indices: list[pd.Timestamp], warnings: bool = False):
        if indices is None or len(indices) == 0:
            raise ValueError("At least one index must be provided to keep.")
        self.indices = indices
        self.warnings = warnings

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        out = dataframe.reindex(self.indices)
        if self.warnings:
            if len(out) < len(dataframe):
                warn(
                    f"KeepIndex operation removed {len(dataframe) - len(out)} rows from the DataFrame.",
                    DataRemovedWarning,
                )
        return out


class AddTimeColumns(Operation):
    """
    Operation to add time-based columns (season, weekday, holiday) to the DataFrame based on its datetime index.
    """

    def __init__(self, season: bool = True, weekday: bool = True, holiday: bool = True):
        if not (season or weekday or holiday):
            raise ValueError("At least one time column must be specified to add.")
        self.season = season
        self.weekday = weekday
        self.holiday = holiday

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        if self.season:
            dataframe["season"] = ((dataframe.index.month - 1) // 3 + 1).astype(
                int
            )  # 1: Winter, ..., 4: Fall
        if self.weekday:
            dataframe["weekday"] = dataframe.index.weekday  # 0: Monday, ..., 6: Sunday
        if self.holiday:
            country_holidays = holidays.country_holidays("NL")
            mask = [day in country_holidays for day in dataframe.index.normalize().date]

            dataframe["holiday"] = 0
            dataframe.loc[mask, "holiday"] = 1

            # added weekends as holidays
            weekend_mask = dataframe.index.weekday >= 5
            dataframe.loc[weekend_mask, "holiday"] = 1

        return dataframe


class TransformColumn(Operation):
    """
    Operation to apply a custom transformation function to a specified column.

    Args:
        column (str): Name of the column to transform.
        transform_function (Callable[[pd.Series], pd.Series]): Function to apply to the column.
    """

    def __init__(
        self, column: str, transform_function: Callable[[pd.Series], pd.Series]
    ):
        self.column = column
        self.transform_function = transform_function

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        dataframe[self.column] = self.transform_function(dataframe[self.column])
        return dataframe


class AddCyclicalTimeFeatures(Operation):
    """
    Operation to add cyclical time features (hour of day, day of week, time of year)
    to the DataFrame based on its datetime index.
    """

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()

        timestamp_s = df.index.map(pd.Timestamp.timestamp)

        df["hour_sin"] = np.sin(df.index.hour * (2 * np.pi / 24))
        df["hour_cos"] = np.cos(df.index.hour * (2 * np.pi / 24))

        df["day_sin"] = np.sin(df.index.dayofweek * (2 * np.pi / 7))
        df["day_cos"] = np.cos(df.index.dayofweek * (2 * np.pi / 7))

        day = 24 * 60 * 60
        year = (365.2425) * day
        df["year_sin"] = np.sin(timestamp_s * (2 * np.pi / year))
        df["year_cos"] = np.cos(timestamp_s * (2 * np.pi / year))

        return df


class ShiftFeatures(Operation):
    """
    Shifts specific columns backwards (negative periods) to bring future values
    into the current row (simulating 'Known Future' like weather forecasts).
    """

    def __init__(self, columns: list[str], periods: int):
        self.columns = columns
        self.periods = periods

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()
        for col in self.columns:
            if col in df.columns:
                df[f"{col}_future"] = df[col].shift(self.periods)

        df = df.dropna()
        return df


class AddLagFeatures(Operation):
    """
    Add lagged versions of specified columns.
    Example:
        LagFeatures(columns=["price"], lags=[1, 24])
    produces: price_lag1, price_lag24
    """

    def __init__(self, columns: list[str], lags: list[int]):
        self.columns = columns
        self.lags = lags

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()

        for col in self.columns:
            if col not in df.columns:
                continue

            for lag in self.lags:
                df[f"{col}_lag{lag}"] = df[col].shift(lag)

        return df


class getTop3WeatherFeatures(Operation):
    """
    Add top K weather features, right now, this is hard coded, feel free to make this dynamic
    """

    def __init__(
        self,
        temperature: bool = True,
        wind: bool = True,
        sunshine: bool = True,
        drop_existing: bool = True,
    ):
        self.temperature = temperature
        self.wind = wind
        self.sunshine = sunshine
        self.drop_existing = drop_existing

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        df = dataframe.copy()

        keep_cols = [
            "temperature_combined",
            "mean_wind_speed",
            "global_solar_radiation",
        ]

        # keep only columns that exist
        keep_cols = [c for c in keep_cols if c in df.columns]

        return df[keep_cols]


class PeriodicDaytime(Operation):
    """
    Operation to add a periodic representation of the day time to the DataFrame.

    Args:
        column_name (str): Name of the new column to create.
    """

    def __init__(self, column_name: str = "daytime_periodic"):
        self.column_name = column_name

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        time_of_day = dataframe.index.hour + dataframe.index.minute / 60
        dataframe[self.column_name] = np.sin(2 * np.pi * time_of_day / 24)
        return dataframe


class PeriodicYearly(Operation):
    """
    Operation to add a periodic representation of the yearly cycle to the DataFrame.

    Args:
        column_name (str): Name of the new column to create.
    """

    def __init__(self, column_name: str = "yearly_periodic"):
        self.column_name = column_name

    @staticmethod
    def is_leap_year(year):
        """
        Check if a year (or array of years) is a leap year.

        Args:
            year: int or array-like of years

        Returns:
            bool or array of bools
        """
        # Use bitwise operators for numpy array compatibility
        return (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))

    def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        day_of_year = (
            dataframe.index.dayofyear
            + (dataframe.index.hour + dataframe.index.minute / 60) / 24
        )
        days_in_year = np.where(self.is_leap_year(dataframe.index.year), 366, 365)
        dataframe[self.column_name] = np.sin(2 * np.pi * day_of_year / days_in_year)
        return dataframe
