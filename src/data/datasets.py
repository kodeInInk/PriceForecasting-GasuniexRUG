try:
    from torch.utils.data import Dataset
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object  # Dummy base class if torch not available

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import pandas as pd
from warnings import warn
from datetime import datetime, time
from src.data.operations import Operation, KeepIndex
from src.utils.exceptions import DateMissingError, StartDateError
from src.utils.datasets import load_netcdf_as_datapoint, combine_hours_to_days
from tqdm import tqdm
from abc import ABC, abstractmethod

DATA_DIR = Path(__file__).parent.parent.parent / "data"
NED_DATA_DIR = DATA_DIR / "NED_DATASET"
PRICE_DATA_DIR = DATA_DIR / "ENTSOE_DATA"
FORECAST_PROD_DATA_DIR = DATA_DIR / "PRED_PROD_DATA"

KNMI_DATA_DIR = DATA_DIR / "KNMI_DATA"

FINAL_DATA_DIR = DATA_DIR / "PREPROCESSED_DATA"


class CustomDatasetABC(Dataset, ABC):

    def __init__(self):
        super().__init__()
        # initialize shared private attributes to "empty values"
        self._start_date = datetime(1, 1, 1)
        self._end_date = datetime(1, 1, 1)
        self._save_path = None
        self._cached_torch = torch.Tensor()
        self._dirty = True
        self._dataframe = pd.DataFrame([])

    @property
    def dataframe(self) -> pd.DataFrame:
        return self._dataframe.copy()

    @property
    def tensor(
        self,
    ) -> (
        torch.Tensor
    ):  # Allowed to be modified externally, so be careful as dataframe is not synced when this is done
        if self._dirty:
            self._cached_torch = torch.from_numpy(self._dataframe.values).float()
        return self._cached_torch

    def save(self, path: Path | str) -> None:
        """
        Save the data to CSV files at the specified paths in the constructor.
        Creates any necessary parent directories if they do not exist.
        """
        if not isinstance(path, Path):
            if not isinstance(path, str):
                raise TypeError(f"path not of type Path | str but {type(path)}")
            path = Path(path)
        Path(path.parent).mkdir(parents=True, exist_ok=True)
        self._dataframe.to_csv(path)

    def __len__(self):
        return len(self._dataframe)

    def __getitem__(self, idx) -> torch.Tensor:
        return self.tensor[idx]

    def filter_date_range(self, start_date: datetime, end_date: datetime):
        """
        Filter weather data to a specific date range.
        Updates the internal weather data to only include records within the specified
        date range (inclusive). Automatically refreshes the torch data representation
        after filtering.
        Args:
            start_date (datetime): The start date of the range (inclusive).
            end_date (datetime): The end date of the range (inclusive).
        Returns:
            None
        Raises:
            None
        Notes:
            - This method modifies the internal state of the object.
            - The torch data is marked as dirty after filetering
            - Both start_date and end_date are inclusive in the filtering operation.
            - Requires self._dataframe to be constructed completely with correct datetime-index
        """
        if self._dataframe.empty:
            raise ValueError("Dataset is empty; cannot filter date range.")

        idx = self._dataframe.index

        if start_date.tzinfo is not None or end_date.tzinfo is not None:
            start_date = start_date.astimezone(tz=None).replace(tzinfo=None)
            end_date = end_date.astimezone(tz=None).replace(tzinfo=None)

        if start_date >= idx[-1]:
            raise StartDateError(
                f"Starting time {start_date} is after last timestamp {idx[-1]}."
            )
        if end_date <= idx[0]:
            raise StartDateError(
                f"End time {end_date} is before first timestamp {idx[0]}."
            )

        # positional slicing even if timestamps are missing
        start_pos = idx.date.searchsorted(start_date.date(), side="left")
        end_pos = idx.date.searchsorted(end_date.date(), side="right")

        start_pos = max(0, min(start_pos, len(idx)))
        end_pos = max(0, min(end_pos, len(idx)))

        if start_pos >= end_pos:
            raise DateMissingError(
                f"No data in requested range: {start_date} -> {end_date}. "
                f"Closest available: {idx[min(start_pos, len(idx)-1)]}."
            )

        if idx[start_pos].date() != start_date.date():
            warn(
                f"Start timestamp {start_date} not in index; using next available {idx[start_pos]}",
                RuntimeWarning,
            )

        self._start_date = idx[start_pos]
        self._end_date = idx[end_pos - 1]
        self._dataframe = self._dataframe.iloc[start_pos:end_pos]
        self._dirty = True

    def get_date(self, idx: int) -> datetime:
        """
        Get the datetime corresponding to the given index.

        Args:
            idx (int): The index for which to retrieve the datetime.

        Returns:
            datetime: The datetime at the specified index.
        """
        return self._dataframe.index[idx]

    def normalize(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """
        Normalizes the dataset using the provided mean and standard deviation.

        Args:
            mean (torch.Tensor): The mean values for normalization.
            std (torch.Tensor): The standard deviation values for normalization.
        """
        self._dataframe = pd.DataFrame(
            ((self.tensor - mean) / std).numpy(),
            index=self._dataframe.index,
            columns=self._dataframe.columns,
        )
        self._dirty = True

    def apply_operation(self, operation: Operation) -> None:
        """
        Applies a data operation to the dataset's DataFrame.

        Args:
            operation: An instance of a data operation that has an 'apply' method.

        Raises:
            TypeError: If the operation does not have an 'apply' method.
        """
        self._dataframe = operation.apply(self._dataframe)
        self._dirty = True


class CombinedDataset(CustomDatasetABC):
    def __init__(
        self, *datasets: CustomDatasetABC, target: CustomDatasetABC | None = None
    ):
        super().__init__()
        datasets = self.force_compatibility(*datasets)

        self._dataframe: pd.DataFrame = pd.concat(
            [ds.dataframe for ds in datasets], axis=1
        )

        self._target = target.dataframe if target is not None else None
        self._cached_torch_target = None
        if self._target is not None:
            self._dataframe = self._dataframe.loc[self._target.index]

    @staticmethod
    def force_compatibility(*datasets: CustomDatasetABC) -> bool:
        """Ensure all datasets have the same date range."""
        base_idx = datasets[0].dataframe.index
        op = KeepIndex(base_idx, warnings=True)
        for ds in datasets:
            ds.apply_operation(op)
        return datasets

    # Allowed to be modified externally, so be careful as dataframe is not synced when this is done
    @property
    def tensor_target(self) -> torch.Tensor:
        if self._target is None:
            raise ValueError("No target dataset specified for CombinedDataset.")
        if self._dirty:
            self._cached_torch_target = torch.from_numpy(self._target.values).float()
        return self._cached_torch_target

    @property
    def target_dataframe(self) -> pd.DataFrame:
        if self._target is None:
            raise ValueError("No target dataset specified for CombinedDataset.")
        return self._target.copy()

    @property
    def target_tensor(self) -> torch.Tensor:
        return self.tensor_target

    def __getitem__(self, idx: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._target is None:
            return self.tensor[idx]
        return self.tensor[idx], self.tensor_target[idx]

    def filter_date_range(self, start_date, end_date):
        self._dataframe = self._dataframe[
            (self._dataframe.index.date >= start_date.date())
            & (self._dataframe.index.date <= end_date.date())
        ]
        if self._target is not None:
            self._target = self._target[
                (self._target.index.date >= start_date.date())
                & (self._target.index.date <= end_date.date())
            ]
        self._dirty = True


class ProductionDataset(CustomDatasetABC):
    def __init__(
        self,
        start_date: datetime = datetime(2020, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        save_path: Path | None = None,
        save: bool = True,
    ) -> None:
        super().__init__()
        self._start_date = start_date
        self._end_date = end_date

        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"production_data_hourly_{start_date.date()}_{end_date.date()}.csv"
            )

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        self._read_raw_data()

        if save:
            self.save(save_path)

    def _read_raw_data(self):
        """
        Processes NED data files for on a per hour bases. Loads all volume features from each energy production type from the disk into a dictionary.
        The resulting dataframes are concatinated and a shared "TimeStamp" column is created.
        If a file does not contain a volume column it is replaced by an empty column.
        Calls method _sync_starting_time() to syncronise starting time.
        Writes combined file to disk.

        Side Effects:
            - Writes file of combined NED data starting at self.start_time
        """
        ned_files = {}
        for subdir in NED_DATA_DIR.iterdir():
            if subdir.is_dir():
                ned_files[subdir.name] = list(subdir.glob("*.csv"))

        # Combine NED files by energy type
        combined_ned_files = {
            energy_type: pd.concat([pd.read_csv(f) for f in ned_files[energy_type]])
            for energy_type in ned_files
        }

        # Synchronize all NED dataframes on the first column
        ned_dfs = {}
        most_date_energy = max(
            [k for k in combined_ned_files.keys()],
            key=lambda k: len(combined_ned_files[k]),
        )
        
        
        for energy_type, df in combined_ned_files.items():
            # save time columns
            timestamps = df["validfrom (UTC)"]

            volume_col = [col for col in df.columns if "volume" in col.lower()]
            if volume_col:
                df = df[[volume_col[0]]]
                df = df.rename(
                    columns={volume_col[0]: f"{energy_type}_volume"}
                )  # ensure new df
            else:
                df = pd.DataFrame(index=df.index)  # empty if no volume column
            df["TimeStamp"] = pd.to_datetime(timestamps)
            ned_dfs[f"{energy_type}_volume"] = df.set_index("TimeStamp")

        latest_first_date = max(min(ned_dfs[k].index) for k in ned_dfs.keys())
        soonest_last_date = min(max(ned_dfs[k].index) for k in ned_dfs.keys())
        # Combine
        ned_combined = pd.DataFrame(index=pd.DatetimeIndex(pd.date_range(latest_first_date, soonest_last_date, freq="h")))
        for col, df in ned_dfs.items():
            if col in ned_combined.columns:
                continue  # Ensure we don't add duplicate columns
            ned_combined[col] = 0
            ned_combined[col] = df[col].get(ned_combined.index, 0) # Patch missing data with 0 :)

        # Sort
        sorted_idx = ned_combined.index.sort_values()
        ned_combined = ned_combined.loc[sorted_idx]

        # Fix NAN
        ned_combined = ned_combined.fillna(0)

        self._dataframe = ned_combined
        self.filter_date_range(self._start_date, self._end_date)


class ProductionDatasetDay(ProductionDataset):
    def __init__(
        self,
        start_date: datetime = datetime(2015, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        cutoff_hour: int = 9,
        save_path: Path | None = None,
        save: bool = True,
    ):
        """
        Initializes the dataset object with specified date range and save options.
        Parameters:
            start_date (datetime): The starting date for the dataset. Defaults to January 1, 2015.
            end_date (datetime): The ending date for the dataset. Defaults to October 4, 2025.
            save_path (Path, optional): The file path where the dataset will be saved. If None, a default path will be generated.
            save (bool): A flag indicating whether to save the dataset to the specified path. Defaults to True.
        Raises:
            FileNotFoundError: If the specified save_path does not exist and cannot be created.
        """
        CustomDatasetABC.__init__(self)
        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"production_data_daily_{start_date.date()}_{end_date.date()}_cutoff_{cutoff_hour:02d}.csv"
            )

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        ProductionDataset.__init__(self, start_date, end_date, save=save)
        self._dataframe = combine_hours_to_days(
            self._dataframe, cutoff_hour=cutoff_hour
        )
        self._dirty = True
        if save:
            self.save(save_path)


class PriceDataset(CustomDatasetABC):
    def __init__(
        self,
        start_date: datetime = datetime(2020, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        save_path: Path | None = None,
        save: bool = True,
    ) -> None:
        super().__init__()
        self._start_date = start_date
        self._end_date = end_date

        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"price_data_hourly_{start_date.date()}_{end_date.date()}.csv"
            )

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        self._read_raw_data()

        if save:
            self.save(save_path)

    def _read_raw_data(self):
        """
        Processes ENTSOE data files for on a per hour bases. Loads all different price-series from the drive.
        The resulting dataframes are concatinated and a shared "TimeStamp" column is created.
        Calls method _sync_starting_time() to syncronise starting time.
        Writes combined file to disk.

        Side Effects:
            - Writes file of combined ENTSOE data starting at self.start_time
        """
        entsoe_files = list(PRICE_DATA_DIR.glob("*/*.csv"))

        # Combine ENTSOE files
        entsoe_combined = pd.concat([pd.read_csv(f) for f in entsoe_files])
        entsoe_combined = entsoe_combined[
            [
                col
                for col in entsoe_combined.columns
                if "day-ahead price" in col.lower() or "mtu" in col.lower()
            ]
        ]

        # Reformat
        entsoe_combined.rename(columns={"MTU (CET/CEST)": "TimeStamp"}, inplace=True)

        # Some strings randomly specify an additional timezone, we split the time range sort by the first and remove the unnecessary parts
        entsoe_combined["TimeStamp"] = pd.to_datetime(
            entsoe_combined["TimeStamp"].str.split(" - ").str[0].str[:19],
            format="%d/%m/%Y %H:%M:%S",
        )

        # Localize to Amsterdam time and convert to UTC naive
        entsoe_combined["TimeStamp"] = (
            entsoe_combined["TimeStamp"]
            .dt.tz_localize(
                "Europe/Amsterdam", ambiguous="infer", nonexistent="shift_forward"
            )
            .dt.tz_convert("UTC")
            .dt.tz_convert(None)
        )

        # Fix NAN
        entsoe_combined = entsoe_combined.fillna(0)

        self._dataframe = entsoe_combined.sort_values(by="TimeStamp")
        self._dataframe.set_index("TimeStamp", inplace=True)
        self.filter_date_range(self._start_date, self._end_date)


class PriceDatasetDay(PriceDataset):
    def __init__(
        self,
        start_date: datetime = datetime(2015, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        cutoff_hour: int = 9,
        save_path: Path | None = None,
        save: bool = True,
    ):
        """
        Initializes the dataset object with specified date range and save options.
        Parameters:
            start_date (datetime): The starting date for the dataset. Defaults to January 1, 2015.
            end_date (datetime): The ending date for the dataset. Defaults to October 4, 2025.
            save_path (Path, optional): The file path where the dataset will be saved. If None, a default path will be generated.
            save (bool): A flag indicating whether to save the dataset to the specified path. Defaults to True.
        Raises:
            FileNotFoundError: If the specified save_path does not exist and cannot be created.
        """
        CustomDatasetABC.__init__(self)
        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"price_data_daily_{start_date.date()}_{end_date.date()}_cutoff_{cutoff_hour:02d}.csv"
            )

        if save_path.exists():
            df = pd.read_csv(save_path, parse_dates=["TimeStamp"]).set_index(
                "TimeStamp"
            )
            if not isinstance(df.index, pd.DatetimeIndex):
                raise TypeError("Expected DatetimeIndex")
            df.index = df.index.tz_localize("UTC").tz_localize(None)

            self._dataframe = df
            return
        PriceDataset.__init__(self, start_date, end_date, save=save)
        self._dataframe = combine_hours_to_days(
            self._dataframe, cutoff_hour=cutoff_hour
        )
        self._dataframe.index = self._dataframe.index.normalize()
        self._dirty = True
        if save:
            self.save(save_path)


class ForecastProductionDataset(CustomDatasetABC):
    def __init__(
        self,
        start_date: datetime = datetime(2020, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        save_path: Path | None = None,
        save: bool = True,
    ) -> None:
        super().__init__()
        self._start_date = start_date
        self._end_date = end_date

        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"forecast_prod_data_hourly_{start_date.date()}_{end_date.date()}.csv"
            )

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        self._read_raw_data()

        if save:
            self.save(save_path)

    def _read_raw_data(self) -> None:
        """
        Processes forecast data files for on a per hour bases. Loads all different price-series from the drive.
        The resulting dataframes are concatinated and a shared "TimeStamp" column is created.
        Calls method _sync_starting_time() to syncronise starting time.
        Writes combined file to disk.

        Side Effects:
            - Writes file of combined forecast data starting at self.start_time
        """
        features = {
            "SOLAR": list(FORECAST_PROD_DATA_DIR.glob("*FORECAST_SOLAR*.csv")),
            "ONSHORE": list(FORECAST_PROD_DATA_DIR.glob("*FORECAST_ONSHORE*.csv")),
            "OFFSHORE": list(FORECAST_PROD_DATA_DIR.glob("*FORECAST_OFFSHORE*.csv")),
        }

        # Combine files
        dfs = []
        for col, files in features.items():
            feat_dfs = []
            for f in files:
                df = pd.read_csv(f)

                # Reformat
                df.rename(columns={"Day-ahead (MW)": col}, inplace=True)
                df.rename(columns={"MTU (CET/CEST)": "TimeStamp"}, inplace=True)

                # Some strings randomly specify an additional timezone, we split the time range sort by the first and remove the unnecessary parts
                df["TimeStamp"] = pd.to_datetime(
                    df["TimeStamp"].str.split(" - ").str[0].str[:19],
                    format="%d/%m/%Y %H:%M:%S",
                )
                df.set_index("TimeStamp", inplace=True)
                df.drop(
                    columns=[
                        "Intraday (MW)",
                        "Current (MW)",
                        "Actual (MW)",
                        "Actual (MW)",
                        "Area",
                    ],
                    inplace=True,
                )

                df[col] = pd.to_numeric(df[col].astype(str), errors="coerce")

                feat_dfs.append(df)

            feat_combined = pd.concat(feat_dfs, axis=0)
            feat_combined.sort_values("TimeStamp", inplace=True)
            dfs.append(feat_combined)

        entsoe_combined = pd.concat(dfs, axis=1)

        entsoe_combined = entsoe_combined.resample("h").mean()

        # Fix NAN
        entsoe_combined = entsoe_combined.fillna(0)

        self._dataframe = entsoe_combined.sort_values(by="TimeStamp")
        self.filter_date_range(self._start_date, self._end_date)


class ForecastProductionDatasetDay(ForecastProductionDataset):
    def __init__(
        self,
        start_date: datetime = datetime(2015, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        cutoff_hour: int = 9,
        save_path: Path | None = None,
        save: bool = True,
    ):
        """
        Initializes the dataset object with specified date range and save options.
        Parameters:
            start_date (datetime): The starting date for the dataset. Defaults to January 1, 2015.
            end_date (datetime): The ending date for the dataset. Defaults to October 4, 2025.
            save_path (Path, optional): The file path where the dataset will be saved. If None, a default path will be generated.
            save (bool): A flag indicating whether to save the dataset to the specified path. Defaults to True.
        Raises:
            FileNotFoundError: If the specified save_path does not exist and cannot be created.
        """
        CustomDatasetABC.__init__(self)
        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"forecast_prod_data_daily_{start_date.date()}_{end_date.date()}_cutoff_{cutoff_hour:02d}.csv"
            )

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        ForecastProductionDataset.__init__(self, start_date, end_date, save=save)
        self._dataframe = combine_hours_to_days(
            self._dataframe, cutoff_hour=cutoff_hour
        )
        self._dataframe.index = self._dataframe.index.normalize()
        self._dirty = True
        if save:
            self.save(save_path)


class WeatherDataset(CustomDatasetABC):
    """
    WeatherDataset(start_date: datetime = datetime(2015, 1, 1),
                   save: bool = True)

    Dataset for hourly KNMI weather observations that loads netCDF files, optionally
    caches the data to a CSV, and exposes the data both as a pandas.DataFrame and as
    a torch.FloatTensor for fast indexing.

    Attributes (constructed/maintained by the class)
        _weather_data (pandas.DataFrame): DataFrame indexed by TimeStamp with one
            row per hourly observation.
        _torch_weather_data (torch.FloatTensor): torch tensor created from the
            DataFrame values (dtype float32).
        _start_date, _end_date (datetime): current date range for the dataset.

    Methods:
        __len__() -> int
            Number of hourly observations (rows) available.
        __getitem__(idx) -> torch.FloatTensor
            Returns the row at index idx as a 1-D torch.FloatTensor.
        save(path: Path) -> None
            Writes the current DataFrame to CSV at path, creating parent dirs if
            necessary.
        filter_date_range(start_date: datetime, end_date: datetime) -> None
            Restricts the DataFrame to the inclusive date range and refreshes the
            tensor view.
        dataframe -> pandas.DataFrame
            Returns a copy of the underlying DataFrame.

    """

    def __init__(
        self,
        start_date: datetime = datetime(2015, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        save_path: Path | None = None,
        save: bool = True,
    ) -> None:
        """
        Initialize the weather dataset.

        Loads weather data from a CSV file if it exists at the specified path,
        otherwise reads raw data and optionally saves it to the specified location.

        Args:
            start_date (datetime, optional): The start date for the weather data.
                Defaults to 2015-01-01.
            end_date (datetime, optional): The end date for the weather data.
                Defaults to 2025-10-04.
            save_path (Path, optional): The file path where weather data should be
                loaded from or saved to. If None, defaults to a CSV file in
                FINAL_DATA_DIR with naming pattern
                'weather_data_hourly_{start_date}_{end_date}.csv'.
            save (bool, optional): Whether to save the weather data to save_path
                if it doesn't already exist. Defaults to True.

        Returns:
            None

        Raises:
            Potential exceptions from _read_raw_data() or save() methods.

        Attributes:
            _weather_data (pd.DataFrame): Pandas DataFrame containing weather data
                indexed by TimeStamp. Accessed through dataframe property.
            _torch_weather_data (torch.Tensor): PyTorch tensor representation of
                weather data values.
            _start_date (datetime): The start date of the dataset.
            _end_date (datetime): The end date of the dataset.
        """

        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"weather_data_hourly_{start_date.date()}_{end_date.date()}.csv"
            )
        self._start_date = start_date
        self._end_date = end_date

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        self._read_raw_data()

        if save:
            self.save(save_path)

    def _read_raw_data(self):
        """
        Load KNMI weather data from NetCDF files within the specified date range.
        Reads hourly weather observations from files in KNMI_DATA_DIR, filters by
        start and end dates, and stores the concatenated data as a time-indexed
        DataFrame. Refreshes torch data after loading.
        """

        data_rows = []
        for path in tqdm(
            KNMI_DATA_DIR.glob("*.nc"),
            total=(self._start_date - self._end_date).total_seconds() // 3600,
            desc="Loading weather data",
        ):
            timestamp = datetime.strptime(
                path.stem, "hourly-observations-validated-%Y%m%d-%H"
            )  # compute first to avoid loading unnecessary files
            if not (
                self._start_date.date() <= timestamp.date() <= self._end_date.date()
            ):
                continue

            row = load_netcdf_as_datapoint(str(path))
            row["TimeStamp"] = timestamp
            data_rows.append(row)
        self._dataframe = pd.concat(data_rows).set_index("TimeStamp").sort_index()


class WeatherDatasetDay(WeatherDataset):
    """
    WeatherDatasetDay is a subclass of WeatherDataset that handles daily weather data.
    This class initializes a dataset object with a specified date range and options for saving the dataset to a file. It can load existing data from a CSV file if it is available, or create a new dataset based on the provided date range.
    Attributes:
        _weather_data (pd.DataFrame): The DataFrame containing the weather data indexed by timestamp.
    """

    def __init__(
        self,
        start_date: datetime = datetime(2015, 1, 1),
        end_date: datetime = datetime(2025, 12, 31),
        cutoff_hour: int = 9,
        save_path: Path | None = None,
        save: bool = True,
    ):
        """
        Initializes the dataset object with specified date range and save options.
        Parameters:
            start_date (datetime): The starting date for the dataset. Defaults to January 1, 2015.
            end_date (datetime): The ending date for the dataset. Defaults to October 4, 2025.
            save_path (Path, optional): The file path where the dataset will be saved. If None, a default path will be generated.
            save (bool): A flag indicating whether to save the dataset to the specified path. Defaults to True.
        Raises:
            FileNotFoundError: If the specified save_path does not exist and cannot be created.
        """
        CustomDatasetABC.__init__(self)
        if save_path is None:
            save_path = (
                FINAL_DATA_DIR
                / f"weather_data_daily_{start_date.date()}_{end_date.date()}_cutoff_{cutoff_hour:02d}.csv"
            )

        if save_path.exists():
            self._dataframe = pd.read_csv(
                save_path, parse_dates=["TimeStamp"]
            ).set_index("TimeStamp")
            return
        WeatherDataset.__init__(self, start_date, end_date, save=save)
        self._dataframe = combine_hours_to_days(
            self._dataframe, cutoff_hour=cutoff_hour
        )
        self._dataframe.index = self._dataframe.index.normalize()
        self._dirty = True
        if save:
            self.save(save_path)
