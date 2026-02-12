"""Unit tests for the datasets module."""

import pandas as pd
import torch
from datetime import datetime, timedelta
import pytest

from src.data.datasets import CustomDatasetABC, CombinedDataset
from src.utils.exceptions import StartDateError, DateMissingError


class DummyDataset(CustomDatasetABC):
    """Small concrete dataset for testing behaviors of CustomDatasetABC."""

    def __init__(self, dataframe: pd.DataFrame):
        super().__init__()
        self._dataframe = dataframe
        self._dirty = True

    def _read_raw_data(self):
        # noop implementation to satisfy the abstract base class
        return


def make_hourly_df(start: datetime, periods: int, col: str = "val") -> pd.DataFrame:
    """Create a DataFrame with hourly frequency."""
    idx = pd.date_range(start=start, periods=periods, freq="h")
    return pd.DataFrame({col: range(periods)}, index=idx)


def test_filter_date_range_success():
    """Test filtering date range with valid start and end dates."""
    start = datetime(2020, 1, 1)
    df = make_hourly_df(start, 48)
    ds = DummyDataset(df)

    s = df.index[5]
    e = df.index[10]
    ds.filter_date_range(s, e)
    # dataframe trimmed and start/end updated
    assert ds._start_date == s
    assert ds._end_date == e
    assert len(ds._dataframe) == 24  # inclusive
    # torch should reflect the new dataframe
    t = ds.tensor
    assert isinstance(t, torch.Tensor)
    assert t.shape[0] == 24


def test_filter_date_range_start_not_in_index_raises():
    """Test that filtering with a start date not in index raises StartDateError."""
    start = datetime(2020, 1, 1)
    df = make_hourly_df(start, 24)
    ds = DummyDataset(df)

    # half-hour offset -> not in index
    bad_start = start + timedelta(minutes=30)
    with pytest.raises(StartDateError):
        ds.filter_date_range(bad_start, df.index[-1])


def test_filter_date_range_date_missing_raises():
    """Test that filtering with missing dates raises DateMissingError."""
    # Create an index with a missing hour so the simple index arithmetic in
    # filter_date_range will detect the inconsistency and raise DateMissingError.
    idx = [datetime(2020, 1, 1, 0), datetime(2020, 1, 1, 2), datetime(2020, 1, 1, 3)]
    df = pd.DataFrame({"v": [1, 2, 3]}, index=pd.DatetimeIndex(idx))
    ds = DummyDataset(df)

    # start is present in the index but hours are missing earlier -> triggers DateMissingError
    with pytest.raises(DateMissingError):
        ds.filter_date_range(datetime(2020, 1, 1, 2), datetime(2020, 1, 1, 3))


def test_save_and_load_roundtrip(tmp_path):
    """Test saving and loading a dataset roundtrip."""
    start = datetime(2020, 1, 1)
    df = make_hourly_df(start, 5)
    ds = DummyDataset(df)

    out_path = tmp_path / "out.csv"
    ds.save(out_path)

    # loading back should produce the same values for TimeStamp and data
    loaded = (
        pd.read_csv(out_path, parse_dates=["TimeStamp"])
        if "TimeStamp" in open(out_path).read()
        else pd.read_csv(out_path)
    )
    # file should exist and contain the saved data
    assert out_path.exists()
    # basic sanity: number of rows matches
    # If TimeStamp column wasn't present in the CSV (because dataframe had no name), just compare row counts
    assert len(loaded) == len(df)


def test_combined_dataset_returns_pairs():
    """Test that CombinedDataset returns (features, target) pairs."""
    # Two simple dataframes concatenated should produce a CombinedDataset that
    # returns a pair (features, target) from __getitem__.
    df1 = pd.DataFrame({"a": [1, 2]})
    ds1 = DummyDataset(df1)
    df2 = pd.DataFrame({"a": [3, 4]})
    ds2 = DummyDataset(df2)
    df3 = pd.DataFrame({"a": [5, 6]})
    ds3 = DummyDataset(df3)

    cd = CombinedDataset(ds1, ds2, target=ds3)

    x, y = cd[0]
    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    # shapes must match and total cols should be concatenated
    assert cd.tensor.shape[0] == 2
    target = cd.tensor_target
    assert target is not None
    assert target.shape[0] == 2
    assert x.shape[0] == 2  # two datasets concatenated
    assert y.shape[0] == 1  # single target dataset


def test_save_type_error():
    """Test that saving with invalid path type raises TypeError."""
    df = make_hourly_df(datetime(2020, 1, 1), 2)
    ds = DummyDataset(df)
    with pytest.raises(TypeError):
        ds.save(8)  # pyright: ignore[reportArgumentType]


def test_len_and_getitem():
    """Test __len__ and __getitem__ methods of DummyDataset."""
    df = make_hourly_df(datetime(2020, 1, 1), 3)
    ds = DummyDataset(df)
    assert len(ds) == 3
    first = ds[0]
    assert isinstance(first, torch.Tensor)
    # should match torch view
    assert torch.allclose(first, ds.tensor[0])


def test_weather_reads_netcdf_files(tmp_path, monkeypatch):
    """Test that WeatherDataset reads .nc files correctly."""
    # Prepare a fake KNMI dir with one .nc file whose stem matches the expected pattern
    fake_dir = tmp_path / "knmi"
    fake_dir.mkdir()
    fname = "hourly-observations-validated-20200101-00.nc"
    fpath = fake_dir / fname
    fpath.write_text("dummy")

    # Monkeypatch module constant and loader
    import src.data.datasets as dsmod

    monkeypatch.setattr(dsmod, "KNMI_DATA_DIR", fake_dir)

    def fake_loader(path_str):
        # return a single-row DataFrame; _read_raw_data will set TimeStamp later
        return pd.DataFrame({"temp": [5.0]})

    monkeypatch.setattr(dsmod, "load_netcdf_as_datapoint", fake_loader)

    # instantiate and ensure it reads the file
    w = dsmod.WeatherDataset(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 1, 0),
        save_path=tmp_path / "no.csv",
        save=False,
    )
    assert len(w) == 1
    assert w._dataframe.index[0] == datetime(2020, 1, 1, 0)


def test_price_reads_entsoe_files(tmp_path, monkeypatch):
    """Test that PriceDataset reads ENTSOE CSV files correctly."""
    fake_dir = tmp_path / "entsoe"
    (fake_dir / "sub").mkdir(parents=True)
    # create a CSV with the MTU column formatted as expected
    rows = [
        {"MTU (CET/CEST)": "01/01/2020 00:00:00 - x", "day-ahead price": 10},
        {"MTU (CET/CEST)": "01/01/2020 01:00:00 - x", "day-ahead price": 12},
    ]
    df = pd.DataFrame(rows)
    csv_path = fake_dir / "sub" / "f.csv"
    df.to_csv(csv_path, index=False)

    import src.data.datasets as dsmod

    monkeypatch.setattr(dsmod, "PRICE_DATA_DIR", fake_dir)

    p = dsmod.PriceDataset(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 1, 1),
        save_path=tmp_path / "no.csv",
        save=False,
    )
    # two rows expected
    assert len(p) == 2
    assert p._dataframe.index[0] == datetime(2020, 1, 1, 0)


def test_production_reads_ned_files(tmp_path, monkeypatch):
    """Test that ProductionDataset reads NED CSV files correctly."""
    fake_dir = tmp_path / "ned"
    sub = fake_dir / "solar"
    sub.mkdir(parents=True)
    # create CSV with validfrom (UTC) and a Volume column
    timestamps = ["01/01/2020 00:00:00", "01/01/2020 01:00:00"]
    df = pd.DataFrame({"validfrom (UTC)": timestamps, "Volume": [5, 6]})
    csv_path = sub / "f.csv"
    df.to_csv(csv_path, index=False)

    import src.data.datasets as dsmod

    monkeypatch.setattr(dsmod, "NED_DATA_DIR", fake_dir)

    prod = dsmod.ProductionDataset(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 1, 1),
        save_path=tmp_path / "no.csv",
        save=False,
    )
    # should have created columns like solar_volume
    assert any("solar_volume" in c for c in prod._dataframe.columns)
    assert len(prod) == 2


def test_day_datasets_read_existing_csv(tmp_path):
    """Test that Day datasets can read from existing CSV files."""
    # create a CSV with TimeStamp column for each day dataset to early-return
    timestamps = [datetime(2020, 1, 1, 0), datetime(2020, 1, 1, 1)]
    df = pd.DataFrame({"TimeStamp": timestamps, "v": [1, 2]})
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)

    import src.data.datasets as dsmod

    pdset = dsmod.ProductionDatasetDay(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 1, 1),
        save_path=csv,
        save=True,
    )
    assert len(pdset) == 2

    price_day = dsmod.PriceDatasetDay(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 1, 1),
        save_path=csv,
        save=True,
    )
    assert len(price_day) == 2

    weather_day = dsmod.WeatherDatasetDay(
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2020, 1, 1, 1),
        save_path=csv,
        save=True,
    )
    assert len(weather_day) == 2


def test_apply_operation_drop_columns():
    """Test applying DropColumns operation to a dataset."""
    from src.data.operations import DropColumns

    start = datetime(2020, 1, 1)
    df = pd.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [4, 5, 6],
            "c": [7, 8, 9],
        },
        index=pd.date_range(start=start, periods=3, freq="h"),
    )

    ds = DummyDataset(df)
    assert "a" in ds._dataframe.columns
    assert "b" in ds._dataframe.columns
    assert "c" in ds._dataframe.columns

    # Apply operation to drop column 'a'
    op = DropColumns(columns=["a"])
    ds.apply_operation(op)

    # Verify column was dropped
    assert "a" not in ds._dataframe.columns
    assert "b" in ds._dataframe.columns
    assert "c" in ds._dataframe.columns
    assert len(ds._dataframe.columns) == 2

    # Verify dirty flag was set
    assert ds._dirty == True
