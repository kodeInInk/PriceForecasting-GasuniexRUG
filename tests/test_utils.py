"""
Unit tests for utility functions related to data loading and preprocessing in the price forecasting project.
"""

import pandas as pd
import numpy as np
import warnings
import pytest
from torch import from_numpy

from tests.conftest import make_hourly_df
from src.utils.exceptions import DataRemovedWarning, NoValidDaysError
from src.utils.datasets import (
    combine_hours_to_days,
    load_netcdf_file,
    load_netcdf_as_datapoint,
)
from src.utils.evaluation import phase_difference


def test_load_netcdf_file():
    """Test loading a NetCDF file into a DataFrame."""
    output = load_netcdf_file(file_path="tests/data/netcdf_sample.nc")
    expected_output = "tests/data/netcdf_file_expected_output.csv"
    expected_df = pd.read_csv(expected_output)
    pd.testing.assert_frame_equal(output, expected_df)


def test_load_netcdf_as_datapoint():
    """Test loading a NetCDF file as a single datapoint DataFrame."""
    output = load_netcdf_as_datapoint(file_path="tests/data/netcdf_sample.nc")
    expected_output = "tests/data/netcdf_datapoint_expected_output.csv"
    expected_df = pd.read_csv(expected_output)
    pd.testing.assert_frame_equal(output, expected_df)


def test_combine_hours_to_days_complete_day():
    """Test combining hours to days with one complete day."""
    df = make_hourly_df("2024-01-01")
    result = combine_hours_to_days(df, 0)
    # Should have one row, 24 columns for 'value_00'...'value_23'
    assert result.shape == (1, 24)
    assert all(f"value_{i:02d}" in result.columns for i in range(24))
    # Values should match original
    for i in range(24):
        assert result.iloc[0][f"value_{i:02d}"] == i


def test_combine_hours_to_days_one_missing_hour_filled():
    """Test combining hours to days with one missing hour filled."""
    # Remove hour 5
    df = make_hourly_df("2024-01-01", missing_hours=[5])
    result = combine_hours_to_days(df, 0)
    assert result.shape == (1, 24)
    # Hour 5 should be filled with value from hour 4
    print(result)
    assert result.iloc[0]["value_05"] == result.iloc[0]["value_04"]


def test_combine_hours_to_days_multiple_missing_hours_warns_and_skips():
    """Test combining hours to days with multiple missing hours raises warning and skips day."""
    df1 = make_hourly_df("2024-01-01")
    df2 = make_hourly_df("2024-01-02", missing_hours=[10, 11])
    df = pd.concat([df1, df2], ignore_index=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = combine_hours_to_days(df, 0)
        # Should warn and skip the day (empty result)
        assert any(issubclass(warn.category, DataRemovedWarning) for warn in w)
        # Should only have one day remaining, other was removed
        assert result.shape == (1, 24)


def test_combine_hours_to_days_no_valid_days():
    """Test combining hours to days with all days invalid raises NoValidDaysError."""
    df = make_hourly_df("2024-01-01", missing_hours=[10, 11])
    with pytest.raises(NoValidDaysError):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = combine_hours_to_days(df, 0)
            # Should warn and skip the day (empty result)
            assert any(issubclass(warn.category, DataRemovedWarning) for warn in w)
            # Should raise NoValidDaysError since all days (1) are invalid
            combine_hours_to_days(df, 0)
            assert result.empty


def test_combine_hours_to_days_multiple_days():
    """Test combining hours to days with multiple days, one with missing hour filled."""
    # Two days, one complete, one missing one hour
    df1 = make_hourly_df("2024-01-01")
    df2 = make_hourly_df("2024-01-02", missing_hours=[10])
    df = pd.concat([df1, df2], ignore_index=True)
    result = combine_hours_to_days(df, 0)
    assert result.shape == (2, 24)
    # Day 2 hour 10 should be filled with hour 9
    assert result.iloc[1]["value_10"] == result.iloc[1]["value_09"]


def test_combine_hours_to_days_with_index():
    """Test combining hours to days when DataFrame is already indexed by TimeStamp."""
    # DataFrame already indexed by TimeStamp
    df = make_hourly_df("2024-01-01")
    df = df.set_index("TimeStamp")
    result = combine_hours_to_days(df, 0)
    assert result.shape == (1, 24)


if __name__ == "__main__":
    df1 = make_hourly_df("2024-01-01")
    df2 = make_hourly_df("2024-01-02", missing_hours=[10, 11])
    df = pd.concat([df1, df2], ignore_index=True)
    result = combine_hours_to_days(df, 0)
    assert result.shape == (1, 24)
    print(result)
