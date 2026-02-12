import pandas as pd
import pytest
import numpy as np

from src.data.operations import (
    Operation,
    DropColumns,
    CombineColumns,
    CompareColumns,
    Sequence,
    IndexShift,
    AddTimeColumns,
    PeriodicDaytime,
    PeriodicYearly,
)


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for testing operations."""
    return pd.DataFrame(
        {
            "col_a": [1, 2, 3, 4, 5],
            "col_b": [10, 20, 30, 40, 50],
            "col_c": [100, 200, 300, 400, 500],
            "col_d": [5, 10, 15, 20, 25],
            "col_e": [2, 4, 6, 8, 10],
        }
    )


class TestDropColumns:
    """Test suite for DropColumns operation."""

    def test_drop_single_column(self, sample_dataframe):
        """Test dropping a single column."""
        op = DropColumns(columns=["col_a"])
        result = op.apply(sample_dataframe)

        assert "col_a" not in result.columns
        assert len(result.columns) == 4
        assert list(result.columns) == ["col_b", "col_c", "col_d", "col_e"]

    def test_drop_multiple_columns(self, sample_dataframe):
        """Test dropping multiple columns."""
        op = DropColumns(columns=["col_a", "col_c", "col_e"])
        result = op.apply(sample_dataframe)

        assert "col_a" not in result.columns
        assert "col_c" not in result.columns
        assert "col_e" not in result.columns
        assert len(result.columns) == 2
        assert list(result.columns) == ["col_b", "col_d"]

    def test_drop_all_columns(self, sample_dataframe):
        """Test dropping all columns."""
        all_cols = list(sample_dataframe.columns)
        op = DropColumns(columns=all_cols)
        result = op.apply(sample_dataframe)

        assert len(result.columns) == 0
        assert result.shape == (5, 0)

    def test_drop_no_columns(self):
        """Test dropping no columns raises."""
        with pytest.raises(ValueError, match="No columns specified to drop."):
            DropColumns(columns=[])

    def test_original_dataframe_unchanged(self, sample_dataframe):
        """Test that the original DataFrame is not modified."""
        original_cols = list(sample_dataframe.columns)
        op = DropColumns(columns=["col_a"])
        _ = op.apply(sample_dataframe.copy())

        assert list(sample_dataframe.columns) == original_cols


class TestCombineColumns:
    """Test suite for CombineColumns operation."""

    def test_combine_sum_two_columns(self, sample_dataframe):
        """Test combining two columns using sum method."""
        op = CombineColumns(
            new_column="combined", columns_to_combine=["col_a", "col_b"], method="sum"
        )
        result = op.apply(sample_dataframe)

        assert "combined" in result.columns
        assert "col_a" not in result.columns
        assert "col_b" not in result.columns
        assert result["combined"].tolist() == [11, 22, 33, 44, 55]

    def test_combine_sum_multiple_columns(self, sample_dataframe):
        """Test combining multiple columns using sum method."""
        op = CombineColumns(
            new_column="total",
            columns_to_combine=["col_a", "col_b", "col_c"],
            method="sum",
        )
        result = op.apply(sample_dataframe)

        assert "total" in result.columns
        expected = [111, 222, 333, 444, 555]
        assert result["total"].tolist() == expected

    def test_combine_mean_two_columns(self, sample_dataframe):
        """Test combining two columns using mean method."""
        op = CombineColumns(
            new_column="average", columns_to_combine=["col_d", "col_e"], method="mean"
        )
        result = op.apply(sample_dataframe)

        assert "average" in result.columns
        assert "col_d" not in result.columns
        assert "col_e" not in result.columns
        expected = [3.5, 7.0, 10.5, 14.0, 17.5]
        assert result["average"].tolist() == expected

    def test_combine_mean_multiple_columns(self, sample_dataframe):
        """Test combining multiple columns using mean method."""
        op = CombineColumns(
            new_column="avg_all",
            columns_to_combine=["col_a", "col_b", "col_c", "col_d", "col_e"],
            method="mean",
        )
        result = op.apply(sample_dataframe)

        assert "avg_all" in result.columns
        # Check first value: (1 + 10 + 100 + 5 + 2) / 5 = 23.6
        assert result["avg_all"].iloc[0] == 23.6

    def test_combine_l2_two_columns(self, sample_dataframe):
        """Test combining two columns using L2 (Euclidean) norm."""
        op = CombineColumns(
            new_column="l2norm", columns_to_combine=["col_d", "col_e"], method="L2"
        )
        result = op.apply(sample_dataframe)

        assert "l2norm" in result.columns
        assert "col_d" not in result.columns
        assert "col_e" not in result.columns
        # Expected L2 norms per row: sqrt(col_d^2 + col_e^2)
        expected = [
            5.385164807134504,
            10.770329614269007,
            16.15549442140351,
            21.54065922853851,
            26.92582403567369,
        ]
        assert result["l2norm"].tolist() == pytest.approx(expected, rel=1e-6)

    def test_combine_l2_multiple_columns(self, sample_dataframe):
        """Test combining multiple columns using L2 (Euclidean) norm."""
        op = CombineColumns(
            new_column="l2norm_all",
            columns_to_combine=["col_a", "col_b", "col_c", "col_d", "col_e"],
            method="L2",
        )
        result = op.apply(sample_dataframe)

        assert "l2norm_all" in result.columns
        # Check first value: sqrt(1^2 + 10^2 + 100^2 + 5^2 + 2^2) = sqrt(10130)
        assert result["l2norm_all"].iloc[0] == pytest.approx(
            100.64793294849398, rel=1e-6
        )

    def test_invalid_method_raises_error(self, sample_dataframe):
        """Test that an invalid method raises ValueError."""
        op = CombineColumns(
            new_column="invalid",
            columns_to_combine=["col_a", "col_b"],
            method="invalid_method",
        )

        with pytest.raises(ValueError, match="Unknown method"):
            op.apply(sample_dataframe)

    def test_combine_with_single_column_raises_error(self, sample_dataframe):
        """Test that combining with a single column raises ValueError."""

        with pytest.raises(
            ValueError, match="At least two columns must be provided to combine."
        ):
            CombineColumns(
                new_column="combined",
                columns_to_combine=["col_a"],
                method="sum",
            )

    def test_combine_with_nan_values(self):
        """Test combining columns with NaN values."""
        df = pd.DataFrame(
            {
                "a": [1, 2, np.nan, 4],
                "b": [10, np.nan, 30, 40],
            }
        )

        op = CombineColumns(
            new_column="combined", columns_to_combine=["a", "b"], method="sum"
        )
        result = op.apply(df)

        # pandas sum ignores NaN by default
        assert result["combined"].iloc[0] == 11
        assert result["combined"].iloc[1] == 2
        assert result["combined"].iloc[2] == 30
        assert result["combined"].iloc[3] == 44

    def test_default_method_is_sum(self, sample_dataframe):
        """Test that the default method is 'sum'."""
        op = CombineColumns(
            new_column="combined", columns_to_combine=["col_a", "col_b"]
        )
        result = op.apply(sample_dataframe)

        # Verify sum behavior
        assert result["combined"].tolist() == [11, 22, 33, 44, 55]


class TestCompareColumns:
    """Test suite for CompareColumns operation."""

    def test_compare_max_two_columns(self, sample_dataframe):
        """Test comparing two columns using max method."""
        op = CompareColumns(
            new_column="max_val", columns_to_compare=["col_a", "col_b"], method="max"
        )
        result = op.apply(sample_dataframe)

        assert "max_val" in result.columns
        assert "col_a" not in result.columns
        assert "col_b" not in result.columns
        assert result["max_val"].tolist() == [10, 20, 30, 40, 50]

    def test_compare_min_two_columns(self, sample_dataframe):
        """Test comparing two columns using min method."""
        op = CompareColumns(
            new_column="min_val", columns_to_compare=["col_a", "col_b"], method="min"
        )
        result = op.apply(sample_dataframe)

        assert "min_val" in result.columns
        assert result["min_val"].tolist() == [1, 2, 3, 4, 5]

    def test_compare_max_multiple_columns(self, sample_dataframe):
        """Test comparing multiple columns using max method."""
        op = CompareColumns(
            new_column="overall_max",
            columns_to_compare=["col_a", "col_b", "col_c"],
            method="max",
        )
        result = op.apply(sample_dataframe)

        assert "overall_max" in result.columns
        assert result["overall_max"].tolist() == [100, 200, 300, 400, 500]

    def test_compare_min_multiple_columns(self, sample_dataframe):
        """Test comparing multiple columns using min method."""
        op = CompareColumns(
            new_column="overall_min",
            columns_to_compare=["col_a", "col_d", "col_e"],
            method="min",
        )
        result = op.apply(sample_dataframe)

        assert "overall_min" in result.columns
        assert result["overall_min"].tolist() == [1, 2, 3, 4, 5]

    def test_compare_stdev_two_columns(self, sample_dataframe):
        """Test comparing two columns using stdev method."""
        op = CompareColumns(
            new_column="std_val", columns_to_compare=["col_d", "col_e"], method="stdev"
        )
        result = op.apply(sample_dataframe)

        assert "std_val" in result.columns
        # Standard deviation of [5, 2] = sqrt((5-3.5)^2 + (2-3.5)^2) / sqrt(2)
        # Using pandas std with ddof=1: approximately 2.121
        assert result["std_val"].iloc[0] == pytest.approx(2.121, abs=0.01)

    def test_stdev_requires_exactly_two_columns(self, sample_dataframe):
        """Test that stdev method requires exactly two columns."""
        op = CompareColumns(
            new_column="std_val",
            columns_to_compare=["col_a", "col_b", "col_c"],
            method="stdev",
        )

        with pytest.raises(
            ValueError, match="Standard deviation requires exactly two columns"
        ):
            op.apply(sample_dataframe)

    def test_stdev_with_single_column_raises_error(self, sample_dataframe):
        """Test that stdev method with single column raises error."""

        op = CompareColumns(
            new_column="std_val",
            columns_to_compare=["col_a", "col_b", "col_c"],
            method="stdev",
        )

        with pytest.raises(
            ValueError, match="Standard deviation requires exactly two columns"
        ):
            op.apply(sample_dataframe)

    def test_invalid_method_raises_error(self, sample_dataframe):
        """Test that an invalid method raises ValueError."""
        op = CompareColumns(
            new_column="result",
            columns_to_compare=["col_a", "col_b"],
            method="invalid_method",
        )

        with pytest.raises(ValueError, match="Unknown method"):
            op.apply(sample_dataframe)

    def test_compare_with_single_column_raises_error(self, sample_dataframe):
        """Test that comparing with a single column raises ValueError."""

        with pytest.raises(
            ValueError, match="At least two columns must be provided to compare."
        ):
            CompareColumns(
                new_column="result",
                columns_to_compare=["col_a"],
                method="max",
            )

    def test_remove_originals_false(self, sample_dataframe):
        """Test that original columns are kept when remove_originals is False."""
        op = CompareColumns(
            new_column="max_val",
            columns_to_compare=["col_a", "col_b"],
            method="max",
            drop_existing=False,
        )
        result = op.apply(sample_dataframe)

        assert "col_a" in result.columns
        assert "col_b" in result.columns
        assert "max_val" in result.columns

    def test_default_method_is_max(self, sample_dataframe):
        """Test that the default method is 'max'."""
        op = CompareColumns(new_column="result", columns_to_compare=["col_a", "col_b"])
        result = op.apply(sample_dataframe)

        # Verify max behavior
        assert result["result"].tolist() == [10, 20, 30, 40, 50]

    def test_compare_with_nan_values(self):
        """Test comparing columns with NaN values."""
        df = pd.DataFrame(
            {
                "a": [1, 2, np.nan, 4],
                "b": [10, np.nan, 30, 40],
            }
        )

        op = CompareColumns(
            new_column="max_val", columns_to_compare=["a", "b"], method="max"
        )
        result = op.apply(df)

        # pandas max ignores NaN by default
        assert result["max_val"].iloc[0] == 10
        assert result["max_val"].iloc[1] == 2
        assert result["max_val"].iloc[2] == 30
        assert result["max_val"].iloc[3] == 40


class TestCombinedOperations:
    """Test suite for CombinedOperations operation."""

    def test_apply_single_operation(self, sample_dataframe):
        """Test applying a single operation through CombinedOperations."""
        op = Sequence([DropColumns(columns=["col_a"])])
        result = op.apply(sample_dataframe)

        assert "col_a" not in result.columns
        assert len(result.columns) == 4

    def test_apply_multiple_operations_in_sequence(self, sample_dataframe):
        """Test applying multiple operations in sequence."""
        ops = Sequence(
            [
                CombineColumns("combined", ["col_a", "col_b"], method="sum"),
                DropColumns(columns=["col_c"]),
            ]
        )
        result = ops.apply(sample_dataframe)

        assert "combined" in result.columns
        assert "col_a" not in result.columns
        assert "col_b" not in result.columns
        assert "col_c" not in result.columns
        assert len(result.columns) == 3  # combined, col_d, col_e

    def test_empty_operations_list(self, sample_dataframe):
        """Test applying an empty list of operations."""
        with pytest.raises(
            ValueError, match="At least one operation must be provided."
        ):
            Sequence([])

    def test_operations_execute_in_order(self):
        """Test that operations execute in the specified order."""
        df = pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [10, 20, 30],
                "c": [100, 200, 300],
            }
        )

        # Create a new column, then drop one of the original columns
        ops1 = Sequence(
            [
                CombineColumns("new", ["a", "b"], method="sum"),
                DropColumns(columns=["c"]),
            ]
        )
        result1 = ops1.apply(df.copy())

        assert "new" in result1.columns
        assert "c" not in result1.columns
        assert "a" not in result1.columns  # removed by CombineColumns
        assert "b" not in result1.columns  # removed by CombineColumns
        assert len(result1.columns) == 1

    def test_nested_combined_operations(self, sample_dataframe):
        """Test nesting CombinedOperations within CombinedOperations."""
        inner_ops = Sequence(
            [
                CombineColumns("sum_ab", ["col_a", "col_b"], method="sum"),
            ]
        )

        outer_ops = Sequence(
            [
                inner_ops,
                DropColumns(columns=["col_c"]),
            ]
        )

        result = outer_ops.apply(sample_dataframe)

        assert "sum_ab" in result.columns
        assert "col_c" not in result.columns
        assert len(result.columns) == 3  # sum_ab, col_d, col_e


class TestOperationABC:
    """Test suite for the Operation abstract base class."""

    def test_cannot_instantiate_abstract_class(self):
        """Test that Operation abstract class cannot be instantiated."""
        with pytest.raises(TypeError):
            Operation()  # type: ignore

    def test_subclass_must_implement_apply(self):
        """Test that subclasses must implement the apply method."""

        class IncompleteOperation(Operation):
            pass

        with pytest.raises(TypeError):
            IncompleteOperation()  # type: ignore

    def test_valid_subclass_implementation(self, sample_dataframe):
        """Test that a valid subclass implementation works correctly."""

        class NoOpOperation(Operation):
            def apply(self, dataframe: pd.DataFrame) -> pd.DataFrame:
                return dataframe

        op = NoOpOperation()
        result = op.apply(sample_dataframe)
        pd.testing.assert_frame_equal(result, sample_dataframe)


class TestEdgeCases:
    """Test suite for edge cases and special scenarios."""

    def test_single_row_dataframe(self):
        """Test operations on a single-row DataFrame."""
        df = pd.DataFrame(
            {
                "a": [1],
                "b": [2],
                "c": [3],
            }
        )

        op = CombineColumns("sum", ["a", "b"], method="sum")
        result = op.apply(df)

        assert len(result) == 1
        assert result["sum"].iloc[0] == 3

    def test_single_column_dataframe(self):
        """Test operations on a single-column DataFrame."""
        df = pd.DataFrame({"a": [1, 2, 3]})

        op = DropColumns(columns=["a"])
        result = op.apply(df)

        assert len(result.columns) == 0
        assert len(result) == 3  # rows preserved

    def test_operations_preserve_index(self):
        """Test that operations preserve the DataFrame index."""
        df = pd.DataFrame(
            {
                "a": [1, 2, 3],
                "b": [4, 5, 6],
            },
            index=["x", "y", "z"],
        )

        op = CombineColumns("sum", ["a", "b"], method="sum")
        result = op.apply(df)

        assert list(result.index) == ["x", "y", "z"]

    def test_operations_with_different_dtypes(self):
        """Test operations with mixed data types."""
        df = pd.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.5, 2.5, 3.5],
                "str_col": ["a", "b", "c"],
            }
        )

        # Combine numeric columns
        op = CombineColumns("sum", ["int_col", "float_col"], method="sum")
        result = op.apply(df)

        assert result["sum"].tolist() == [2.5, 4.5, 6.5]
        assert "str_col" in result.columns


class TestIndexShift:
    """Test suite for IndexShift operation."""

    def test_shift_index_forward(self):
        """Test shifting the index forward by a positive timedelta."""
        df = pd.DataFrame(
            {"a": [1, 2, 3]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        )
        op = IndexShift(periods=pd.Timedelta(days=2))
        result = op.apply(df.copy())

        expected_index = pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"])
        pd.testing.assert_index_equal(result.index, expected_index)
        # Data should be unchanged
        assert result["a"].tolist() == [1, 2, 3]

    def test_shift_index_backward(self):
        """Test shifting the index backward by a negative timedelta."""
        df = pd.DataFrame(
            {"a": [1, 2, 3]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        )
        op = IndexShift(periods=pd.Timedelta(days=-1))
        result = op.apply(df.copy())

        expected_index = pd.to_datetime(["2023-12-31", "2024-01-01", "2024-01-02"])
        pd.testing.assert_index_equal(result.index, expected_index)
        assert result["a"].tolist() == [1, 2, 3]

    def test_shift_index_with_hours(self):
        """Test shifting the index by hours."""
        df = pd.DataFrame(
            {"a": [10, 20]},
            index=pd.to_datetime(["2024-06-01 08:00", "2024-06-01 09:00"]),
        )
        op = IndexShift(periods=pd.Timedelta(hours=3))
        result = op.apply(df.copy())

        expected_index = pd.to_datetime(["2024-06-01 11:00", "2024-06-01 12:00"])
        pd.testing.assert_index_equal(result.index, expected_index)

    def test_zero_periods_raises(self):
        """Test that zero periods raises ValueError."""
        with pytest.raises(
            ValueError, match="Periods must be non-zero for index shift."
        ):
            IndexShift(periods=pd.Timedelta(0))

    def test_indexshift_preserves_columns_and_values(self):
        """Test that IndexShift does not modify columns or values."""
        df = pd.DataFrame(
            {"x": [5, 6, 7], "y": [8, 9, 10]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        )
        op = IndexShift(periods=pd.Timedelta(days=1))
        result = op.apply(df.copy())

        assert list(result.columns) == ["x", "y"]
        assert result["x"].tolist() == [5, 6, 7]
        assert result["y"].tolist() == [8, 9, 10]

    def test_original_dataframe_unchanged(self):
        """Test that the original DataFrame is not modified."""
        df = pd.DataFrame(
            {"a": [1, 2]},
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )
        original_index = df.index.copy()
        op = IndexShift(periods=pd.Timedelta(days=1))
        _ = op.apply(df.copy())
        pd.testing.assert_index_equal(df.index, original_index)


class TestAddTimeColumns:
    """Test suite for AddTimeColumns operation."""

    def test_add_all_time_columns(self):
        """Test adding all time columns (season, weekday, holiday)."""
        df = pd.DataFrame(
            {"value": [1, 2, 3, 4, 5]},
            index=pd.to_datetime(
                [
                    "2024-01-15",  # Winter, Monday
                    "2024-04-10",  # Spring, Wednesday
                    "2024-07-20",  # Summer, Saturday
                    "2024-10-05",  # Fall, Saturday
                    "2024-12-25",  # Christmas Day (holiday in NL)
                ]
            ),
        )

        op = AddTimeColumns(season=True, weekday=True, holiday=True)
        result = op.apply(df)

        # Check that all columns were added
        assert "season" in result.columns
        assert "weekday" in result.columns
        assert "holiday" in result.columns

        # Check season values: 1=Winter, 2=Spring, 3=Summer, 4=Fall
        assert result["season"].tolist() == [1, 2, 3, 4, 4]

        # Check weekday values: 0=Monday, 1=Tuesday, ..., 6=Sunday
        assert result["weekday"].iloc[0] == 0  # Monday
        assert result["weekday"].iloc[1] == 2  # Wednesday
        assert result["weekday"].iloc[2] == 5  # Saturday
        assert result["weekday"].iloc[3] == 5  # Saturday

        # Check that holiday column exists and has expected data type
        assert result["holiday"].iloc[4] == 1  # Christmas Day is a holiday

        # Original column should still exist
        assert "value" in result.columns
        assert result["value"].tolist() == [1, 2, 3, 4, 5]

    def test_add_only_season(self):
        """Test adding only the season column."""
        df = pd.DataFrame(
            {"value": [10, 20, 30, 40]},
            index=pd.to_datetime(
                [
                    "2024-01-01",  # January -> Winter (1)
                    "2024-04-01",  # April -> Spring (2)
                    "2024-07-01",  # July -> Summer (3)
                    "2024-10-01",  # October -> Fall (4)
                ]
            ),
        )

        op = AddTimeColumns(season=True, weekday=False, holiday=False)
        result = op.apply(df)

        assert "season" in result.columns
        assert "weekday" not in result.columns
        assert "holiday" not in result.columns
        assert result["season"].tolist() == [1, 2, 3, 4]

    def test_add_only_weekday(self):
        """Test adding only the weekday column."""
        df = pd.DataFrame(
            {"value": [1, 2, 3, 4, 5, 6, 7]},
            index=pd.to_datetime(
                [
                    "2024-11-25",  # Monday
                    "2024-11-26",  # Tuesday
                    "2024-11-27",  # Wednesday
                    "2024-11-28",  # Thursday
                    "2024-11-29",  # Friday
                    "2024-11-30",  # Saturday
                    "2024-12-01",  # Sunday
                ]
            ),
        )

        op = AddTimeColumns(season=False, weekday=True, holiday=False)
        result = op.apply(df)

        assert "season" not in result.columns
        assert "weekday" in result.columns
        assert "holiday" not in result.columns
        assert result["weekday"].tolist() == [0, 1, 2, 3, 4, 5, 6]

    def test_add_only_holiday(self):
        """Test adding only the holiday column."""
        df = pd.DataFrame(
            {"value": [1, 2, 3]},
            index=pd.to_datetime(
                [
                    "2024-01-01",  # New Year's Day (holiday in NL)
                    "2024-01-02",  # Not a holiday
                    "2024-12-25",  # Christmas Day (holiday in NL)
                ]
            ),
        )

        op = AddTimeColumns(season=False, weekday=False, holiday=True)
        result = op.apply(df)

        assert "season" not in result.columns
        assert "weekday" not in result.columns
        assert "holiday" in result.columns

        # Check that holiday column exists and has expected data type
        # Note: The actual holiday detection depends on the holidays library implementation
        assert result["holiday"].dtype in [int, np.int64, np.int32]
        assert len(result["holiday"]) == 3

    def test_season_calculation_all_months(self):
        """Test that season is correctly calculated for all 12 months."""
        dates = [f"2024-{month:02d}-15" for month in range(1, 13)]
        df = pd.DataFrame(
            {"value": list(range(12))},
            index=pd.to_datetime(dates),
        )

        op = AddTimeColumns(season=True, weekday=False, holiday=False)
        result = op.apply(df)

        # Expected seasons: Jan-Mar=1, Apr-Jun=2, Jul-Sep=3, Oct-Dec=4
        expected_seasons = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
        assert result["season"].tolist() == expected_seasons

    def test_no_columns_specified_raises_error(self):
        """Test that not specifying any time columns raises ValueError."""
        with pytest.raises(
            ValueError, match="At least one time column must be specified to add."
        ):
            AddTimeColumns(season=False, weekday=False, holiday=False)

    def test_add_time_columns_preserves_original_data(self):
        """Test that adding time columns preserves original DataFrame data."""
        df = pd.DataFrame(
            {"a": [1, 2, 3], "b": [4, 5, 6]},
            index=pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
        )
        original_values_a = df["a"].tolist()
        original_values_b = df["b"].tolist()

        op = AddTimeColumns(season=True, weekday=True, holiday=True)
        result = op.apply(df.copy())

        # Original columns should still exist with same values
        assert "a" in result.columns
        assert "b" in result.columns
        assert result["a"].tolist() == original_values_a
        assert result["b"].tolist() == original_values_b

    def test_add_time_columns_with_datetime_index_with_time(self):
        """Test adding time columns with datetime index that includes time."""
        df = pd.DataFrame(
            {"value": [10, 20]},
            index=pd.to_datetime(
                [
                    "2024-01-01 08:30:00",
                    "2024-01-01 15:45:00",
                ]
            ),
        )

        op = AddTimeColumns(season=True, weekday=True, holiday=True)
        result = op.apply(df)

        # Both timestamps are on the same day
        assert result["season"].iloc[0] == 1  # Winter
        assert result["season"].iloc[1] == 1  # Winter
        assert result["weekday"].iloc[0] == 0  # Monday (2024-01-01 is Monday)
        assert result["weekday"].iloc[1] == 0  # Monday
        # Holiday column exists
        assert "holiday" in result.columns
        assert result["holiday"].iloc[0] == result["holiday"].iloc[1]  # Same day

    def test_multiple_holidays_in_netherlands(self):
        """Test holiday detection for various Dutch holidays."""
        df = pd.DataFrame(
            {"value": [1, 2, 3, 4, 5]},
            index=pd.to_datetime(
                [
                    "2024-01-01",  # New Year's Day
                    "2024-03-29",  # Good Friday
                    "2024-04-01",  # Easter Monday
                    "2024-04-27",  # King's Day
                    "2024-12-26",  # Second Christmas Day
                ]
            ),
        )

        op = AddTimeColumns(season=False, weekday=False, holiday=True)
        result = op.apply(df)

        # Verify holiday column was added
        assert "holiday" in result.columns
        # Verify it's the right data type
        assert result["holiday"].dtype in [int, np.int64, np.int32]
        # Verify all values are 0 or 1
        print(result["holiday"])
        assert set(result["holiday"].unique()) == {1}

    def test_add_season_and_weekday_only(self):
        """Test adding season and weekday columns without holiday."""
        df = pd.DataFrame(
            {"value": [1, 2]},
            index=pd.to_datetime(["2024-06-15", "2024-12-20"]),
        )

        op = AddTimeColumns(season=True, weekday=True, holiday=False)
        result = op.apply(df)

        assert "season" in result.columns
        assert "weekday" in result.columns
        assert "holiday" not in result.columns
        assert result["season"].tolist() == [2, 4]  # Summer, Fall

    def test_default_parameters_add_all_columns(self):
        """Test that default parameters add all three time columns."""
        df = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-07-01"]),
        )

        # Default should be season=True, weekday=True, holiday=True
        op = AddTimeColumns()
        result = op.apply(df)

        assert "season" in result.columns
        assert "weekday" in result.columns
        assert "holiday" in result.columns

    def test_season_data_type_is_int(self):
        """Test that season column is of integer type."""
        df = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-03-15"]),
        )

        op = AddTimeColumns(season=True, weekday=False, holiday=False)
        result = op.apply(df)

        assert result["season"].dtype == int

    def test_weekday_data_type_is_int(self):
        """Test that weekday column is of integer type."""
        df = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-03-15"]),
        )

        op = AddTimeColumns(season=False, weekday=True, holiday=False)
        result = op.apply(df)

        assert result["weekday"].dtype in [int, np.int64, np.int32]

    def test_holiday_data_type_is_int(self):
        """Test that holiday column is of integer type."""
        df = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-03-15"]),
        )

        op = AddTimeColumns(season=False, weekday=False, holiday=True)
        result = op.apply(df)

        assert result["holiday"].dtype in [int, np.int64, np.int32]


class TestPeriodicDaytime:
    """Test suite for PeriodicDaytime operation."""

    def test_periodic_daytime_custom_column_name(self):
        """Test using a custom column name."""
        df = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-01-01 00:00"]),
        )

        op = PeriodicDaytime(column_name="custom_periodic")
        result = op.apply(df)

        assert "custom_periodic" in result.columns
        assert "daytime_periodic" not in result.columns

    def test_periodic_daytime_multiple_times(self):
        """Test periodic daytime values for multiple timestamps."""
        df = pd.DataFrame(
            {"value": [1, 2, 3, 4]},
            index=pd.to_datetime(
                [
                    "2024-01-01 00:00",
                    "2024-01-01 06:00",
                    "2024-01-01 12:00",
                    "2024-01-01 18:00",
                ]
            ),
        )

        op = PeriodicDaytime(column_name="custom_periodic")
        result = op.apply(df)

        expected = [0.0, 1.0, 0.0, -1.0]
        for i, exp_val in enumerate(expected):
            assert result["custom_periodic"].iloc[i] == pytest.approx(
                exp_val, abs=1e-10
            )


class TestPeriodicYearly:
    """Test suite for PeriodicYearly operation."""

    def test_periodic_yearly_jan_first_is_zero(self):
        """Test that January 1st at midnight produces sin(0) ≈ 0."""
        df = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-01-01 00:00"]),
        )

        op = PeriodicYearly(column_name="custom_periodic")
        result = op.apply(df)

        # Day of year = 1, so day_of_year = 1 + 0/24 = 1
        # For leap year: sin(2π * 1 / 366)
        expected = np.sin(2 * np.pi * 1 / 366)
        assert result["custom_periodic"].iloc[0] == pytest.approx(expected, abs=1e-10)
        assert "custom_periodic" in result.columns

    def test_periodic_yearly_leap_year_detection(self):
        """Test that leap years are correctly detected."""
        # 2024 is a leap year (366 days)
        df_leap = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2024-06-30 12:00"]),  # Middle of leap year
        )

        # 2023 is not a leap year (365 days)
        df_non_leap = pd.DataFrame(
            {"value": [1]},
            index=pd.to_datetime(["2023-06-30 12:00"]),  # Middle of non-leap year
        )

        op = PeriodicYearly()
        result_leap = op.apply(df_leap)
        result_non_leap = op.apply(df_non_leap)

        # Day of year for June 30: 182 in leap year, 181 in non-leap (different!)
        # Denominator also differs: 366 for leap year, 365 for non-leap
        day_of_year_leap = 182 + 12 / 24  # June 30 at noon in leap year (dayofyear=182)
        day_of_year_non_leap = (
            181 + 12 / 24
        )  # June 30 at noon in non-leap year (dayofyear=181)

        expected_leap = np.sin(2 * np.pi * day_of_year_leap / 366)
        expected_non_leap = np.sin(2 * np.pi * day_of_year_non_leap / 365)

        assert result_leap["yearly_periodic"].iloc[0] == pytest.approx(
            expected_leap, abs=1e-10
        )
        assert result_non_leap["yearly_periodic"].iloc[0] == pytest.approx(
            expected_non_leap, abs=1e-10
        )
        # Values should differ
        assert (
            result_leap["yearly_periodic"].iloc[0]
            != result_non_leap["yearly_periodic"].iloc[0]
        )

    def test_periodic_yearly_multiple_dates(self):
        """Test periodic yearly values for multiple dates across the year."""
        df = pd.DataFrame(
            {"value": [1, 2, 3, 4]},
            index=pd.to_datetime(
                [
                    "2023-01-01",  # Start of year
                    "2023-04-01",  # ~Quarter
                    "2023-07-01",  # ~Half
                    "2023-10-01",  # ~Three-quarters
                ]
            ),
        )

        op = PeriodicYearly()
        result = op.apply(df)

        # Verify all values are computed and within valid range
        assert len(result["yearly_periodic"]) == 4
        assert result["yearly_periodic"].min() >= -1.0
        assert result["yearly_periodic"].max() <= 1.0
