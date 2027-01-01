#
# Copyright 2026 Capital One Services, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from datetime import date, datetime, time
from unittest import mock

import numpy as np
import pandas as pd
import polars as pl
import pytest
from datacompy.comparator.string import (
    PandasStringComparator,
    PolarsStringComparator,
    pandas_compare_string_and_date_columns,
)


# tests for PolarsStringComparator
def _polars_compare(comparator, df, left="a", right="b", **kwargs):
    return comparator.compare(
        pl.col(left),
        pl.col(right),
        df.schema[left],
        df.schema[right],
        **kwargs,
    )


def test_polars_string_comparator_exact_match():
    comparator = PolarsStringComparator()
    df = pl.DataFrame({"a": ["a", "b", "c"], "b": ["a", "b", "c"]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, True]


def test_polars_string_comparator_case_space_insensitivity():
    comparator = PolarsStringComparator()
    df = pl.DataFrame({"a": ["a", "b", "c    "], "b": ["A", "   b  ", "C"]})

    for ignore_case, ignore_space, expected in [
        (True, True, [True, True, True]),
        (True, False, [True, False, False]),
        (False, True, [False, True, False]),
        (False, False, [False, False, False]),
    ]:
        result = df.select(
            _polars_compare(
                comparator,
                df,
                ignore_case=ignore_case,
                ignore_space=ignore_space,
            )
        ).to_series()
        assert result.to_list() == expected


def test_polars_string_comparator_none_handling():
    comparator = PolarsStringComparator()
    df = pl.DataFrame({"a": ["a", "b", None], "b": ["a", "b", None]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, True]


def test_polars_string_comparator_all_null_columns():
    comparator = PolarsStringComparator()
    df = pl.DataFrame({"a": [None, None, None], "b": [None, None, None]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, True]


def test_polars_string_comparator_all_null_vs_string():
    comparator = PolarsStringComparator()
    df = pl.DataFrame({"a": [None, None, None], "b": ["a", None, "c"]})
    result1 = df.select(_polars_compare(comparator, df)).to_series().to_list()
    result2 = (
        df.select(_polars_compare(comparator, df, left="b", right="a"))
        .to_series()
        .to_list()
    )
    assert result1 == [False, True, False]
    assert result2 == [False, True, False]


def test_polars_string_comparator_empty_null_columns():
    comparator = PolarsStringComparator()
    df = pl.DataFrame(
        {"a": pl.Series([], dtype=pl.Null), "b": pl.Series([], dtype=pl.Null)}
    )
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.dtype == pl.Boolean
    assert result.to_list() == []


def test_polars_string_comparator_mismatch():
    comparator = PolarsStringComparator()
    df = pl.DataFrame({"a": ["a", "b", "c"], "b": ["a", "b", "d"]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, False]


def test_polars_string_comparator_error_handling():
    comparator = PolarsStringComparator()
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],  # Invalid type for string comparison
            "b": [4, 5, 6],  # Invalid type for string comparison
        }
    )
    result = _polars_compare(comparator, df)
    assert result is None


def test_polars_string_comparator_mixed_temporal_types_cast_to_string():
    comparator = PolarsStringComparator()
    df = pl.DataFrame(
        {
            "date": pl.Series([date(2023, 1, 1), None], dtype=pl.Date),
            "time": pl.Series([time(12, 30), None], dtype=pl.Time),
        }
    )

    result = df.select(
        _polars_compare(comparator, df, left="date", right="time")
    ).to_series()

    assert result.to_list() == [False, True]


@pytest.mark.parametrize("time_zone", ["UTC", "America/New_York"])
def test_polars_string_comparator_string_vs_tz_aware_datetime(time_zone):
    comparator = PolarsStringComparator()
    datetimes = pl.Series(
        [datetime(2020, 1, 1), datetime(2020, 1, 1, 5), datetime(2020, 1, 1), None]
    ).dt.replace_time_zone("UTC")
    df = pl.DataFrame(
        {
            "str": [
                "2020-01-01T00:00:00+00:00",
                "2020-01-01T00:00:00-05:00",
                "abc",
                None,
            ],
            "dt": datetimes.dt.convert_time_zone(time_zone),
        }
    )

    result = df.select(
        _polars_compare(comparator, df, left="str", right="dt")
    ).to_series()

    assert result.to_list() == [True, True, False, True]


def test_polars_string_comparator_plain_string_reads_as_column_time_zone():
    comparator = PolarsStringComparator()
    df = pl.DataFrame(
        {
            "str": ["2020-01-01 00:00:00", "2020-01-01 05:00:00"],
            "dt": pl.Series(
                [datetime(2020, 1, 1), datetime(2020, 1, 1)]
            ).dt.replace_time_zone("America/New_York"),
        }
    )

    result = df.select(
        _polars_compare(comparator, df, left="str", right="dt")
    ).to_series()

    assert result.to_list() == [True, False]


def test_polars_string_comparator_separately_built_categoricals():
    comparator = PolarsStringComparator()
    left = pl.Series(["x", "y", None, "z"], dtype=pl.Categorical)
    right = pl.Series(["y", "y", None, "z"], dtype=pl.Categorical)
    df = pl.DataFrame({"a": left, "b": right})

    result = df.select(_polars_compare(comparator, df)).to_series()

    assert result.to_list() == [False, True, True, True]


def test_polars_string_comparator_enums():
    comparator = PolarsStringComparator()
    enum_abc = pl.Enum(["A", "B", "C"])
    df = pl.DataFrame(
        {
            "a": pl.Series(["A", "B", None, "C"], dtype=enum_abc),
            "b": pl.Series(["B", "B", None, "C"], dtype=enum_abc),
        }
    )

    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [False, True, True, True]

    # Different Enum category sets and category ordering compare by label.
    df_diff_cats = pl.DataFrame(
        {
            "a": pl.Series(["A", "B", None], dtype=pl.Enum(["A", "B"])),
            "b": pl.Series(["B", "B", None], dtype=pl.Enum(["C", "B"])),
        }
    )
    result_diff = df_diff_cats.select(
        _polars_compare(comparator, df_diff_cats)
    ).to_series()
    assert result_diff.to_list() == [False, True, True]

    # Enum comparison matches Categorical: ignore_space/ignore_case do not normalize.
    df_exact = pl.DataFrame(
        {
            "a": pl.Series(["A", "  a  "], dtype=pl.Enum(["A", "  a  "])),
            "b": pl.Series(["A", "A"], dtype=pl.Enum(["A", "  a  "])),
        }
    )
    result_exact = df_exact.select(
        _polars_compare(comparator, df_exact, ignore_space=True, ignore_case=True)
    ).to_series()
    assert result_exact.to_list() == [True, False]


def test_polars_string_comparator_enum_vs_categorical():
    comparator = PolarsStringComparator()
    df = pl.DataFrame(
        {
            "enum_col": pl.Series(["A", "B", None], dtype=pl.Enum(["A", "B", "C"])),
            "cat_col": pl.Series(["A", "C", None], dtype=pl.Categorical),
        }
    )

    assert df.select(
        _polars_compare(comparator, df, left="enum_col", right="cat_col")
    ).to_series().to_list() == [True, False, True]
    assert df.select(
        _polars_compare(comparator, df, left="cat_col", right="enum_col")
    ).to_series().to_list() == [True, False, True]


# tests for PandasStringComparator
def test_pandas_string_comparator_exact_match():
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", "c"])
    col2 = pd.Series(["a", "b", "c"])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_string_comparator_case_space_insensitivity():
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", "c    "])
    col2 = pd.Series(["A", "   b  ", "C"])
    result = comparator.compare(col1, col2, ignore_case=True, ignore_space=True)
    assert result.tolist() == [True, True, True]

    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", "c    "])
    col2 = pd.Series(["A", "   b  ", "C"])
    result = comparator.compare(col1, col2, ignore_case=True, ignore_space=False)
    assert result.tolist() == [True, False, False]

    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", "c    "])
    col2 = pd.Series(["A", "   b  ", "C"])
    result = comparator.compare(col1, col2, ignore_case=False, ignore_space=True)
    assert result.tolist() == [False, True, False]

    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", "c    "])
    col2 = pd.Series(["A", "   b  ", "C"])
    result = comparator.compare(col1, col2, ignore_case=False, ignore_space=False)
    assert result.tolist() == [False, False, False]


def test_pandas_string_comparator_nan_handling():
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", float("nan")])
    col2 = pd.Series(["a", "b", float("nan")])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_string_comparator_mismatch():
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b", "c"])
    col2 = pd.Series(["a", "b", "d"])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, False]


def test_pandas_string_comparator_error_handling():
    comparator = PandasStringComparator()
    col1 = pd.Series([1, 2, 3])  # Invalid type for string comparison
    col2 = pd.Series([4, 5, 6])  # Invalid type for string comparison
    result = comparator.compare(col1, col2)
    assert result is None

    # different lengths
    col1 = pd.Series(["x", "y", "z"])
    col2 = pd.Series(["x", "y", "z", "c"])
    result = comparator.compare(col1, col2)
    assert result is None


def test_pandas_string_comparator_all_null_object_columns():
    comparator = PandasStringComparator()
    col1 = pd.Series([None, None, None], dtype=object)
    col2 = pd.Series([None, None, None], dtype=object)
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_string_comparator_all_null_object_vs_string():
    comparator = PandasStringComparator()
    col1 = pd.Series([None, None, None], dtype=object)
    col2 = pd.Series(["a", None, "c"])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [False, True, False]


def test_pandas_compare_string_and_date_columns():
    # Test matching string and date columns
    str_col = pd.Series(["2023-01-01", "2023-02-01", "2023-03-01"])
    date_col = pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"])
    result = pandas_compare_string_and_date_columns(str_col, date_col)
    assert result.tolist() == [True, True, True]

    # Test mismatched values
    str_col = pd.Series(["2023-01-01", "2023-02-02", "2023-03-01"])
    date_col = pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"])
    result = pandas_compare_string_and_date_columns(str_col, date_col)
    assert result.tolist() == [True, False, True]

    # Test null handling
    str_col = pd.Series(["2023-01-01", None, "2023-03-01"])
    date_col = pd.to_datetime(["2023-01-01", pd.NaT, "2023-03-01"])
    result = pandas_compare_string_and_date_columns(str_col, date_col)
    assert result.tolist() == [True, True, True]

    # Test mixed format dates
    str_col = pd.Series(["Jan 1 2023", "02-01-2023", "March 1, 2023"])
    date_col = pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"])
    result = pandas_compare_string_and_date_columns(str_col, date_col)
    assert result.tolist() == [True, True, True]

    # Test invalid date strings
    str_col = pd.Series(["not a date", "also not a date", "2023-03-01"])
    date_col = pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"])
    result = pandas_compare_string_and_date_columns(str_col, date_col)
    assert result.tolist() == [False, False, True]


def test_pandas_string_comparator_string_fallback_returns_booleans():
    """The last-ditch fallback must return booleans, not the index values."""
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", "b"], index=[7, 9])
    col2 = pd.Series(["a", "b"], index=[7, 9])

    # Force every comparison attempt in the string branch to fail so the
    # fallback is the only path left.
    with (
        mock.patch.object(pd.Series, "fillna", side_effect=Exception("boom")),
        mock.patch.object(pd.Series, "astype", side_effect=Exception("boom")),
    ):
        result = comparator.compare(col1, col2)

    assert result.dtype == bool
    assert result.tolist() == [False, False]
    assert result.index.tolist() == [7, 9]


def test_pandas_string_comparator_mixed_fallback_returns_booleans():
    """Same fallback, reached through the mixed-dtype branch."""
    comparator = PandasStringComparator()
    col1 = pd.Series([1, "a"], index=[7, 9])
    col2 = pd.Series([1, "a"], index=[7, 9])

    with mock.patch.object(pd.Series, "astype", side_effect=Exception("boom")):
        result = comparator.compare(col1, col2)

    assert result.dtype == bool
    assert result.tolist() == [False, False]
    assert result.index.tolist() == [7, 9]


@pytest.mark.parametrize(
    "dtype",
    [None, object, pd.StringDtype("python"), pd.StringDtype("pyarrow")],
)
def test_pandas_string_comparator_null_does_not_match_datacompy_null(dtype):
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", None, "DATACOMPY_NULL", None], dtype=dtype)
    col2 = pd.Series(["a", "DATACOMPY_NULL", "DATACOMPY_NULL", None], dtype=dtype)

    for left, right in [(col1, col2), (col2, col1)]:
        result = comparator.compare(left, right, ignore_space=False, ignore_case=False)
        assert result.dtype == bool
        assert result.tolist() == [True, False, True, True]


def test_pandas_string_comparator_null_does_not_match_normalized_sentinel():
    comparator = PandasStringComparator()
    col1 = pd.Series(["a", np.nan, np.nan])
    col2 = pd.Series(["a", "datacompy_null", "  DATACOMPY_NULL  "])

    result = comparator.compare(col1, col2, ignore_space=True, ignore_case=True)
    assert result.dtype == bool
    assert result.tolist() == [True, False, False]


def test_pandas_string_comparator_categorical_null_does_not_match_sentinel():
    comparator = PandasStringComparator()
    col1 = pd.Series(
        pd.Categorical(
            ["a", None, None, "DATACOMPY_NULL", None],
            categories=["a", "DATACOMPY_NULL"],
        )
    )
    col2 = pd.Series(
        pd.Categorical(
            ["a", "DATACOMPY_NULL", "nan", "DATACOMPY_NULL", None],
            categories=["a", "DATACOMPY_NULL", "nan"],
        )
    )

    result = comparator.compare(col1, col2, ignore_space=False, ignore_case=False)
    assert result.dtype == bool
    assert result.tolist() == [True, False, False, True, True]


def test_pandas_string_comparator_mixed_null_does_not_match_datacompy_null():
    comparator = PandasStringComparator()
    col1 = pd.Series([1, np.nan, np.nan, "DATACOMPY_NULL", None], dtype=object)
    col2 = pd.Series(
        [1, "DATACOMPY_NULL", "nan", "DATACOMPY_NULL", np.nan], dtype=object
    )

    result = comparator.compare(col1, col2)
    assert result.dtype == bool
    assert result.tolist() == [True, False, False, True, True]


def test_pandas_compare_string_and_date_null_does_not_match_datacompy_null():
    str_col = pd.Series(["not-a-date", "DATACOMPY_NULL", "NaT", None, "2023-01-01"])
    date_col = pd.to_datetime(["2023-01-01", pd.NaT, pd.NaT, pd.NaT, "2023-01-01"])

    result = pandas_compare_string_and_date_columns(str_col, date_col)
    assert result.dtype == bool
    assert result.tolist() == [False, False, False, True, True]
