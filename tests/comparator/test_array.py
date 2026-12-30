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

import numpy as np
import pandas as pd
import polars as pl
from datacompy.comparator.array import (
    PandasArrayLikeComparator,
    PolarsArrayLikeComparator,
)
from datacompy.pandas import columns_equal


# Pandas
def test_pandas_compare_equal_arrays():
    # Setup
    col1 = pd.Series([np.array([1, 2]), np.array([3, 4])])
    col2 = pd.Series([np.array([1, 2]), np.array([3, 4])])
    comparator = PandasArrayLikeComparator()

    # Execute
    result = comparator.compare(col1, col2)

    # Assert
    assert isinstance(result, pd.Series)
    assert result.all()


def test_pandas_compare_equal_lists():
    # Setup
    col1 = pd.Series([[1, 2], [3, 4]])
    col2 = pd.Series([[1, 2], [3, 4]])
    comparator = PandasArrayLikeComparator()

    # Execute
    result = comparator.compare(col1, col2)

    # Assert
    assert isinstance(result, pd.Series)
    assert result.all()


def test_pandas_compare_unequal_arrays():
    # Setup
    col1 = pd.Series([np.array([1, 2]), np.array([3, 4])])
    col2 = pd.Series([np.array([1, 2]), np.array([3, 5])])
    comparator = PandasArrayLikeComparator()

    # Execute
    result = comparator.compare(col1, col2)

    # Assert
    assert isinstance(result, pd.Series)
    assert not result.all()
    assert result.tolist() == [True, False]


def test_pandas_compare_unequal_lists():
    # Setup
    col1 = pd.Series([[1, 2], [3, 4]])
    col2 = pd.Series([[1, 2], [3, 5]])
    comparator = PandasArrayLikeComparator()

    # Execute
    result = comparator.compare(col1, col2)

    # Assert
    assert isinstance(result, pd.Series)
    assert not result.all()
    assert result.tolist() == [True, False]


def test_pandas_compare_with_nans():
    # Setup
    col1 = pd.Series([np.array([1, np.nan]), np.array([3, 4])])
    col2 = pd.Series([np.array([1, np.nan]), np.array([3, 4])])
    comparator = PandasArrayLikeComparator()

    # Execute
    result = comparator.compare(col1, col2)

    # Assert
    assert isinstance(result, pd.Series)
    assert result.all()


def test_pandas_compare_keeps_index():
    col1 = pd.Series([[1, 2], [3, 4], [5]], index=[10, 30, 20])
    col2 = pd.Series([[1, 2], [3, 5], [5]], index=[10, 30, 20])
    comparator = PandasArrayLikeComparator()

    result = comparator.compare(col1, col2)

    pd.testing.assert_series_equal(
        result, pd.Series([True, False, True], index=[10, 30, 20])
    )


def test_pandas_compare_string_lists():
    col1 = pd.Series([["a", "b"], ["c"]])
    col2 = pd.Series([["a", "b"], ["d"]])
    comparator = PandasArrayLikeComparator()

    result = comparator.compare(col1, col2)

    assert isinstance(result, pd.Series)
    assert result.tolist() == [True, False]


def test_pandas_compare_string_lists_with_none():
    col1 = pd.Series([["a", None], ["b"]])
    col2 = pd.Series([["a", None], ["c"]])
    comparator = PandasArrayLikeComparator()

    result = comparator.compare(col1, col2)

    assert isinstance(result, pd.Series)
    assert result.tolist() == [True, False]


def test_pandas_compare_mixed_int_string_lists():
    col1 = pd.Series([[1, "a"], [2, "b"]])
    col2 = pd.Series([[1, "a"], [2, "c"]])
    comparator = PandasArrayLikeComparator()

    result = comparator.compare(col1, col2)

    assert isinstance(result, pd.Series)
    assert result.tolist() == [True, False]


def test_pandas_compare_nan_string_coercion():
    # Known quirk: a mixed str/NaN list is coerced to strings by numpy, so a
    # real NaN compares equal to the literal string "nan" on the fallback path.
    col1 = pd.Series([["a", np.nan]])
    col2 = pd.Series([["a", "nan"]])
    comparator = PandasArrayLikeComparator()

    result = comparator.compare(col1, col2)

    assert isinstance(result, pd.Series)
    assert result.tolist() == [True]


def test_pandas_compare_with_null_rows():
    col1 = pd.Series([np.array([1, 2]), None, np.array([3]), None, np.nan])
    col2 = pd.Series([[1, 2], None, None, [4], None])
    comparator = PandasArrayLikeComparator()

    result = comparator.compare(col1, col2)

    assert isinstance(result, pd.Series)
    assert result.tolist() == [True, True, False, False, True]


def test_pandas_compare_long_arrays_with_null_rows():
    # numpy shortens the text of long arrays, so these two look the same as strings
    left = np.arange(2000)
    right = left.copy()
    right[1000] = -1
    col1 = pd.Series([left, left, None])
    col2 = pd.Series([left, right, None])

    assert columns_equal(col1, col2).tolist() == [True, False, True]


def test_pandas_compare_different_shapes():
    # Setup
    col1 = pd.Series([np.array([1, 2]), np.array([3, 4]), np.array([3, 4])])
    col2 = pd.Series([np.array([1, 2, 3]), np.array([3, 4, 5])])
    comparator = PandasArrayLikeComparator()

    # Execute
    result = comparator.compare(col1, col2)

    # Assert
    assert result is None


def test_pandas_compare_non_array_like():
    # integers
    col1 = pd.Series([1, 2])
    col2 = pd.Series([1, 2])
    comparator = PandasArrayLikeComparator()
    result = comparator.compare(col1, col2)
    assert result is None

    # floats
    col1 = pd.Series([1.0, 2.0])
    col2 = pd.Series([1.0, 2.0])
    comparator = PandasArrayLikeComparator()
    result = comparator.compare(col1, col2)
    assert result is None

    # dict
    col1 = pd.Series([{"a": 1}, {"b": 2}])
    col2 = pd.Series([{"a": 1}, {"b": 2}])
    comparator = PandasArrayLikeComparator()
    result = comparator.compare(col1, col2)
    assert result is None


# Polars
def _polars_compare(comparator, df):
    return comparator.compare(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])


def test_polars_compare_equal_arrays():
    # Setup
    df = pl.DataFrame({"a": [[1, 2], [3, 4]], "b": [[1, 2], [3, 6]]})
    comparator = PolarsArrayLikeComparator()

    # Execute
    result = df.select(_polars_compare(comparator, df)).to_series()

    # Assert
    assert result.to_list() == [True, False]


def test_polars_compare_unequal_arrays():
    # Setup
    df = pl.DataFrame({"a": [[1, 2], [3, 4]], "b": [[1, 2], [3, 5]]})
    comparator = PolarsArrayLikeComparator()

    # Execute
    result = df.select(_polars_compare(comparator, df)).to_series()

    # Assert
    assert result.to_list() == [True, False]


def test_polars_compare_with_nulls():
    # Setup
    df = pl.DataFrame({"a": [[1, None], [3, 4]], "b": [[1, None], [3, 4]]})
    comparator = PolarsArrayLikeComparator()

    # Execute
    result = df.select(_polars_compare(comparator, df)).to_series()

    # Assert
    assert result.to_list() == [True, True]


def test_polars_compare_non_array():
    # integers
    df = pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    comparator = PolarsArrayLikeComparator()
    result = _polars_compare(comparator, df)
    assert result is None

    # floats
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    comparator = PolarsArrayLikeComparator()
    result = _polars_compare(comparator, df)
    assert result is None

    # dicts
    df = pl.DataFrame({"a": [{"a": 1}, {"b": 2}], "b": [{"a": 1}, {"b": 2}]})
    comparator = PolarsArrayLikeComparator()
    result = _polars_compare(comparator, df)
    assert result is None
