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

from decimal import Decimal

import pandas as pd
import polars as pl
import pytest
from datacompy.comparator.numeric import (
    PandasNumericComparator,
    PolarsNumericComparator,
)


# tests for PolarsNumericComparator
def _polars_compare(comparator, df, **kwargs):
    return comparator.compare(
        pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], **kwargs
    )


def test_polars_numeric_comparator_exact_match():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_approximate_match():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.001, 2.002, 3.003]})
    result = df.select(
        _polars_compare(comparator, df, rtol=1e-3, atol=1e-3)
    ).to_series()
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_default_tolerance_depends_on_order():
    # np.isclose semantics: |a - b| <= atol + rtol * |b|
    comparator = PolarsNumericComparator()
    left = pl.DataFrame({"a": [100.0], "b": [101.005]})
    right = pl.DataFrame({"a": [101.005], "b": [100.0]})
    for df, expected in [(left, [True]), (right, [False])]:
        result = df.select(
            _polars_compare(comparator, df, rtol=0.01, atol=0)
        ).to_series()
        assert result.to_list() == expected


def test_polars_numeric_comparator_symmetric_tolerance():
    # math.isclose semantics: |a - b| <= max(rtol * max(|a|, |b|), atol)
    comparator = PolarsNumericComparator()
    left = pl.DataFrame({"a": [100.0, 1.0], "b": [101.005, 1.5]})
    right = pl.DataFrame({"a": [101.005, 1.5], "b": [100.0, 1.0]})
    results = [
        df.select(_polars_compare(comparator, df, rtol=0.01, atol=0, symmetric=True))
        .to_series()
        .to_list()
        for df in (left, right)
    ]
    assert results[0] == results[1] == [True, False]


def test_polars_numeric_comparator_symmetric_tolerance_nan():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": [float("nan"), float("nan"), 1.0],
            "b": [float("nan"), 1.0, float("nan")],
        }
    )
    result = df.select(
        _polars_compare(comparator, df, rtol=0.1, atol=0.1, symmetric=True)
    ).to_series()
    assert result.to_list() == [True, False, False]


def test_polars_numeric_comparator_symmetric_is_stricter():
    # the symmetric rule takes the larger tolerance instead of adding them, so
    # with both set it can reject a pair the default accepts
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [1.0], "b": [1.015]})
    for symmetric, expected in [(False, [True]), (True, [False])]:
        result = df.select(
            _polars_compare(comparator, df, rtol=0.01, atol=0.01, symmetric=symmetric)
        ).to_series()
        assert result.to_list() == expected


@pytest.mark.parametrize("symmetric", [False, True])
def test_polars_numeric_comparator_infinity_handling(symmetric):
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": [float("inf"), float("inf"), float("-inf")],
            "b": [float("inf"), float("-inf"), float("inf")],
        }
    )
    result = df.select(
        _polars_compare(comparator, df, rtol=1.0, atol=1.0, symmetric=symmetric)
    ).to_series()
    assert result.to_list() == [True, False, False]


def test_polars_numeric_comparator_type_casting():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],  # Integer type
            "b": [1.0, 2.0, 3.0],  # Float type
        }
    )
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, True]


def test_polars_numeric_comparator_nan_handling():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [1.0, float("nan"), 3.0], "b": [1.0, float("nan"), 3.0]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, True, True]


@pytest.mark.parametrize("tolerance", [{}, {"rtol": 0.1, "atol": 0.1}])
def test_polars_numeric_comparator_null_matches_nan(tolerance):
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [1.0, None, 3.0, None], "b": [1.0, float("nan"), 3.0, 4.0]})
    result = df.select(_polars_compare(comparator, df, **tolerance)).to_series()
    assert result.to_list() == [True, True, True, False]


def test_polars_numeric_comparator_high_precision_decimals_exact():
    # Float64 cannot tell these apart, so zero tolerance must compare exactly
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": [Decimal("1.00000000000000000001"), Decimal("2.5"), None],
            "b": [Decimal("1.00000000000000000002"), Decimal("2.5"), None],
        },
        schema={"a": pl.Decimal(38, 20), "b": pl.Decimal(38, 20)},
    )
    result = df.select(_polars_compare(comparator, df, rtol=0, atol=0)).to_series()
    assert result.to_list() == [False, True, True]


def test_polars_numeric_comparator_mismatch():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.5, 3.0]})
    result = df.select(_polars_compare(comparator, df)).to_series()
    assert result.to_list() == [True, False, True]


def test_polars_numeric_comparator_error_handling():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": ["a", "b", "c"],  # Invalid type for numeric comparison
            "b": ["x", "y", "z"],  # Invalid type for numeric comparison
        }
    )
    result = _polars_compare(comparator, df)
    assert result is None


def test_polars_numeric_comparator_large_integers_exact():
    # Integers above 2**53 are not distinct as floats, so without a tolerance they must be
    # compared exactly
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": [2**60, 2**60 + 1, 5, None, None],
            "b": [2**60 + 1, 2**60 + 1, 5, None, 1],
        }
    )
    result = df.select(_polars_compare(comparator, df, rtol=0, atol=0)).to_series()
    assert result.to_list() == [False, True, True, True, False]


def test_polars_numeric_comparator_large_integers_with_tolerance():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame({"a": [2**60], "b": [2**60 + 1]})
    result = df.select(_polars_compare(comparator, df, rtol=1e-5, atol=0)).to_series()
    assert result.to_list() == [True]


def test_polars_numeric_comparator_uint64_and_mixed_widths():
    comparator = PolarsNumericComparator()
    df = pl.DataFrame(
        {
            "a": pl.Series([2**64 - 1, 2**31 - 1], dtype=pl.UInt64),
            "b": pl.Series([2**64 - 2, 2**31 - 1], dtype=pl.UInt64),
        }
    )
    result = df.select(_polars_compare(comparator, df, rtol=0, atol=0)).to_series()
    assert result.to_list() == [False, True]
    df = pl.DataFrame(
        {
            "a": pl.Series([2**31 - 1], dtype=pl.Int32),
            "b": pl.Series([2**31 - 1], dtype=pl.Int64),
        }
    )
    result = df.select(_polars_compare(comparator, df, rtol=0, atol=0)).to_series()
    assert result.to_list() == [True]


# tests for PandasNumericComparator
def test_pandas_numeric_comparator_exact_match():
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.0, 2.0, 3.0])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_approximate_match():
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.001, 2.002, 3.003])
    result = comparator.compare(col1, col2, rtol=1e-3, atol=1e-3)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_default_tolerance_depends_on_order():
    # np.isclose semantics: |a - b| <= atol + rtol * |b|
    comparator = PandasNumericComparator()
    left = comparator.compare(
        pd.Series([100.0]), pd.Series([101.005]), rtol=0.01, atol=0
    )
    right = comparator.compare(
        pd.Series([101.005]), pd.Series([100.0]), rtol=0.01, atol=0
    )
    assert left.tolist() == [True]
    assert right.tolist() == [False]


def test_pandas_numeric_comparator_symmetric_tolerance():
    # math.isclose semantics: |a - b| <= max(rtol * max(|a|, |b|), atol)
    comparator = PandasNumericComparator()
    left = comparator.compare(
        pd.Series([100.0, 1.0]),
        pd.Series([101.005, 1.5]),
        rtol=0.01,
        atol=0,
        symmetric=True,
    )
    right = comparator.compare(
        pd.Series([101.005, 1.5]),
        pd.Series([100.0, 1.0]),
        rtol=0.01,
        atol=0,
        symmetric=True,
    )
    assert left.tolist() == right.tolist() == [True, False]


def test_pandas_numeric_comparator_symmetric_tolerance_nan():
    comparator = PandasNumericComparator()
    result = comparator.compare(
        pd.Series([float("nan"), float("nan"), 1.0]),
        pd.Series([float("nan"), 1.0, float("nan")]),
        rtol=0.1,
        atol=0.1,
        symmetric=True,
    )
    assert result.tolist() == [True, False, False]


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("tolerance", [0, 0.01])
def test_pandas_numeric_comparator_decimal_nan(symmetric, tolerance):
    # comparing Decimal("NaN") raises decimal.InvalidOperation, which must fall
    # back to a float comparison instead of crashing
    comparator = PandasNumericComparator()
    result = comparator.compare(
        pd.Series([Decimal("NaN"), Decimal("1.0"), Decimal("NaN")]),
        pd.Series([Decimal("NaN"), Decimal("1.0"), Decimal("2.0")]),
        rtol=tolerance,
        atol=tolerance,
        symmetric=symmetric,
    )
    assert result.tolist() == [True, True, False]


def test_pandas_numeric_comparator_type_casting():
    comparator = PandasNumericComparator()
    col1 = pd.Series([1, 2, 3])  # Integer type
    col2 = pd.Series([1.0, 2.0, 3.0])  # Float type
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


def test_pandas_numeric_comparator_nan_handling():
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, float("nan"), 3.0])
    col2 = pd.Series([1.0, float("nan"), 3.0])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, True, True]


@pytest.mark.parametrize("symmetric", [False, True])
def test_pandas_numeric_comparator_infinity_handling(symmetric):
    comparator = PandasNumericComparator()
    result = comparator.compare(
        pd.Series([float("inf"), float("inf"), float("-inf")]),
        pd.Series([float("inf"), float("-inf"), float("inf")]),
        rtol=1.0,
        atol=1.0,
        symmetric=symmetric,
    )
    assert result.tolist() == [True, False, False]


def test_pandas_numeric_comparator_mismatch():
    comparator = PandasNumericComparator()
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.0, 2.5, 3.0])
    result = comparator.compare(col1, col2)
    assert result.tolist() == [True, False, True]


def test_pandas_numeric_comparator_error_handling():
    comparator = PandasNumericComparator()
    col1 = pd.Series(["a", "b", "c"])  # Invalid type for numeric comparison
    col2 = pd.Series(["x", "y", "z"])  # Invalid type for numeric comparison
    result = comparator.compare(col1, col2)
    assert result is None

    # different lengths
    col1 = pd.Series([1.0, 2.0, 3.0])
    col2 = pd.Series([1.0, 2.5, 3.0, 4.0])
    result = comparator.compare(col1, col2)
    assert result is None


def test_pandas_numeric_comparator_large_integers_exact():
    # Integers above 2**53 are not distinct as floats, so without a tolerance they must be
    # compared exactly
    comparator = PandasNumericComparator()
    col1 = pd.Series([2**60, 2**60 + 1, 5])
    col2 = pd.Series([2**60 + 1, 2**60 + 1, 5])
    result = comparator.compare(col1, col2, rtol=0, atol=0)
    assert result.tolist() == [False, True, True]

    col1 = pd.Series([2**60, None, None, 3], dtype="Int64")
    col2 = pd.Series([2**60 + 1, None, 1, 3], dtype="Int64")
    result = comparator.compare(col1, col2, rtol=0, atol=0)
    assert result.tolist() == [False, True, False, True]


def test_pandas_numeric_comparator_large_integers_with_tolerance():
    comparator = PandasNumericComparator()
    col1 = pd.Series([2**60])
    col2 = pd.Series([2**60 + 1])
    result = comparator.compare(col1, col2, rtol=1e-5, atol=0)
    assert result.tolist() == [True]


def test_pandas_numeric_comparator_large_integers_uint64():
    # UInt64 values near 2**64 are not distinct as floats either
    comparator = PandasNumericComparator()
    col1 = pd.Series([2**64 - 2, 5], dtype="UInt64")
    col2 = pd.Series([2**64 - 3, 5], dtype="UInt64")
    result = comparator.compare(col1, col2, rtol=0, atol=0)
    assert result.tolist() == [False, True]


def test_pandas_numeric_comparator_high_precision_decimals_exact():
    # Float64 cannot tell these apart, so zero tolerance must compare exactly
    comparator = PandasNumericComparator()
    col1 = pd.Series(
        [Decimal("1.00000000000000000001"), Decimal("2.5"), None, Decimal("1.0")]
    )
    col2 = pd.Series([Decimal("1.00000000000000000002"), Decimal("2.50"), None, None])
    result = comparator.compare(col1, col2, rtol=0, atol=0)
    assert result.tolist() == [False, True, True, False]


def test_pandas_numeric_comparator_high_precision_arrow_decimals_exact():
    pa = pytest.importorskip("pyarrow")
    comparator = PandasNumericComparator()
    dtype = pd.ArrowDtype(pa.decimal128(38, 20))
    col1 = pd.Series(
        [Decimal("1.00000000000000000001"), Decimal("2.5"), None], dtype=dtype
    )
    col2 = pd.Series(
        [Decimal("1.00000000000000000002"), Decimal("2.5"), None], dtype=dtype
    )
    result = comparator.compare(col1, col2, rtol=0, atol=0)
    assert result.tolist() == [False, True, True]


def test_pandas_numeric_comparator_high_precision_decimals_with_tolerance():
    # with a tolerance set, decimals are still compared approximately
    comparator = PandasNumericComparator()
    col1 = pd.Series([Decimal("1.00000000000000000001")])
    col2 = pd.Series([Decimal("1.00000000000000000002")])
    result = comparator.compare(col1, col2, rtol=1e-5, atol=0)
    assert result.tolist() == [True]


def test_pandas_numeric_comparator_signaling_nan_decimal():
    # comparing Decimal("sNaN") raises decimal.InvalidOperation, which must not
    # escape the exact comparison
    comparator = PandasNumericComparator()
    result = comparator.compare(
        pd.Series([Decimal("sNaN"), Decimal("1.0")]),
        pd.Series([Decimal("1.0"), Decimal("1.0")]),
        rtol=0,
        atol=0,
    )
    assert len(result) == 2
