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

"""
Testing out the datacompy functionality
"""

import io
import logging
import os
import re
import sys
import tempfile
from datetime import date, datetime
from decimal import Decimal
from unittest import mock

import datacompy
import numpy as np
import pandas as pd
import pytest
from datacompy.comparator.base import BaseComparator
from datacompy.comparator.string import pandas_normalize_string_column
from datacompy.pandas import (
    PandasCompare,
    calculate_max_diff,
    columns_equal,
    generate_id_within_group,
    temp_column_name,
)
from pandas.testing import assert_frame_equal, assert_series_equal
from pytest import raises

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)


def test_numeric_columns_equal_abs():
    data = """a|b|expected
1|1|True
2|2.1|True
3|4|False
4|NULL|False
NULL|4|False
NULL|NULL|True"""
    df = pd.read_csv(io.StringIO(data), sep="|")
    actual_out = columns_equal(df.a, df.b, abs_tol=0.2)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_numeric_columns_equal_rel():
    data = """a|b|expected
1|1|True
2|2.1|True
3|4|False
4|NULL|False
NULL|4|False
NULL|NULL|True"""
    df = pd.read_csv(io.StringIO(data), sep="|")
    actual_out = columns_equal(df.a, df.b, rel_tol=0.2)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_string_pyarrow_columns_equal():
    data = """a|b|expected
Hi|Hi|True
Yo|Yo|True
Hey|Hey |False
résumé|resume|False
résumé|résumé|True
💩|💩|True
💩|🤔|False
 | |True
  | |False
datacompy|DataComPy|False
something||False
|something|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|")
    actual_out = columns_equal(
        df.a.astype("string[python]"), df.b.astype("string[pyarrow]"), rel_tol=0.2
    )
    expect_out = df["expected"]
    assert (actual_out == expect_out).all()


def test_large_integer_columns_compared_exactly():
    df1 = pd.DataFrame({"id": [1, 2], "v": [2**60, 2**60 + 1]})
    df2 = pd.DataFrame({"id": [1, 2], "v": [2**60 + 1, 2**60 + 1]})
    assert columns_equal(df1["v"], df2["v"]).tolist() == [False, True]
    compare = PandasCompare(df1, df2, join_columns="id")
    assert not compare.matches()
    assert compare.intersect_rows["v_match"].tolist() == [False, True]


def test_string_columns_equal():
    data = """a|b|expected
Hi|Hi|True
Yo|Yo|True
Hey|Hey |False
résumé|resume|False
résumé|résumé|True
💩|💩|True
💩|🤔|False
 | |True
  | |False
datacompy|DataComPy|False
something||False
|something|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|")
    actual_out = columns_equal(df.a, df.b, rel_tol=0.2)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_string_columns_equal_with_ignore_spaces():
    data = """a|b|expected
Hi|Hi|True
Yo|Yo|True
Hey|Hey |True
résumé|resume|False
résumé|résumé|True
💩|💩|True
💩|🤔|False
 | |True
  |       |True
datacompy|DataComPy|False
something||False
|something|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|", keep_default_na=False)
    actual_out = columns_equal(df.a, df.b, rel_tol=0.2, ignore_spaces=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_string_columns_equal_with_ignore_spaces_and_case():
    data = """a|b|expected
Hi|Hi|True
Yo|Yo|True
Hey|Hey |True
résumé|resume|False
résumé|résumé|True
💩|💩|True
💩|🤔|False
 | |True
  |       |True
datacompy|DataComPy|True
something||False
|something|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|", keep_default_na=False)
    actual_out = columns_equal(
        df.a, df.b, rel_tol=0.2, ignore_spaces=True, ignore_case=True
    )
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_date_columns_equal():
    data = """a|b|expected
2017-01-01|2017-01-01|True
2017-01-02|2017-01-02|True
2017-10-01|2017-10-10|False
2017-01-01||False
|2017-01-01|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|")
    # First compare just the strings
    actual_out = columns_equal(df.a, df.b, rel_tol=0.2)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Then compare converted to datetime objects
    df["a"] = pd.to_datetime(df["a"])
    df["b"] = pd.to_datetime(df["b"])
    actual_out = columns_equal(df.a, df.b, rel_tol=0.2)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)
    # and reverse
    actual_out_rev = columns_equal(df.b, df.a, rel_tol=0.2)
    assert_series_equal(expect_out, actual_out_rev, check_names=False)


def test_date_columns_equal_with_ignore_spaces():
    data = """a|b|expected
2017-01-01|2017-01-01   |True
2017-01-02  |2017-01-02|True
2017-10-01  |2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|", keep_default_na=False)
    # First compare just the strings
    actual_out = columns_equal(df.a, df.b, rel_tol=0.2, ignore_spaces=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Then compare converted to datetime objects
    try:
        df["a"] = pd.to_datetime(df["a"], format="mixed")
        df["b"] = pd.to_datetime(df["b"], format="mixed")
    except ValueError:
        df["a"] = pd.to_datetime(df["a"])
        df["b"] = pd.to_datetime(df["b"])

    actual_out = columns_equal(df.a, df.b, rel_tol=0.2, ignore_spaces=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)
    # and reverse
    actual_out_rev = columns_equal(df.b, df.a, rel_tol=0.2, ignore_spaces=True)
    assert_series_equal(expect_out, actual_out_rev, check_names=False)


def test_date_columns_equal_with_ignore_spaces_and_case():
    data = """a|b|expected
2017-01-01|2017-01-01   |True
2017-01-02  |2017-01-02|True
2017-10-01  |2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||True"""
    df = pd.read_csv(io.StringIO(data), sep="|", keep_default_na=False)
    # First compare just the strings
    actual_out = columns_equal(
        df.a, df.b, rel_tol=0.2, ignore_spaces=True, ignore_case=True
    )
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Then compare converted to datetime objects
    try:
        df["a"] = pd.to_datetime(df["a"], format="mixed")
        df["b"] = pd.to_datetime(df["b"], format="mixed")
    except ValueError:
        df["a"] = pd.to_datetime(df["a"])
        df["b"] = pd.to_datetime(df["b"])

    actual_out = columns_equal(df.a, df.b, rel_tol=0.2, ignore_spaces=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)
    # and reverse
    actual_out_rev = columns_equal(df.b, df.a, rel_tol=0.2, ignore_spaces=True)
    assert_series_equal(expect_out, actual_out_rev, check_names=False)


def test_date_columns_unequal():
    """I want datetime fields to match with dates stored as strings"""
    df = pd.DataFrame([{"a": "2017-01-01", "b": "2017-01-02"}, {"a": "2017-01-01"}])
    df["a_dt"] = pd.to_datetime(df["a"])
    df["b_dt"] = pd.to_datetime(df["b"])
    assert columns_equal(df.a, df.a_dt).all()
    assert columns_equal(df.b, df.b_dt).all()
    assert columns_equal(df.a_dt, df.a).all()
    assert columns_equal(df.b_dt, df.b).all()
    assert not columns_equal(df.b_dt, df.a).any()
    assert not columns_equal(df.a_dt, df.b).any()
    assert not columns_equal(df.a, df.b_dt).any()
    assert not columns_equal(df.b, df.a_dt).any()


def test_bad_date_columns():
    """If strings can't be coerced into dates then fall back to just checking the string version as a last resort."""
    df = pd.DataFrame(
        [{"a": "2017-01-01", "b": "2017-01-01"}, {"a": "2017-01-01", "b": "217-01-01"}]
    )
    df["a_dt"] = pd.to_datetime(df["a"])
    assert columns_equal(df.a_dt, df.b).tolist() == [True, False]


def test_rounded_date_columns():
    """If strings can't be coerced into dates then it should be false for the
    whole column.
    """
    df = pd.DataFrame(
        [
            {"a": "2017-01-01", "b": "2017-01-01 00:00:00.000000", "exp": True},
            {"a": "2017-01-01", "b": "2017-01-01 00:00:00.123456", "exp": False},
            {"a": "2017-01-01", "b": "2017-01-01 00:00:01.000000", "exp": False},
            {"a": "2017-01-01", "b": "2017-01-01 00:00:00", "exp": True},
        ]
    )
    try:
        df["a_dt"] = pd.to_datetime(df["a"], format="mixed")
    except ValueError:
        df["a_dt"] = pd.to_datetime(df["a"])
    actual = columns_equal(df.a_dt, df.b)
    expected = df["exp"]
    assert_series_equal(actual, expected, check_names=False)


def test_decimal_float_columns_equal():
    df = pd.DataFrame(
        [
            {"a": Decimal("1"), "b": 1, "expected": True},
            {"a": Decimal("1.3"), "b": 1.3, "expected": True},
            {"a": Decimal("1.000003"), "b": 1.000003, "expected": True},
            {"a": Decimal("1.000000004"), "b": 1.000000003, "expected": False},
            {"a": Decimal("1.3"), "b": 1.2, "expected": False},
            {"a": np.nan, "b": np.nan, "expected": True},
            {"a": np.nan, "b": 1, "expected": False},
            {"a": Decimal("1"), "b": np.nan, "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_float_columns_equal_rel():
    df = pd.DataFrame(
        [
            {"a": Decimal("1"), "b": 1, "expected": True},
            {"a": Decimal("1.3"), "b": 1.3, "expected": True},
            {"a": Decimal("1.000003"), "b": 1.000003, "expected": True},
            {"a": Decimal("1.000000004"), "b": 1.000000003, "expected": True},
            {"a": Decimal("1.3"), "b": 1.2, "expected": False},
            {"a": np.nan, "b": np.nan, "expected": True},
            {"a": np.nan, "b": 1, "expected": False},
            {"a": Decimal("1"), "b": np.nan, "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b, abs_tol=0.001)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_columns_equal():
    df = pd.DataFrame(
        [
            {"a": Decimal("1"), "b": Decimal("1"), "expected": True},
            {"a": Decimal("1.3"), "b": Decimal("1.3"), "expected": True},
            {"a": Decimal("1.000003"), "b": Decimal("1.000003"), "expected": True},
            {
                "a": Decimal("1.000000004"),
                "b": Decimal("1.000000003"),
                "expected": False,
            },
            {"a": Decimal("1.3"), "b": Decimal("1.2"), "expected": False},
            {"a": np.nan, "b": np.nan, "expected": True},
            {"a": np.nan, "b": Decimal("1"), "expected": False},
            {"a": Decimal("1"), "b": np.nan, "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_columns_equal_rel():
    df = pd.DataFrame(
        [
            {"a": Decimal("1"), "b": Decimal("1"), "expected": True},
            {"a": Decimal("1.3"), "b": Decimal("1.3"), "expected": True},
            {"a": Decimal("1.000003"), "b": Decimal("1.000003"), "expected": True},
            {
                "a": Decimal("1.000000004"),
                "b": Decimal("1.000000003"),
                "expected": True,
            },
            {"a": Decimal("1.3"), "b": Decimal("1.2"), "expected": False},
            {"a": np.nan, "b": np.nan, "expected": True},
            {"a": np.nan, "b": Decimal("1"), "expected": False},
            {"a": Decimal("1"), "b": np.nan, "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b, abs_tol=0.001)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_infinity_and_beyond():
    df = pd.DataFrame(
        [
            {"a": np.inf, "b": np.inf, "expected": True},
            {"a": -np.inf, "b": -np.inf, "expected": True},
            {"a": -np.inf, "b": np.inf, "expected": False},
            {"a": np.inf, "b": -np.inf, "expected": False},
            {"a": 1, "b": 1, "expected": True},
            {"a": 1, "b": 0, "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_mixed_column():
    df = pd.DataFrame(
        [
            {"a": "hi", "b": "hi", "expected": True},
            {"a": 1, "b": 1, "expected": True},
            {"a": np.inf, "b": np.inf, "expected": True},
            {"a": Decimal("1"), "b": Decimal("1"), "expected": True},
            {"a": 1, "b": "1", "expected": True},
            {"a": 1, "b": "yo", "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_mixed_column_with_ignore_spaces():
    df = pd.DataFrame(
        [
            {"a": "hi", "b": "hi ", "expected": False},
            {"a": 1, "b": 1, "expected": True},
            {"a": np.inf, "b": np.inf, "expected": True},
            {"a": Decimal("1"), "b": Decimal("1"), "expected": True},
            {"a": 1, "b": "1 ", "expected": False},
            {"a": 1, "b": "yo ", "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b, ignore_spaces=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_mixed_column_with_ignore_spaces_and_case():
    df = pd.DataFrame(
        [
            {"a": "hi", "b": "hi ", "expected": False},
            {"a": 1, "b": 1, "expected": True},
            {"a": np.inf, "b": np.inf, "expected": True},
            {"a": Decimal("1"), "b": Decimal("1"), "expected": True},
            {"a": 1, "b": "1 ", "expected": False},
            {"a": 1, "b": "yo ", "expected": False},
            {"a": "Hi", "b": "hI ", "expected": False},
            {"a": "HI", "b": "HI ", "expected": False},
            {"a": "hi", "b": "hi ", "expected": False},
        ]
    )
    actual_out = columns_equal(df.a, df.b, ignore_spaces=True, ignore_case=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_all_null_object_column_equal():
    df = pd.DataFrame({"a": [None, None, None], "b": [None, None, None]})
    actual_out = columns_equal(df.a, df.b)
    assert actual_out.tolist() == [True, True, True]


def test_all_null_object_column_compare_matches():
    df1 = pd.DataFrame({"id": [1, 2, 3], "note": [None, None, None]})
    df2 = pd.DataFrame({"id": [1, 2, 3], "note": [None, None, None]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["id"])
    assert compare.matches()


def test_categorical_column():
    df = pd.DataFrame(
        {
            "idx": [1, 2, 3],
            "foo": ["A", "B", np.nan],
            "bar": ["A", "B", np.nan],
            "foo_bad": ["    A   ", "B", np.nan],
        }
    )
    for col in ("foo", "bar", "foo_bad"):
        df[col] = df[col].astype("category")

    actual_out = columns_equal(df.foo, df.bar, ignore_spaces=True, ignore_case=True)
    assert actual_out.all()
    compare = datacompy.PandasCompare(df, df, join_columns=["idx"])
    assert compare.intersect_rows["foo_match"].all()
    assert compare.intersect_rows["bar_match"].all()


# ``columns_equal`` compares positionally, it stamps ``col_1``'s index onto the
# result, but most Pandas operations align on labels. Columns whose indexes
# disagree therefore used to be compared row-by-label, which either raised
# (``Series.eq`` reindexing to the union) or silently answered a different
# question. The tests below pin the positional contract for every comparator.
#
# Same length, no labels in common. Values are identical position-by-position,
# so the correct answer is True everywhere.
ALIGNMENT_LEFT_LABELS = [0, 1]
ALIGNMENT_RIGHT_LABELS = [2, 3]


@pytest.mark.parametrize(
    ("name", "left", "right"),
    [
        ("numeric", [1, 2], [1, 2]),
        ("boolean", [True, False], [True, False]),
        ("string", ["a", "b"], ["a", "b"]),
        ("array_like", [[1], [2]], [[1], [2]]),
    ],
)
def test_disjoint_labels_compare_positionally(name, left, right):
    col_1 = pd.Series(left, index=ALIGNMENT_LEFT_LABELS)
    col_2 = pd.Series(right, index=ALIGNMENT_RIGHT_LABELS)

    result = columns_equal(col_1, col_2)

    assert result.dtype == bool
    assert result.tolist() == [True, True]
    assert result.index.tolist() == ALIGNMENT_LEFT_LABELS


@pytest.mark.parametrize(
    ("name", "left", "right", "expected"),
    [
        ("numeric", [1, 2], [1, 99], [True, False]),
        ("boolean", [True, False], [True, True], [True, False]),
        ("string", ["a", "b"], ["a", "z"], [True, False]),
    ],
)
def test_disjoint_labels_still_detect_mismatches(name, left, right, expected):
    """Alignment must not paper over real differences."""
    col_1 = pd.Series(left, index=ALIGNMENT_LEFT_LABELS)
    col_2 = pd.Series(right, index=ALIGNMENT_RIGHT_LABELS)

    assert columns_equal(col_1, col_2).tolist() == expected


def test_partially_overlapping_labels():
    col_1 = pd.Series([True, True], index=[0, 1])
    col_2 = pd.Series([True, True], index=[1, 2])

    result = columns_equal(col_1, col_2)

    assert result.tolist() == [True, True]
    assert result.index.tolist() == [0, 1]


def test_reordered_labels_compare_positionally():
    """Same label set in a different order used to silently change the answer."""
    col_1 = pd.Series([True, False, True], index=[0, 1, 2])
    col_2 = pd.Series([False, True, True], index=[1, 0, 2])

    assert columns_equal(col_1, col_2).tolist() == [False, False, True]


def test_reordered_labels_agree_across_dtypes():
    """Boolean and numeric must not disagree on structurally identical data."""
    col_1 = pd.Series([True, False, True], index=[0, 1, 2])
    col_2 = pd.Series([False, True, True], index=[1, 0, 2])

    as_boolean = columns_equal(col_1, col_2)
    as_numeric = columns_equal(col_1.astype(int), col_2.astype(int))

    assert as_boolean.tolist() == as_numeric.tolist()


def test_filtered_column_against_fresh_column():
    """Filtering keeps the original labels -- a realistic source of the gap."""
    source = pd.DataFrame(
        {"keep": [True, False, True, True], "flag": [True, True, True, True]}
    )
    filtered = source[source["keep"]]["flag"]  # labels 0, 2, 3
    fresh = pd.Series([True, True, True])  # labels 0, 1, 2

    result = columns_equal(filtered, fresh)

    assert result.tolist() == [True, True, True]
    assert result.index.tolist() == [0, 2, 3]


def test_nullable_boolean_dtype_survives_alignment():
    col_1 = pd.Series([True, None], index=ALIGNMENT_LEFT_LABELS, dtype="boolean")
    col_2 = pd.Series([True, None], index=ALIGNMENT_RIGHT_LABELS, dtype="boolean")

    assert columns_equal(col_1, col_2).tolist() == [True, True]


def test_datetime_dtype_survives_alignment():
    stamps = pd.to_datetime(["2020-01-01", "2020-01-02"])
    col_1 = pd.Series(stamps, index=ALIGNMENT_LEFT_LABELS)
    col_2 = pd.Series(stamps, index=ALIGNMENT_RIGHT_LABELS)

    assert columns_equal(col_1, col_2).tolist() == [True, True]


def test_matching_labels_are_untouched():
    col_1 = pd.Series([True, False, True])
    col_2 = pd.Series([True, True, True])

    assert columns_equal(col_1, col_2).tolist() == [True, False, True]


def test_duplicate_labels():
    col_1 = pd.Series([True, False], index=[0, 0])
    col_2 = pd.Series([True, False], index=[0, 0])

    assert columns_equal(col_1, col_2).tolist() == [True, True]


def test_different_lengths_fall_through_to_false():
    """Unequal lengths keep the pre-existing all-False behaviour."""
    col_1 = pd.Series([True, True])
    col_2 = pd.Series([True, True, True])

    result = columns_equal(col_1, col_2)

    assert result.tolist() == [False, False]
    assert result.index.tolist() == [0, 1]


def test_columns_equal_without_matching_comparator_is_null_safe():
    """Unclaimed pairs fall through to both-null-True rather than all-False."""

    class NeverMatches(BaseComparator):
        def compare(self, *args, **kwargs):
            return None

    # Force the fallback with a comparator that declines every pair.
    col_1 = pd.Series([1, None])
    col_2 = pd.Series([2, None])

    assert columns_equal(col_1, col_2, comparators=[NeverMatches()]).tolist() == [
        False,
        True,
    ]


def test_columns_equal_fallback_unequal_lengths_with_nulls():
    """Unequal lengths still return a boolean Series; the unpaired row is False."""

    class NeverMatches(BaseComparator):
        def compare(self, *args, **kwargs):
            return None

    col_1 = pd.Series([None, None])
    col_2 = pd.Series([None])

    result = columns_equal(col_1, col_2, comparators=[NeverMatches()])

    assert result.tolist() == [True, False]
    assert result.index.tolist() == [0, 1]


def test_caller_series_is_not_mutated():
    """Alignment must not rewrite the index of the caller's column."""
    col_1 = pd.Series([True, True], index=ALIGNMENT_LEFT_LABELS)
    col_2 = pd.Series([True, True], index=ALIGNMENT_RIGHT_LABELS)

    columns_equal(col_1, col_2)

    assert col_1.index.tolist() == ALIGNMENT_LEFT_LABELS
    assert col_2.index.tolist() == ALIGNMENT_RIGHT_LABELS


def test_compare_df_setter_bad():
    df = pd.DataFrame([{"a": 1, "A": 2}, {"a": 2, "A": 2}])
    with raises(TypeError, match="df1 must be a pandas DataFrame"):
        datacompy.PandasCompare("a", "a", ["a"])
    with raises(ValueError, match="df1 must have all columns from join_columns"):
        datacompy.PandasCompare(df, df.copy(), ["b"])
    with raises(ValueError, match="df1 must have unique column names"):
        datacompy.PandasCompare(df, df.copy(), ["a"])
    df_dupe = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    assert datacompy.PandasCompare(df_dupe, df_dupe.copy(), ["a", "b"]).df1.equals(
        df_dupe
    )


def test_compare_df_setter_good():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pd.DataFrame([{"A": 1, "B": 2}, {"A": 2, "B": 3}])
    compare = datacompy.PandasCompare(df1, df2, ["a"])
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)
    assert compare.join_columns == ["a"]
    compare = datacompy.PandasCompare(df1, df2, ["A", "b"])
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)
    assert compare.join_columns == ["a", "b"]


def test_compare_df_setter_different_cases():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pd.DataFrame([{"A": 1, "b": 2}, {"A": 2, "b": 3}])
    compare = datacompy.PandasCompare(df1, df2, ["a"])
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)


def test_compare_df_setter_bad_index():
    df = pd.DataFrame([{"a": 1, "A": 2}, {"a": 2, "A": 2}])
    with raises(TypeError, match="df1 must be a pandas DataFrame"):
        datacompy.PandasCompare("a", "a", on_index=True)
    with raises(ValueError, match="df1 must have unique column names"):
        datacompy.PandasCompare(df, df.copy(), on_index=True)


def test_compare_on_index_and_join_columns():
    df = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    with raises(Exception, match="Only provide on_index or join_columns"):
        datacompy.PandasCompare(df, df.copy(), on_index=True, join_columns=["a"])

    with raises(
        ValueError, match="Either join_columns must be provide or on_index must be True"
    ):
        datacompy.PandasCompare(df, df.copy(), on_index=False, join_columns=None)


def test_compare_df_setter_good_index():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    compare = datacompy.PandasCompare(df1, df2, on_index=True)
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)


def test_columns_overlap():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    compare = datacompy.PandasCompare(df1, df2, ["a"])
    assert compare.df1_unq_columns() == set()
    assert compare.df2_unq_columns() == set()
    assert compare.intersect_columns() == {"a", "b"}


def test_columns_no_overlap():
    df1 = pd.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}])
    df2 = pd.DataFrame([{"a": 1, "b": 2, "d": "oh"}, {"a": 2, "b": 3, "d": "ya"}])
    compare = datacompy.PandasCompare(df1, df2, ["a"])
    assert compare.df1_unq_columns() == {"c"}
    assert compare.df2_unq_columns() == {"d"}
    assert compare.intersect_columns() == {"a", "b"}


def test_columns_maintain_order_through_set_operations():
    df1 = pd.DataFrame(
        [
            (("A"), (0), (1), (2), (3), (4), (-2)),
            (("B"), (0), (2), (2), (3), (4), (-3)),
        ],
        columns=["join", "f", "g", "b", "h", "a", "c"],
    )
    df2 = pd.DataFrame(
        [
            (("A"), (0), (1), (2), (-1), (4), (-3)),
            (("B"), (1), (2), (3), (-1), (4), (-2)),
        ],
        columns=["join", "e", "h", "b", "a", "g", "d"],
    )
    compare = datacompy.PandasCompare(df1, df2, ["join"])
    assert list(compare.df1_unq_columns()) == ["f", "c"]
    assert list(compare.df2_unq_columns()) == ["e", "d"]
    assert list(compare.intersect_columns()) == ["join", "g", "b", "h", "a"]


def test_10k_rows():
    rng = np.random.default_rng()
    df1 = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["b", "c"])
    df1.reset_index(inplace=True)
    df1.columns = ["a", "b", "c"]
    df2 = df1.copy()
    df2["b"] = df2["b"] + 0.1
    compare_tol = datacompy.PandasCompare(df1, df2, ["a"], abs_tol=0.2)
    assert compare_tol.matches()
    assert len(compare_tol.df1_unq_rows) == 0
    assert len(compare_tol.df2_unq_rows) == 0
    assert compare_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert compare_tol.intersect_rows_match()

    compare_no_tol = datacompy.PandasCompare(df1, df2, ["a"])
    assert not compare_no_tol.matches()
    assert len(compare_no_tol.df1_unq_rows) == 0
    assert len(compare_no_tol.df2_unq_rows) == 0
    assert compare_no_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_no_tol.all_columns_match()
    assert compare_no_tol.all_rows_overlap()
    assert not compare_no_tol.intersect_rows_match()


def test_subset(caplog):
    caplog.set_level(logging.DEBUG)
    df1 = pd.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}])
    df2 = pd.DataFrame([{"a": 1, "c": "hi"}])
    comp = datacompy.PandasCompare(df1, df2, ["a"])
    assert comp.subset()
    assert "Checking equality" in caplog.text


def test_not_subset(caplog):
    caplog.set_level(logging.INFO)
    df1 = pd.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}])
    df2 = pd.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "great"}])
    comp = datacompy.PandasCompare(df1, df2, ["a"])
    assert not comp.subset()
    assert "c: 1 / 2 (50.00%) match" in caplog.text


def test_large_subset():
    rng = np.random.default_rng()
    df1 = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["b", "c"])
    df1.reset_index(inplace=True)
    df1.columns = ["a", "b", "c"]
    df2 = df1[["a", "b"]].sample(50).copy()
    comp = datacompy.PandasCompare(df1, df2, ["a"])
    assert not comp.matches()
    assert comp.subset()


def test_string_joiner():
    df1 = pd.DataFrame([{"ab": 1, "bc": 2}, {"ab": 2, "bc": 2}])
    df2 = pd.DataFrame([{"ab": 1, "bc": 2}, {"ab": 2, "bc": 2}])
    compare = datacompy.PandasCompare(df1, df2, "ab")
    assert compare.matches()


def test_decimal_with_joins():
    df1 = pd.DataFrame([{"a": Decimal("1"), "b": 2}, {"a": Decimal("2"), "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, "a")
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_decimal_with_nulls():
    df1 = pd.DataFrame([{"a": 1, "b": Decimal("2")}, {"a": 2, "b": Decimal("2")}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}, {"a": 3, "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, "a")
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_strings_with_joins():
    df1 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, "a")
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_index_joining():
    df1 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, on_index=True)
    assert compare.matches()


def test_index_joining_strings_i_guess():
    df1 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df1.index = df1["a"]
    df2.index = df2["a"]
    df1.index.name = df2.index.name = None
    compare = datacompy.PandasCompare(df1, df2, on_index=True)
    assert compare.matches()


def test_index_joining_non_overlapping():
    df1 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pd.DataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    compare = datacompy.PandasCompare(df1, df2, on_index=True)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.intersect_rows_match()
    assert len(compare.df1_unq_rows) == 0
    assert len(compare.df2_unq_rows) == 1
    assert list(compare.df2_unq_rows["a"]) == ["back fo mo"]


def test_temp_column_name():
    df1 = pd.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pd.DataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_0"


def test_temp_column_name_one_has():
    df1 = pd.DataFrame([{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}])
    df2 = pd.DataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_1"


def test_temp_column_name_both_have_temp_1():
    df1 = pd.DataFrame([{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}])
    df2 = pd.DataFrame(
        [
            {"_temp_0": "hi", "b": 2},
            {"_temp_0": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_1"


def test_temp_column_name_both_have_temp_2():
    df1 = pd.DataFrame([{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}])
    df2 = pd.DataFrame(
        [
            {"_temp_0": "hi", "b": 2},
            {"_temp_1": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_2"


def test_temp_column_name_one_already():
    df1 = pd.DataFrame([{"_temp_1": "hi", "b": 2}, {"_temp_1": "bye", "b": 2}])
    df2 = pd.DataFrame(
        [
            {"_temp_1": "hi", "b": 2},
            {"_temp_1": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_0"


# Duplicate testing!
def test_simple_dupes_one_field():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_two_fields():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 2}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a", "b"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_index():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df1.index = df1["a"]
    df2.index = df2["a"]
    df1.index.name = df2.index.name = None
    compare = datacompy.PandasCompare(df1, df2, on_index=True)
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_two_vals_1():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_two_vals_2():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    assert not compare.matches()
    assert len(compare.df1_unq_rows) == 1
    assert len(compare.df2_unq_rows) == 1
    assert len(compare.intersect_rows) == 1
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_three_to_two_vals():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    assert not compare.matches()
    assert len(compare.df1_unq_rows) == 1
    assert len(compare.df2_unq_rows) == 0
    assert len(compare.intersect_rows) == 2
    # Just render the report to make sure it renders.
    compare.report()

    assert "(First 1 Columns)" in compare.report(column_count=1)
    assert "(First 2 Columns)" in compare.report(column_count=2)


def test_dupes_from_real_data():
    data = """acct_id,acct_sfx_num,trxn_post_dt,trxn_post_seq_num,trxn_amt,trxn_dt,debit_cr_cd,cash_adv_trxn_comn_cntry_cd,mrch_catg_cd,mrch_pstl_cd,visa_mail_phn_cd,visa_rqstd_pmt_svc_cd,mc_pmt_facilitator_idn_num
100,0,2017-06-17,1537019,30.64,2017-06-15,D,CAN,5812,M2N5P5,,,0.0
200,0,2017-06-24,1022477,485.32,2017-06-22,D,USA,4511,7114,7.0,1,
100,0,2017-06-17,1537039,2.73,2017-06-16,D,CAN,5812,M4J 1M9,,,0.0
200,0,2017-06-29,1049223,22.41,2017-06-28,D,USA,4789,21211,,A,
100,0,2017-06-17,1537029,34.05,2017-06-16,D,CAN,5812,M4E 2C7,,,0.0
200,0,2017-06-29,1049213,9.12,2017-06-28,D,CAN,5814,0,,,
100,0,2017-06-19,1646426,165.21,2017-06-17,D,CAN,5411,M4M 3H9,,,0.0
200,0,2017-06-30,1233082,28.54,2017-06-29,D,USA,4121,94105,7.0,G,
100,0,2017-06-19,1646436,17.87,2017-06-18,D,CAN,5812,M4J 1M9,,,0.0
200,0,2017-06-30,1233092,24.39,2017-06-29,D,USA,4121,94105,7.0,G,
100,0,2017-06-19,1646446,5.27,2017-06-17,D,CAN,5200,M4M 3G6,,,0.0
200,0,2017-06-30,1233102,61.8,2017-06-30,D,CAN,4121,0,,,
100,0,2017-06-20,1607573,41.99,2017-06-19,D,CAN,5661,M4C1M9,,,0.0
200,0,2017-07-01,1009403,2.31,2017-06-29,D,USA,5814,22102,,F,
100,0,2017-06-20,1607553,86.88,2017-06-19,D,CAN,4812,H2R3A8,,,0.0
200,0,2017-07-01,1009423,5.5,2017-06-29,D,USA,5812,2903,,F,
100,0,2017-06-20,1607563,25.17,2017-06-19,D,CAN,5641,M4C 1M9,,,0.0
200,0,2017-07-01,1009433,214.12,2017-06-29,D,USA,3640,20170,,A,
100,0,2017-06-20,1607593,1.67,2017-06-19,D,CAN,5814,M2N 6L7,,,0.0
200,0,2017-07-01,1009393,2.01,2017-06-29,D,USA,5814,22102,,F,"""
    df1 = pd.read_csv(io.StringIO(data), sep=",")
    df2 = df1.copy()
    compare_acct = datacompy.PandasCompare(df1, df2, join_columns=["acct_id"])
    assert compare_acct.matches()
    compare_unq = datacompy.PandasCompare(
        df1,
        df2,
        join_columns=["acct_id", "acct_sfx_num", "trxn_post_dt", "trxn_post_seq_num"],
    )
    assert compare_unq.matches()
    # Just render the report to make sure it renders.
    compare_acct.report()
    compare_unq.report()


def test_strings_with_joins_with_ignore_spaces():
    df1 = pd.DataFrame([{"a": "hi", "b": " A"}, {"a": "bye", "b": "A"}])
    df2 = pd.DataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "A "}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_large_integer_columns_compared_exactly_with_unmatched_rows(dtype):
    # rows in only one frame must not send the integers through float64
    df1 = pd.DataFrame({"id": [1, 2, 3], "v": [2**60, 2**53, 2**60 + 1]})
    df2 = pd.DataFrame({"id": [1, 2, 4], "v": [2**60 + 1, 2**53, 2**60 + 3]})
    df1 = df1.assign(only1=df1["v"]).astype({"v": dtype, "only1": dtype})
    df2 = df2.astype({"v": dtype})
    compare = PandasCompare(df1, df2, join_columns="id")
    assert compare.intersect_rows["v_match"].tolist() == [False, True]
    assert compare.intersect_rows["v_df1"].tolist() == [2**60, 2**53]
    assert compare.intersect_rows["v_df2"].tolist() == [2**60 + 1, 2**53]
    assert compare.df1_unq_rows["v"].tolist() == [2**60 + 1]
    assert compare.df1_unq_rows["only1"].tolist() == [2**60 + 1]
    assert compare.df2_unq_rows["v"].tolist() == [2**60 + 3]
    for column in (
        compare.intersect_rows["v_df1"],
        compare.intersect_rows["v_df2"],
        compare.df1_unq_rows["v"],
        compare.df2_unq_rows["v"],
    ):
        assert column.dtype == dtype


@pytest.mark.parametrize("ids2", [[1, 2, 4], [1, 1, 4]])
def test_large_integer_columns_compared_exactly_on_index(ids2):
    df1 = pd.DataFrame({"v": [-(2**60), 5, 7]}, index=[1, 2, 3])
    df2 = pd.DataFrame({"v": [-(2**60) - 1, 5, 7]}, index=ids2)
    compare = PandasCompare(df1, df2, on_index=True)
    assert not compare.intersect_rows["v_match"].iloc[0]
    assert compare.intersect_rows["v_df2"].iloc[0] == -(2**60) - 1


def test_strings_with_joins_with_ignore_case():
    df1 = pd.DataFrame([{"a": "hi", "b": "a"}, {"a": "bye", "b": "A"}])
    df2 = pd.DataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "a"}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


@pytest.mark.parametrize(
    "keys2",
    [["hi", "hi"], ["hi", " hi"]],
)
def test_strings_with_joins_with_ignore_spaces_duplicate_keys(keys2):
    # "hi" and "hi " are the same key once spaces are stripped
    df1 = pd.DataFrame([{"a": "hi", "b": 1}, {"a": "hi ", "b": 2}])
    df2 = pd.DataFrame([{"a": keys2[0], "b": 1}, {"a": keys2[1], "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare._any_dupes
    assert len(compare.intersect_rows) == 2
    assert len(compare.df1_unq_rows) == 0
    assert len(compare.df2_unq_rows) == 0
    assert compare.matches()


@pytest.mark.parametrize("dtype", ["object", "string", "string[pyarrow]"])
@pytest.mark.parametrize("keys", [["a ", " b"], ["a ", "a "]])
def test_ignore_spaces_does_not_modify_input_join_columns(dtype, keys):
    df1 = pd.DataFrame({"a": keys, "b": [1, 2]}).astype({"a": dtype})
    df2 = pd.DataFrame({"a": [k.strip() for k in keys], "b": [1, 2]}).astype(
        {"a": dtype}
    )
    df1_before = df1.copy()
    df2_before = df2.copy()
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.df1 is df1
    assert compare.df2 is df2
    pd.testing.assert_frame_equal(df1, df1_before)
    pd.testing.assert_frame_equal(df2, df2_before)


def test_failed_merge_leaves_no_temp_column_in_inputs():
    df1 = pd.DataFrame({"a": [1, 1], "b": [1, 2]})
    df2 = pd.DataFrame({"a": ["1", "1"], "b": [1, 2]})
    with pytest.raises(ValueError):
        datacompy.PandasCompare(df1, df2, "a")
    assert list(df1.columns) == ["a", "b"]
    assert list(df2.columns) == ["a", "b"]


def test_decimal_with_joins_with_ignore_spaces():
    df1 = pd.DataFrame([{"a": 1, "b": " A"}, {"a": 2, "b": "A"}])
    df2 = pd.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A "}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_decimal_with_joins_with_ignore_case():
    df1 = pd.DataFrame([{"a": 1, "b": "a"}, {"a": 2, "b": "A"}])
    df2 = pd.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "a"}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_index_with_joins_with_ignore_spaces():
    df1 = pd.DataFrame([{"a": 1, "b": " A"}, {"a": 2, "b": "A"}])
    df2 = pd.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A "}])
    compare = datacompy.PandasCompare(df1, df2, on_index=True, ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_index_with_joins_with_ignore_case():
    df1 = pd.DataFrame([{"a": 1, "b": "a"}, {"a": 2, "b": "A"}])
    df2 = pd.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "a"}])
    compare = datacompy.PandasCompare(df1, df2, on_index=True, ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_full_join_counts_all_matches():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert compare.count_matching_rows() == 2


def test_strings_with_ignore_spaces_and_join_columns():
    df1 = pd.DataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "A"}])
    df2 = pd.DataFrame([{"a": " hi ", "b": "A"}, {"a": " bye ", "b": "A"}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.count_matching_rows() == 0

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2


def test_integers_with_ignore_spaces_and_join_columns():
    df1 = pd.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A"}])
    df2 = pd.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A"}])
    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=False)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2

    compare = datacompy.PandasCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2


def test_sample_mismatch():
    data1 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.1555,2017-01-01
    10000001235,0.45,Michael Bluth,1,2017-01-01
    10000001236,1345,George Bluth,,2017-01-01
    10000001237,123456,Bob Loblaw,345.12,2017-01-01
    10000001239,1.05,Lucille Bluth,,2017-01-01
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """

    data2 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.4,George Michael Bluth,14530.155,
    10000001235,0.45,Michael Bluth,,
    10000001236,1345,George Bluth,1,
    10000001237,123456,Robert Loblaw,345.12,
    10000001238,1.05,Loose Seal Bluth,111,
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """
    df1 = pd.read_csv(io.StringIO(data1), sep=",")
    df2 = pd.read_csv(io.StringIO(data2), sep=",")
    compare = datacompy.PandasCompare(df1, df2, "acct_id")

    output = compare.sample_mismatch(column="name", sample_count=1)
    assert output.shape[0] == 1
    assert (output.name_df1 != output.name_df2).all()

    output = compare.sample_mismatch(column="name", sample_count=2)
    assert output.shape[0] == 2
    assert (output.name_df1 != output.name_df2).all()

    output = compare.sample_mismatch(column="name", sample_count=3)
    assert output.shape[0] == 2
    assert (output.name_df1 != output.name_df2).all()


def test_sample_mismatch_with_nans():
    """Checks that comparison of StringArrays with pd.NA values returns booleans

    When comparing pd.NA with a string the result is pd.NA, this breaks the compare
    report with the following error:
    "E ValueError: a must be greater than 0 unless no samples are taken"

    Dataframes with StringArray type rows come when using pd.Dataframes created from
    parquet files using the pyarrow engine.
    """
    df1 = pd.DataFrame(
        {
            "acct_id": [10000001221, 10000001222, 10000001223],
            "name": pd.array([pd.NA, pd.NA, pd.NA], dtype="string"),
        }
    )
    df1.set_index("acct_id", inplace=True)

    df2 = pd.DataFrame(
        {
            "acct_id": [10000001221, 10000001222, 10000001223],
            "name": pd.array([pd.NA, "Tobias Funke", pd.NA], dtype="string"),
        }
    )

    df2.set_index("acct_id", inplace=True)

    report = datacompy.PandasCompare(df1=df1, df2=df2, on_index=True).report()

    assert "Tobias Funke" in report


def test_all_mismatch_not_ignore_matching_cols_no_cols_matching():
    data1 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.1555,2017-01-01
    10000001235,0.45,Michael Bluth,1,2017-01-01
    10000001236,1345,George Bluth,,2017-01-01
    10000001237,123456,Bob Loblaw,345.12,2017-01-01
    10000001239,1.05,Lucille Bluth,,2017-01-01
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """

    data2 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.4,George Michael Bluth,14530.155,
    10000001235,0.45,Michael Bluth,,
    10000001236,1345,George Bluth,1,
    10000001237,123456,Robert Loblaw,345.12,
    10000001238,1.05,Loose Seal Bluth,111,
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """
    df1 = pd.read_csv(io.StringIO(data1), sep=",")
    df2 = pd.read_csv(io.StringIO(data2), sep=",")
    compare = datacompy.PandasCompare(df1, df2, "acct_id")

    output = compare.all_mismatch()
    assert output.shape[0] == 4
    assert output.shape[1] == 9

    assert (output.name_df1 != output.name_df2).values.sum() == 2
    assert (~(output.name_df1 != output.name_df2)).values.sum() == 2

    assert (output.dollar_amt_df1 != output.dollar_amt_df2).values.sum() == 1
    assert (~(output.dollar_amt_df1 != output.dollar_amt_df2)).values.sum() == 3

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0


def test_all_mismatch_not_ignore_matching_cols_some_cols_matching():
    # Columns dollar_amt and name are matching
    data1 = """acct_id,dollar_amt,name,float_fld,date_fld
        10000001234,123.45,George Maharis,14530.1555,2017-01-01
        10000001235,0.45,Michael Bluth,1,2017-01-01
        10000001236,1345,George Bluth,,2017-01-01
        10000001237,123456,Bob Loblaw,345.12,2017-01-01
        10000001239,1.05,Lucille Bluth,,2017-01-01
        10000001240,123.45,George Maharis,14530.1555,2017-01-02
        """

    data2 = """acct_id,dollar_amt,name,float_fld,date_fld
        10000001234,123.45,George Maharis,14530.155,
        10000001235,0.45,Michael Bluth,,
        10000001236,1345,George Bluth,1,
        10000001237,123456,Bob Loblaw,345.12,
        10000001238,1.05,Lucille Bluth,111,
        10000001240,123.45,George Maharis,14530.1555,2017-01-02
        """
    df1 = pd.read_csv(io.StringIO(data1), sep=",")
    df2 = pd.read_csv(io.StringIO(data2), sep=",")
    compare = datacompy.PandasCompare(df1, df2, "acct_id")

    output = compare.all_mismatch()
    assert output.shape[0] == 4
    assert output.shape[1] == 9

    assert (output.name_df1 != output.name_df2).values.sum() == 0
    assert (~(output.name_df1 != output.name_df2)).values.sum() == 4

    assert (output.dollar_amt_df1 != output.dollar_amt_df2).values.sum() == 0
    assert (~(output.dollar_amt_df1 != output.dollar_amt_df2)).values.sum() == 4

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0


def test_all_mismatch_ignore_matching_cols_some_cols_matching_diff_rows():
    # Case where there are rows on either dataset which don't match up.
    # Columns dollar_amt and name are matching
    data1 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.1555,2017-01-01
    10000001235,0.45,Michael Bluth,1,2017-01-01
    10000001236,1345,George Bluth,,2017-01-01
    10000001237,123456,Bob Loblaw,345.12,2017-01-01
    10000001239,1.05,Lucille Bluth,,2017-01-01
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    10000001241,1111.05,Lucille Bluth,
    """

    data2 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.155,
    10000001235,0.45,Michael Bluth,,
    10000001236,1345,George Bluth,1,
    10000001237,123456,Bob Loblaw,345.12,
    10000001238,1.05,Lucille Bluth,111,
    """
    df1 = pd.read_csv(io.StringIO(data1), sep=",")
    df2 = pd.read_csv(io.StringIO(data2), sep=",")
    compare = datacompy.PandasCompare(df1, df2, "acct_id")

    output = compare.all_mismatch(ignore_matching_cols=True)

    assert output.shape[0] == 4
    assert output.shape[1] == 5

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0

    assert not ("name_df1" in output and "name_df2" in output)
    assert not ("dollar_amt_df1" in output and "dollar_amt_df1" in output)


def test_all_mismatch_ignore_matching_cols_some_calls_matching():
    # Columns dollar_amt and name are matching
    data1 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.1555,2017-01-01
    10000001235,0.45,Michael Bluth,1,2017-01-01
    10000001236,1345,George Bluth,,2017-01-01
    10000001237,123456,Bob Loblaw,345.12,2017-01-01
    10000001239,1.05,Lucille Bluth,,2017-01-01
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """

    data2 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.155,
    10000001235,0.45,Michael Bluth,,
    10000001236,1345,George Bluth,1,
    10000001237,123456,Bob Loblaw,345.12,
    10000001238,1.05,Lucille Bluth,111,
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """
    df1 = pd.read_csv(io.StringIO(data1), sep=",")
    df2 = pd.read_csv(io.StringIO(data2), sep=",")
    compare = datacompy.PandasCompare(df1, df2, "acct_id")

    output = compare.all_mismatch(ignore_matching_cols=True)

    assert output.shape[0] == 4
    assert output.shape[1] == 5

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0

    assert not ("name_df1" in output and "name_df2" in output)
    assert not ("dollar_amt_df1" in output and "dollar_amt_df1" in output)


def test_all_mismatch_ignore_matching_cols_no_cols_matching():
    data1 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.45,George Maharis,14530.1555,2017-01-01
    10000001235,0.45,Michael Bluth,1,2017-01-01
    10000001236,1345,George Bluth,,2017-01-01
    10000001237,123456,Bob Loblaw,345.12,2017-01-01
    10000001239,1.05,Lucille Bluth,,2017-01-01
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """

    data2 = """acct_id,dollar_amt,name,float_fld,date_fld
    10000001234,123.4,George Michael Bluth,14530.155,
    10000001235,0.45,Michael Bluth,,
    10000001236,1345,George Bluth,1,
    10000001237,123456,Robert Loblaw,345.12,
    10000001238,1.05,Loose Seal Bluth,111,
    10000001240,123.45,George Maharis,14530.1555,2017-01-02
    """
    df1 = pd.read_csv(io.StringIO(data1), sep=",")
    df2 = pd.read_csv(io.StringIO(data2), sep=",")
    compare = datacompy.PandasCompare(df1, df2, "acct_id")

    output = compare.all_mismatch()
    assert output.shape[0] == 4
    assert output.shape[1] == 9

    assert (output.name_df1 != output.name_df2).values.sum() == 2
    assert (~(output.name_df1 != output.name_df2)).values.sum() == 2

    assert (output.dollar_amt_df1 != output.dollar_amt_df2).values.sum() == 1
    assert (~(output.dollar_amt_df1 != output.dollar_amt_df2)).values.sum() == 3

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0


MAX_DIFF_DF = pd.DataFrame(
    {
        "base": [1, 1, 1, 1, 1],
        "floats": [1.1, 1.1, 1.1, 1.2, 0.9],
        "decimals": [
            Decimal("1.1"),
            Decimal("1.1"),
            Decimal("1.1"),
            Decimal("1.1"),
            Decimal("1.1"),
        ],
        "null_floats": [np.nan, 1.1, 1, 1, 1],
        "strings": ["1", "1", "1", "1.1", "1"],
        "mixed_strings": ["1", "1", "1", "2", "some string"],
        "infinity": [1, 1, 1, 1, np.inf],
    }
)


@pytest.mark.parametrize(
    "column,expected",
    [
        ("base", 0),
        ("floats", 0.2),
        ("decimals", 0.1),
        ("null_floats", 0.1),
        ("strings", 0.1),
        ("mixed_strings", 0),
        ("infinity", np.inf),
    ],
)
def test_calculate_max_diff(column, expected):
    assert np.isclose(
        calculate_max_diff(MAX_DIFF_DF["base"], MAX_DIFF_DF[column]), expected
    )


@pytest.mark.parametrize(
    "temporal",
    [
        pd.Series(pd.to_datetime(["2020-01-01", "2020-01-03"])),
        pd.Series([date(2020, 1, 1), date(2020, 1, 3)]),
    ],
)
def test_calculate_max_diff_mixed_temporal_numeric(temporal):
    numeric = pd.Series([1, 2], dtype="int64")
    assert calculate_max_diff(temporal, numeric) == 0
    assert calculate_max_diff(numeric, temporal) == 0


def test_dupes_with_nulls():
    df1 = pd.DataFrame(
        {
            "fld_1": [1, 2, 2, 3, 3, 4, 5, 5],
            "fld_2": ["A", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        }
    )
    df2 = pd.DataFrame(
        {"fld_1": [1, 2, 3, 4, 5], "fld_2": ["A", np.nan, np.nan, np.nan, np.nan]}
    )
    comp = datacompy.PandasCompare(df1, df2, join_columns=["fld_1", "fld_2"])
    assert comp.subset()


@pytest.mark.parametrize(
    "dataframe,expected",
    [
        (pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]}), pd.Series([0, 0, 0])),
        (
            pd.DataFrame({"a": ["a", "a", "DATACOMPY_NULL"], "b": [1, 1, 2]}),
            pd.Series([0, 1, 0]),
        ),
        (pd.DataFrame({"a": [-999, 2, 3], "b": [1, 2, 3]}), pd.Series([0, 0, 0])),
        (
            pd.DataFrame({"a": [1, np.nan, np.nan], "b": [1, 2, 2]}),
            pd.Series([0, 0, 1]),
        ),
        (
            pd.DataFrame({"a": ["1", np.nan, np.nan], "b": ["1", "2", "2"]}),
            pd.Series([0, 0, 1]),
        ),
        (
            pd.DataFrame(
                {"a": [datetime(2018, 1, 1), np.nan, np.nan], "b": ["1", "2", "2"]}
            ),
            pd.Series([0, 0, 1]),
        ),
    ],
)
def test_generate_id_within_group(dataframe, expected):
    assert (generate_id_within_group(dataframe, ["a", "b"]) == expected).all()


@pytest.mark.parametrize(
    "dataframe, message",
    [
        (
            pd.DataFrame({"a": [1, np.nan, "DATACOMPY_NULL"], "b": [1, 2, 3]}),
            "DATACOMPY_NULL was found in your join columns",
        )
    ],
)
def test_generate_id_within_group_valueerror(dataframe, message):
    with raises(ValueError, match=message):
        generate_id_within_group(dataframe, ["a", "b"])


def test_lower():
    """This function tests the toggle to use lower case for column names or not"""
    # should match
    df1 = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pd.DataFrame({"a": [1, 2, 3], "B": [0, 1, 2]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # should not match
    df1 = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pd.DataFrame({"a": [1, 2, 3], "B": [0, 1, 2]})
    compare = datacompy.PandasCompare(
        df1, df2, join_columns=["a"], cast_column_names_lower=False
    )
    assert not compare.matches()

    # test join column
    # should match
    df1 = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pd.DataFrame({"A": [1, 2, 3], "B": [0, 1, 2]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # should fail because "a" is not found in df2
    df1 = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pd.DataFrame({"A": [1, 2, 3], "B": [0, 1, 2]})
    expected_message = "df2 must have all columns from join_columns"
    with raises(ValueError, match=expected_message):
        compare = PandasCompare(
            df1, df2, join_columns=["a"], cast_column_names_lower=False
        )


def test_integer_column_names():
    """This function tests that integer column names would also work"""
    df1 = pd.DataFrame({1: [1, 2, 3], 2: [0, 1, 2]})
    df2 = pd.DataFrame({1: [1, 2, 3], 2: [0, 1, 2]})
    compare = PandasCompare(df1, df2, join_columns=[1])
    assert compare.matches()


@mock.patch("datacompy.report.render")
@mock.patch("datacompy.base.save_html_report")
def test_save_html(mock_save_html, mock_render):
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PandasCompare(df1, df2, ["a"])
    mock_render.return_value = "<html>test</html>"
    result = compare.report(html_file="test.html")

    # Verify the result is the rendered HTML
    assert result == "<html>test</html>"

    # Verify render was called once
    mock_render.assert_called_once()

    # Get the context passed to render
    render_kwargs = mock_render.call_args[1]

    # Verify important context variables are present
    assert "column_count" in render_kwargs
    assert "column_comparison" in render_kwargs
    assert "column_summary" in render_kwargs
    assert "df1_name" in render_kwargs
    assert "df2_name" in render_kwargs
    assert "df1_unique_rows" in render_kwargs
    assert "df2_unique_rows" in render_kwargs
    assert "mismatch_stats" in render_kwargs
    assert "row_summary" in render_kwargs

    # Verify save_html_report was called with the correct arguments
    mock_save_html.assert_called_once_with("<html>test</html>", "test.html")
    args, _ = mock_save_html.call_args
    assert len(args) == 2
    assert args[0] == "<html>test</html>"
    assert args[1] == "test.html"


def test_custom_template_usage():
    """Test using a custom template with template_path parameter."""
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PandasCompare(df1, df2, ["a"])

    # Create a simple test template
    with tempfile.NamedTemporaryFile(suffix=".j2", delete=False, mode="w") as tmp:
        tmp.write("Custom Template\n")
        tmp.write(
            "Columns: {{ mismatch_stats.stats|map(attribute='column')|join(', ') }}\n"
        )
        tmp.write(
            "Matches: {% for col in mismatch_stats.stats %}{% if not col.unequal_cnt == 0 %}False{% else %}True{% endif %}{% endfor %}"
        )
        template_path = tmp.name

    try:
        # Test with custom template
        result = compare.report(template_path=template_path)
        assert "Custom Template" in result
        # 'a' is the join column, 'b' is the compared column
        assert "Columns: b" in result  # Only mismatched columns are listed in stats
        assert "Matches: False" in result  # 'b' doesn't match
    finally:
        # Clean up the temporary file
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_template_without_extension():
    """Test that template files without .j2 extension still work."""
    df1 = pd.DataFrame([{"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}])
    compare = PandasCompare(df1, df2, ["a"])

    # Create a test template without extension
    with tempfile.NamedTemporaryFile(delete=False, mode="w") as tmp:
        tmp.write("Template without extension\n")
        tmp.write(
            "Match status: {% if column_stats|selectattr('all_match', 'equalto', False)|list|length == 0 %}Match{% else %}No match{% endif %}"
        )
        template_path = tmp.name

    try:
        # Test with template that doesn't have .j2 extension
        result = compare.report(template_path=template_path)
        assert "Template without extension" in result
        assert "Match status: Match" in result
    finally:
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_nonexistent_template():
    """Test that a clear error is raised when template file doesn't exist."""
    df1 = pd.DataFrame([{"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}])
    compare = PandasCompare(df1, df2, ["a"])

    with pytest.raises(FileNotFoundError):
        compare.report(template_path="/nonexistent/path/template.j2")


def test_template_context_variables():
    """Test that all expected context variables are available in the template."""
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PandasCompare(df1, df2, ["a"])

    # Create a test template that checks for expected variables
    with tempfile.NamedTemporaryFile(suffix=".j2", delete=False, mode="w") as tmp:
        tmp.write(
            "{% if mismatch_stats is defined and df1_name is defined and df2_name is defined %}"
        )
        tmp.write("All required variables present\n")
        tmp.write("{% else %}")
        tmp.write("Missing required variables\n")
        tmp.write("{% endif %}")
        tmp.write(
            "Columns: {{ mismatch_stats.stats|map(attribute='column')|join(', ') }}"
        )
        template_path = tmp.name

    try:
        result = compare.report(template_path=template_path)
        assert "All required variables present" in result
        # Only column 'b' should be in the mismatch stats (since 'a' is the join column)
        assert "Columns: b" in result
    finally:
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_html_report_generation():
    """Test that HTML report is properly generated and saved."""
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PandasCompare(df1, df2, ["a"])

    # Create a temporary directory for the test
    with tempfile.TemporaryDirectory() as temp_dir:
        html_file = os.path.join(temp_dir, "test_report.html")

        # Generate the report
        result = compare.report(html_file=html_file)

        # Check that the file was created
        assert os.path.exists(html_file)

        # Check that the file has content
        with open(html_file) as f:
            content = f.read()
            assert len(content) > 0
            # Should contain some HTML tags
            assert "<html" in content.lower()
            assert "</html>" in content.lower()

        # The result should be the same as the rendered HTML content
        assert isinstance(result, str)
        assert len(result) > 0


def test_full_join_counts_no_matches():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df2 = pd.DataFrame([{"a": 1, "b": 4}, {"a": 1, "b": 5}])
    compare = datacompy.PandasCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 0
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort_index(),
        pd.DataFrame([1, 1, 1, 1], columns=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort_index(),
        pd.DataFrame([2, 3, 4, 5], columns=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch(),
        pd.DataFrame(
            [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 1, "b": 4}, {"a": 1, "b": 5}]
        ),
    )


def test_full_join_counts_some_matches():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 5}])
    compare = datacompy.PandasCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 1
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort_index().reset_index(drop=True),
        pd.DataFrame([1, 1], columns=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort_index().reset_index(drop=True),
        pd.DataFrame([3, 5], columns=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort_index().reset_index(drop=True),
        pd.DataFrame(
            [
                {"a": 1, "b": 3},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_non_full_join_counts_no_matches():
    df1 = pd.DataFrame([{"a": 1, "b": 2, "c": 4}, {"a": 1, "b": 3, "c": 4}])
    df2 = pd.DataFrame([{"a": 1, "b": 4, "d": 5}, {"a": 1, "b": 5, "d": 5}])
    compare = datacompy.PandasCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert not compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 0
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort_index().reset_index(drop=True),
        pd.DataFrame([1, 1, 1, 1], columns=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort_index().reset_index(drop=True),
        pd.DataFrame([2, 3, 4, 5], columns=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort_index().reset_index(drop=True),
        pd.DataFrame(
            [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 1, "b": 4}, {"a": 1, "b": 5}]
        ),
    )


def test_non_full_join_counts_some_matches():
    df1 = pd.DataFrame([{"a": 1, "b": 2, "c": 4}, {"a": 1, "b": 3, "c": 4}])
    df2 = pd.DataFrame([{"a": 1, "b": 2, "d": 5}, {"a": 1, "b": 5, "d": 5}])
    compare = datacompy.PandasCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert not compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 1
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort_index().reset_index(drop=True),
        pd.DataFrame([1, 1], columns=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort_index().reset_index(drop=True),
        pd.DataFrame([3, 5], columns=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort_index().reset_index(drop=True),
        pd.DataFrame(
            [
                {"a": 1, "b": 3},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_full_join_null_key_sample_mismatch():
    df1 = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", "z"]})
    df2 = pd.DataFrame({"a": [1, None], "b": ["x", "y"]})
    compare = datacompy.PandasCompare(df1, df2, ["a", "b"])
    assert compare.count_matching_rows() == 2
    assert_frame_equal(
        compare.sample_mismatch(column="a").reset_index(drop=True),
        pd.DataFrame([3.0], columns=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").reset_index(drop=True),
        pd.DataFrame(["z"], columns=["b"]),
    )
    assert "z" in compare.report()
    # a null key without any unique rows gives an empty sample
    same = datacompy.PandasCompare(df2, df2.copy(), ["a", "b"])
    assert len(same.sample_mismatch(column="a")) == 0


def test_string_as_numeric():
    df1 = pd.DataFrame({"ID": [1], "REFER_NR": ["9998700990704001708177961516923014"]})
    df2 = pd.DataFrame({"ID": [1], "REFER_NR": ["9998700990704001708177961516923015"]})
    actual_out = columns_equal(df1.REFER_NR, df2.REFER_NR)
    assert not actual_out.all()


def test_single_date_columns_equal_to_string():
    data = """a|b|expected
2017-01-01|2017-01-01   |True
2017-01-02  |2017-01-02|True
2017-10-01  |2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||False"""
    df = pd.read_csv(io.StringIO(data), sep="|", keep_default_na=False)

    try:
        df["a"] = pd.to_datetime(df["a"], format="mixed")
    except ValueError:
        df["a"] = pd.to_datetime(df["a"])

    actual_out = columns_equal(df.a, df.b, rel_tol=0.2, ignore_spaces=True)
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_merge_date_ignore_spaces():
    columns = ["text", "float", "int", "datetime"]

    df1 = pd.DataFrame(
        columns=columns,
        data=[
            ["A", 1.9834, 1, date(year=2025, month=1, day=1)],
            ["B", 2.93843, 2, date(year=2025, month=1, day=2)],
            ["C", 3.94733844, 3, date(year=2025, month=1, day=3)],
            ["D", 462638.37472734, 4, date(year=2025, month=1, day=4)],
        ],
    )

    df2 = pd.DataFrame(
        columns=columns,
        data=[
            ["A", 1.98, 1, date(year=2025, month=1, day=1)],
            ["B", 2.94, 2, date(year=2025, month=1, day=2)],
            ["C", 3.95, 3, date(year=2025, month=1, day=3)],
            ["D  ", 462638.37, 4, date(year=2025, month=1, day=4)],
        ],
    )
    compare = datacompy.PandasCompare(
        df1=df1,
        df2=df2,
        df1_name="df1",
        df2_name="df2",
        join_columns=["text", "datetime"],
        on_index=False,
        abs_tol=0.005,
        rel_tol=0,
        ignore_spaces=True,
        ignore_case=False,
        cast_column_names_lower=True,
    )
    compare._dataframe_merge(ignore_spaces=True)
    assert len(compare.intersect_rows) == 4


def test_columns_equal_numpy_arrays():
    # all equal
    df1 = pd.DataFrame({"array_col": [np.array([j]) for j in range(10)]})
    df2 = pd.DataFrame({"array_col": [np.array([j]) for j in range(10)]})
    actual = columns_equal(df1.array_col, df2.array_col)
    assert actual.all()

    # all mismatch
    df1 = pd.DataFrame({"array_col": [np.array([j]) for j in range(10)]})
    df2 = pd.DataFrame({"array_col": [np.array([j]) for j in range(1, 11)]})
    actual = columns_equal(df1.array_col, df2.array_col)
    assert not actual.all()

    # some equal
    df1 = pd.DataFrame({"array_col": [np.array([j]) for j in range(10)]})
    df2 = pd.DataFrame({"array_col": [np.array([j]) for j in range(10)]})
    df2.iloc[1] = df2.iloc[0]  # set an item to be off
    actual = columns_equal(df1.array_col, df2.array_col)
    assert (
        actual
        == np.array([True, False, True, True, True, True, True, True, True, True])
    ).all()

    # different shapes
    df1 = pd.DataFrame(
        {
            "array_col": [
                np.array([]),
                np.array([np.nan]),
                np.array([1, 2]),
                np.array([1, 3]),
                np.array([2, 3]),
                np.array([1, 2, 3]),
            ]
        }
    )
    df2 = pd.DataFrame(
        {
            "array_col": [
                np.array([]),
                np.array([np.nan]),
                np.array([1, 2, 3]),
                np.array([1, 3]),
                np.array([2, 3]),
                np.array([1, 2]),
            ]
        }
    )
    actual = columns_equal(df1.array_col, df2.array_col)
    assert (actual == np.array([True, True, False, True, True, False])).all()

    # empty
    df1 = pd.DataFrame({"array_col": [np.array([]) for _ in range(10)]})
    df2 = pd.DataFrame({"array_col": [np.array([]) for _ in range(10)]})
    actual = columns_equal(df1.array_col, df2.array_col)
    assert actual.all()


def test_columns_equal_lists():
    # all equal
    df1 = pd.DataFrame({"array_col": [[i] for i in range(10)]})
    df2 = pd.DataFrame({"array_col": [[i] for i in range(10)]})
    actual = columns_equal(df1.array_col, df2.array_col)
    assert actual.all()

    # all mismatch
    df1 = pd.DataFrame({"array_col": [[i] for i in range(10)]})
    df2 = pd.DataFrame({"array_col": [[i] for i in range(1, 11)]})
    actual = columns_equal(df1.array_col, df2.array_col)
    assert not actual.all()

    # some equal
    df1 = pd.DataFrame({"array_col": [[i] for i in range(10)]})
    df2 = pd.DataFrame({"array_col": [[i] for i in range(10)]})
    df2.iloc[1] = df2.iloc[0]  # set an item to be off
    actual = columns_equal(df1.array_col, df2.array_col)
    assert (
        actual
        == np.array([True, False, True, True, True, True, True, True, True, True])
    ).all()

    # different shapes
    df1 = pd.DataFrame(
        {
            "array_col": [
                [],
                [np.nan],
                [1, 2],
                [1, 3],
                [2, 3],
                [1, 2, 3],
            ]
        }
    )
    df2 = pd.DataFrame(
        {
            "array_col": [
                [],
                [np.nan],
                [1, 2, 3],
                [1, 3],
                [2, 3],
                [1, 2],
            ]
        }
    )
    actual = columns_equal(df1.array_col, df2.array_col)
    assert (actual == np.array([True, True, False, True, True, False])).all()

    # empty
    df1 = pd.DataFrame({"array_col": [[] for _ in range(10)]})
    df2 = pd.DataFrame({"array_col": [[] for _ in range(10)]})
    actual = columns_equal(df1.array_col, df2.array_col)
    assert actual.all()


@pytest.mark.parametrize(
    "data, ignore_spaces, ignore_case, expected",
    [
        # test case for categoricals, should pass through
        # as we don't want pandas to cast categoricals into strings.
        (
            pd.Series(["  cat  ", "dog", "  mouse  ", None], dtype="category"),
            True,
            True,
            pd.Series(["  cat  ", "dog", "  mouse  ", None], dtype="category"),
        ),
        # test case for mixed types
        (
            pd.Series(["1   ", 2.5, None, True]),
            True,
            True,
            pd.Series(["1   ", 2.5, None, True]),
        ),
        # test case for integers
        (pd.Series([1, 2, 3, 4]), True, True, pd.Series([1, 2, 3, 4])),
        (pd.Series([1, 2, 3, 4]), True, False, pd.Series([1, 2, 3, 4])),
        (pd.Series([1, 2, 3, 4]), False, True, pd.Series([1, 2, 3, 4])),
        (pd.Series([1, 2, 3, 4]), False, False, pd.Series([1, 2, 3, 4])),
        # test case for floats
        (pd.Series([1.1, 2.2, 3.3, 4.4]), True, True, pd.Series([1.1, 2.2, 3.3, 4.4])),
        (pd.Series([1.1, 2.2, 3.3, 4.4]), True, False, pd.Series([1.1, 2.2, 3.3, 4.4])),
        (pd.Series([1.1, 2.2, 3.3, 4.4]), False, True, pd.Series([1.1, 2.2, 3.3, 4.4])),
        (
            pd.Series([1.1, 2.2, 3.3, 4.4]),
            False,
            False,
            pd.Series([1.1, 2.2, 3.3, 4.4]),
        ),
        # test case for list of strings should just passthrough
        (
            pd.Series([["  hello  ", "WORLD", "  Foo  ", None]]),
            True,
            True,
            pd.Series([["  hello  ", "WORLD", "  Foo  ", None]]),
        ),
        # test case for strings of object types
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="object"),
            True,
            True,
            pd.Series(["HELLO", "WORLD", "FOO", None], dtype="object"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="object"),
            True,
            False,
            pd.Series(["hello", "WORLD", "Foo", None], dtype="object"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="object"),
            False,
            True,
            pd.Series(["  HELLO  ", "WORLD", "  FOO  ", None], dtype="object"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="object"),
            False,
            False,
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="object"),
        ),
        (
            pd.Series(["👋", "🌍", "🍕", None], dtype="object"),
            True,
            True,
            pd.Series(["👋", "🌍", "🍕", None], dtype="object"),
        ),
        (
            pd.Series(["  👋  ", "🌍", "  🍕  ", None], dtype="object"),
            False,
            True,
            pd.Series(["  👋  ", "🌍", "  🍕  ", None], dtype="object"),
        ),
        # tests for type string[python]
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[python]"),
            True,
            True,
            pd.Series(["HELLO", "WORLD", "FOO", None], dtype="string[python]"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[python]"),
            True,
            False,
            pd.Series(["hello", "WORLD", "Foo", None], dtype="string[python]"),
        ),
        (
            pd.Series(["👋", "🌍", "🍕", None], dtype="string[python]"),
            True,
            True,
            pd.Series(["👋", "🌍", "🍕", None], dtype="string[python]"),
        ),
        (
            pd.Series(["  👋  ", "🌍", "  🍕  ", None], dtype="string[python]"),
            False,
            True,
            pd.Series(["  👋  ", "🌍", "  🍕  ", None], dtype="string[python]"),
        ),
        # tests for type string[pyarrow]
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[pyarrow]"),
            True,
            True,
            pd.Series(["HELLO", "WORLD", "FOO", None], dtype="string[pyarrow]"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[pyarrow]"),
            True,
            False,
            pd.Series(["hello", "WORLD", "Foo", None], dtype="string[pyarrow]"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[pyarrow]"),
            False,
            True,
            pd.Series(["  HELLO  ", "WORLD", "  FOO  ", None], dtype="string[pyarrow]"),
        ),
        (
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[pyarrow]"),
            False,
            False,
            pd.Series(["  hello  ", "WORLD", "  Foo  ", None], dtype="string[pyarrow]"),
        ),
        (
            pd.Series(["👋", "🌍", "🍕", None], dtype="string[pyarrow]"),
            True,
            True,
            pd.Series(["👋", "🌍", "🍕", None], dtype="string[pyarrow]"),
        ),
        (
            pd.Series(["  👋  ", "🌍", "  🍕  ", None], dtype="string[pyarrow]"),
            False,
            True,
            pd.Series(["  👋  ", "🌍", "  🍕  ", None], dtype="string[pyarrow]"),
        ),
    ],
)
def test_normalize_string_column(data, ignore_spaces, ignore_case, expected):
    result = pandas_normalize_string_column(
        data, ignore_spaces=ignore_spaces, ignore_case=ignore_case
    )
    assert_series_equal(result, expected, check_names=False)


def test_per_column_tolerances() -> None:
    """Test comparison with per-column tolerances."""
    df1 = pd.DataFrame(
        {"id": [1, 2, 3], "col1": [1.0, 2.0, 3.0], "col2": [1.0, 2.0, 3.0]}
    )
    df2 = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "col1": [1.1, 2.2, 3.3],  # Larger differences
            "col2": [1.01, 2.01, 3.01],  # Smaller differences
        }
    )

    compare = datacompy.pandas.PandasCompare(
        df1,
        df2,
        join_columns=["id"],
        abs_tol={"col1": 0.5, "col2": 0.00001},  # col1 should match, col2 should not
    )

    col1_stats = next(stat for stat in compare.column_stats if stat["column"] == "col1")
    col2_stats = next(stat for stat in compare.column_stats if stat["column"] == "col2")
    assert col1_stats["unequal_cnt"] == 0
    assert col2_stats["unequal_cnt"] > 0
    assert compare._rel_tol_dict == {"default": 0.0}


def test_default_tolerance() -> None:
    """Test default tolerance behavior."""
    df1 = pd.DataFrame({"id": [1, 2], "col1": [1.0, 2.0], "col2": [1.0, 2.0]})
    df2 = pd.DataFrame({"id": [1, 2], "col1": [1.1, 2.1], "col2": [1.1, 2.1]})

    compare = datacompy.pandas.PandasCompare(
        df1, df2, join_columns=["id"], abs_tol={"col1": 0.05, "default": 0.2}
    )

    col1_stats = next(stat for stat in compare.column_stats if stat["column"] == "col1")
    col2_stats = next(stat for stat in compare.column_stats if stat["column"] == "col2")
    assert col1_stats["unequal_cnt"] > 0  # col1 should not match (tolerance 0.05)
    assert col2_stats["unequal_cnt"] == 0  # col2 should match (default tolerance 0.2)
    assert compare._rel_tol_dict == {"default": 0.0}


def test_mixed_tolerances() -> None:
    """Test mixing absolute and relative tolerances."""
    df1 = pd.DataFrame(
        {
            "id": [1, 2],
            "small_vals": [
                1.0,
                2.0,
            ],  # Small values where absolute tolerance matters more
            "large_vals": [
                1000.0,
                2000.0,
            ],  # Large values where relative tolerance matters more
        }
    )
    df2 = pd.DataFrame(
        {"id": [1, 2], "small_vals": [1.1, 2.1], "large_vals": [1001.0, 2002.0]}
    )

    compare = datacompy.pandas.PandasCompare(
        df1,
        df2,
        join_columns=["id"],
        abs_tol={"small_vals": 0.2, "default": 0.0},
        rel_tol={"large_vals": 0.001, "default": 0.0},
    )

    small_vals_stats = next(
        stat for stat in compare.column_stats if stat["column"] == "small_vals"
    )
    large_vals_stats = next(
        stat for stat in compare.column_stats if stat["column"] == "large_vals"
    )
    assert small_vals_stats["unequal_cnt"] == 0  # small_vals should match (abs_tol 0.2)
    assert (
        large_vals_stats["unequal_cnt"] == 0
    )  # large_vals should match (rel_tol 0.001 = 0.1%)
    assert compare._rel_tol_dict == {"large_vals": 0.001, "default": 0.0}
    assert compare._abs_tol_dict == {"small_vals": 0.2, "default": 0.0}


def test_custom_comparator_pandas():
    """Test that a custom comparator can be passed and used with Pandas."""

    class StringLengthComparator(BaseComparator):
        """A custom comparator that matches strings based on length."""

        def compare(self, s1, s2, **kwargs):
            if (s1.dtype == "object" or pd.api.types.is_string_dtype(s1)) and (
                s2.dtype == "object" or pd.api.types.is_string_dtype(s2)
            ):
                return s1.str.len() == s2.str.len()
            return None

    df1 = pd.DataFrame([{"id": 1, "value": "apple"}])
    df2 = pd.DataFrame([{"id": 1, "value": "grape"}])

    # With custom comparator, it should match because 'apple' and 'grape' have the same length
    compare_custom = PandasCompare(
        df1, df2, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert compare_custom.matches()

    # Without custom comparator, it should not match
    compare_default = PandasCompare(df1, df2, join_columns=["id"])
    assert not compare_default.matches()

    # Test case where custom comparator does not apply (returns None)
    # and default comparison should be used.
    df3 = pd.DataFrame([{"id": 1, "value": 10}])
    df4 = pd.DataFrame([{"id": 1, "value": 20}])

    # With custom comparator, but it won't apply to integer 'value' column
    # so default comparison for integers should kick in, resulting in a mismatch.
    compare_custom_fallback = PandasCompare(
        df3, df4, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert not compare_custom_fallback.matches()

    # Test case where custom comparator does not apply (returns None)
    # and default comparison should be used.
    df5 = pd.DataFrame([{"id": 1, "value": 10}])
    df6 = pd.DataFrame([{"id": 1, "value": 10}])

    # With custom comparator, but it won't apply to integer 'value' column
    # so default comparison for integers should kick in, resulting in a match.
    compare_custom_fallback = PandasCompare(
        df5, df6, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert compare_custom_fallback.matches()

    # Ensure the StringLengthComparator is actually used for string columns
    df7 = pd.DataFrame([{"id": 1, "value": "test"}])
    df8 = pd.DataFrame([{"id": 1, "value": "abcd"}])

    compare_string_custom = PandasCompare(
        df7, df8, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert compare_string_custom.matches()

    compare_string_default = PandasCompare(df7, df8, join_columns=["id"])
    assert not compare_string_default.matches()

    # StringLengthComparator mismatch case
    df9 = pd.DataFrame([{"id": 1, "value": "test"}])
    df10 = pd.DataFrame([{"id": 1, "value": "abcde"}])

    compare_string_custom_mismatch = PandasCompare(
        df9, df10, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert not compare_string_custom_mismatch.matches()


def test_array_comparator_pandas():
    """Test dedicated array comparator for pandas."""
    df1 = pd.DataFrame(
        {
            "id": [1, 2, 5, 6, 7, 8],
            "array_col": [
                [1, 2, 3],  # Exact match
                [4, 5, 6],  # Mismatch value
                [1, 3, 2],  # Mismatch order
                [1, 2],  # Mismatch length
                None,  # Match null
                [1, np.nan],  # Match with nan
            ],
        }
    )
    df1["array_col"] = df1["array_col"].astype(object)

    df2 = pd.DataFrame(
        {
            "id": [1, 2, 5, 6, 7, 8],
            "array_col": [
                [1, 2, 3],
                [4, 5, 7],
                [1, 2, 3],
                [1, 2, 3],
                None,
                [1, np.nan],
            ],
        }
    )
    df2["array_col"] = df2["array_col"].astype(object)

    compare = datacompy.PandasCompare(df1, df2, join_columns=["id"])

    assert not compare.matches()
    assert len(compare.intersect_rows) == 6
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 3  # ids 1, 7, 8

    mismatches = compare.all_mismatch().sort_values("id").reset_index(drop=True)
    assert len(mismatches) == 3
    assert list(mismatches["id"]) == [2, 5, 6]


def test_sensitive_columns_hide():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_masks_max_diff():
    # Issue #565: max_diff/null_diff are derived from raw values and must not
    # leak through the report for a hidden column.
    df1 = pd.DataFrame({"id": [1, 2], "salary": [50000, 60000]})
    df2 = pd.DataFrame({"id": [1, 2], "salary": [79000, 60000]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["id"])
    compare.hide_sensitive_columns(["salary"])

    stat = next(s for s in compare.column_stats if s["column"] == "salary")
    assert stat["max_diff"] is None
    assert stat["null_diff"] is None

    report = compare.report()
    assert "29000" not in report
    assert "*******" in report

    mismatch_stat = next(
        s
        for s in compare.build_report_data().mismatch_stats.stats
        if s.column == "salary"
    )
    assert mismatch_stat.max_diff is None
    assert mismatch_stat.null_diff is None


def test_sensitive_columns_hide_masks_null_diff():
    df1 = pd.DataFrame({"id": [1, 2], "v": [None, 5]})
    df2 = pd.DataFrame({"id": [1, 2], "v": [9, 5]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["id"])
    compare.hide_sensitive_columns(["v"])

    stat = next(s for s in compare.column_stats if s["column"] == "v")
    assert stat["null_diff"] is None
    assert stat["max_diff"] is None
    assert "*******" in compare.report()


def test_sensitive_columns_reveal_restores_max_diff():
    df1 = pd.DataFrame({"id": [1, 2], "salary": [50000, 60000]})
    df2 = pd.DataFrame({"id": [1, 2], "salary": [79000, 60000]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["id"])
    compare.hide_sensitive_columns(["salary"])
    compare.reveal_sensitive_columns()

    stat = next(s for s in compare.column_stats if s["column"] == "salary")
    assert stat["max_diff"] == pytest.approx(29000.0)
    assert stat["null_diff"] == 0
    assert "29000.0000" in compare.report()


def test_sensitive_columns_hide_leaves_other_columns_visible():
    df1 = pd.DataFrame({"id": [1, 2], "salary": [50000, 60000], "bonus": [1, 5]})
    df2 = pd.DataFrame({"id": [1, 2], "salary": [79000, 60000], "bonus": [1, 2]})
    compare = datacompy.PandasCompare(df1, df2, join_columns=["id"])
    compare.hide_sensitive_columns(["salary"])

    salary_stat = next(s for s in compare.column_stats if s["column"] == "salary")
    bonus_stat = next(s for s in compare.column_stats if s["column"] == "bonus")
    assert salary_stat["max_diff"] is None
    assert bonus_stat["max_diff"] == pytest.approx(3.0)
    report = compare.report()
    assert "29000" not in report
    assert "3.0000" in report


def test_sensitive_columns_hide_hide():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])

    with pytest.raises(
        ValueError,
        match=re.escape(
            "sensitive columns are already hidden, call reveal_sensitive_columns() first"
        ),
    ):
        compare.hide_sensitive_columns(["c"])


def test_sensitive_columns_hide_reveal():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])
    compare.reveal_sensitive_columns()

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_hide():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])
    compare.reveal_sensitive_columns()
    compare.hide_sensitive_columns(["b"])

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_cast_lower():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["B"])

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_no_cast_lower():
    df1 = pd.DataFrame([{"a": 1, "b": 2, "B": 1}, {"a": 3, "b": 1, "B": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2, "B": 2}, {"a": 2, "b": 0, "B": 0}])
    compare = datacompy.PandasCompare(
        df1,
        df2,
        join_columns=["a"],
        cast_column_names_lower=False,
    )
    compare.hide_sensitive_columns(["B"])

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 1
    assert compare.df1.loc[0, "B"] == 1
    assert compare.df1.loc[1, "B"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 3
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "B"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "B"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "B_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "B_df2"] == "*******"
    assert not compare.intersect_rows.reset_index(drop=True).loc[0, "B_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_join_columns():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["a"])

    assert compare.df1.loc[0, "a"] == 1
    assert compare.df1.loc[1, "a"] == 1
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == "*******"
    assert len(compare.sample_mismatch("a")) == 2
    assert compare.sample_mismatch("a").reset_index(drop=True).loc[0, "a"] == "*******"
    assert compare.sample_mismatch("a").reset_index(drop=True).loc[1, "a"] == "*******"
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_join_columns():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["a"])
    compare.reveal_sensitive_columns()

    assert compare.df1.loc[0, "a"] == 1
    assert compare.df1.loc[1, "a"] == 1
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert len(compare.sample_mismatch("a")) == 2
    assert (
        compare.sample_mismatch("a").sort_values("a").reset_index(drop=True).loc[0, "a"]
        == 1
    )
    assert (
        compare.sample_mismatch("a").sort_values("a").reset_index(drop=True).loc[1, "a"]
        == 2
    )
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_missing():
    df1 = pd.DataFrame([{"a": 1, "b": "bruh", "c": 3}, {"a": 3, "b": "67", "c": 6}])
    df2 = pd.DataFrame([{"a": 1, "b": "hello", "d": 4}, {"a": 2, "b": "yo", "d": 7}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b", "c"])

    assert compare.df1.loc[0, "b"] == "bruh"
    assert compare.df1.loc[1, "b"] == "67"
    assert compare.df1.loc[0, "c"] == 3
    assert compare.df1.loc[1, "c"] == 6
    assert compare.df2.loc[0, "d"] == 4
    assert compare.df2.loc[1, "d"] == 7
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 3
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "c"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "d"] == 7
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "c"] == "*******"
    assert not compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_unused(caplog):
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    with caplog.at_level(logging.WARNING):
        compare.hide_sensitive_columns(["c"])
        assert (
            "sensitive columns not found in either df1 or df2 will be ignored: ['c']"
            in caplog.text
        )

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_empty():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns([])

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_empty():
    df1 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns([])
    compare.reveal_sensitive_columns()

    assert compare.df1.loc[0, "b"] == 2
    assert compare.df1.loc[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "a"] == 2
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "a"] == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == 2
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_setter():
    df1 = pd.DataFrame([{"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}])
    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])

    # Valid setter call
    compare._set_and_validate_sensitive_columns(["b"])
    assert compare.sensitive_columns == ["b"]

    # Invalid setter call - not a list of strings
    with pytest.raises(TypeError, match="sensitive_columns must be a list of strings"):
        compare._set_and_validate_sensitive_columns([1, 2, 3])


def test_sensitive_columns_duplicates():
    df1 = pd.DataFrame([{"a": 1, "b": 2}])
    df2 = pd.DataFrame([{"a": 1, "b": 2}])

    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    # Duplicate columns should raise ValueError during hide_sensitive_columns()
    with pytest.raises(ValueError, match=r"duplicate columns: {'b'}"):
        compare.hide_sensitive_columns(["b", "b"])


def test_sensitive_columns_numeric_types():
    """Verify that hiding works for different numeric types without LossySetitemError."""
    df1 = pd.DataFrame({"a": [1, 2], "b": [10, 20], "c": [1.1, 2.2]})
    df2 = pd.DataFrame({"a": [1, 2], "b": [10, 20], "c": [1.1, 2.2]})

    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b", "c"])

    assert not isinstance(compare.df1["b"].loc[0], str)
    assert not isinstance(compare.df1["c"].loc[0], str)
    assert len(compare.df1_unq_rows) == 0
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "c_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "c_df2"] == "*******"


def test_sensitive_columns_numeric_types_with_tolerance():
    """Verify that hiding works for different numeric types with tolerance."""
    df1 = pd.DataFrame({"a": [1, 2], "b": [10, 20], "c": [1.1, 2.1]})
    df2 = pd.DataFrame({"a": [1, 3], "b": [10, 21], "c": [1.2, 2.1]})

    compare = datacompy.PandasCompare(df1, df2, join_columns=["a"], abs_tol=0.1)
    compare.hide_sensitive_columns(["b", "c"])

    assert not isinstance(compare.df1["b"].loc[0], str)
    assert not isinstance(compare.df1["c"].loc[0], str)
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert compare.df1_unq_rows.reset_index(drop=True).loc[0, "c"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "b"] == "*******"
    assert compare.df2_unq_rows.reset_index(drop=True).loc[0, "c"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "b_match"]
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "c_df1"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "c_df2"] == "*******"
    assert compare.intersect_rows.reset_index(drop=True).loc[0, "c_match"]


def test_columns_with_mismatches_single_column():
    """Test columns_with_mismatches with a single mismatched column."""
    df1 = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    df2 = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 31, 35],  # age differs for id=2
        }
    )
    compare = PandasCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == ["age"]


def test_columns_with_mismatches_multiple_columns():
    """Test columns_with_mismatches with multiple mismatched columns."""
    df1 = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
            "city": ["NYC", "LA", "Chicago"],
        }
    )
    df2 = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 31, 35],  # age differs for id=2
            "city": ["NYC", "LA", "Boston"],  # city differs for id=3
        }
    )
    compare = PandasCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert sorted(result) == ["age", "city"]


def test_columns_with_mismatches_no_mismatches():
    """Test columns_with_mismatches when all columns match."""
    df1 = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    df2 = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    compare = PandasCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == []


def test_columns_with_mismatches_excludes_join_columns():
    """Test that join columns are excluded from the result."""
    df1 = pd.DataFrame({"id": [1, 2, 3], "value": ["a", "b", "c"]})
    df2 = pd.DataFrame(
        {
            "id": [1, 2, 4],  # id=3 missing, id=4 added
            "value": ["a", "b", "d"],
        }
    )
    compare = PandasCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    # 'id' should not be in the result even though there are row mismatches
    assert "id" not in result
    # Result should be empty because 'value' matches for the intersecting rows
    assert result == []


def test_columns_with_mismatches_with_nulls():
    """Test columns_with_mismatches with null values."""
    df1 = pd.DataFrame({"id": [1, 2, 3], "value": ["a", None, "c"]})
    df2 = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "value": ["a", "b", "c"],  # null differs to 'b' for id=2
        }
    )
    compare = PandasCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == ["value"]


def test_columns_with_mismatches_multiple_join_columns():
    """Test columns_with_mismatches with multiple join columns."""
    df1 = pd.DataFrame(
        {
            "id1": [1, 1, 2, 2],
            "id2": ["a", "b", "a", "b"],
            "value1": [10, 20, 30, 40],
            "value2": [100, 200, 300, 400],
        }
    )
    df2 = pd.DataFrame(
        {
            "id1": [1, 1, 2, 2],
            "id2": ["a", "b", "a", "b"],
            "value1": [10, 25, 30, 40],  # value1 differs for (1, 'b')
            "value2": [100, 200, 305, 400],  # value2 differs for (2, 'a')
        }
    )
    compare = PandasCompare(df1, df2, join_columns=["id1", "id2"])
    result = compare.columns_with_mismatches()
    assert "id1" not in result
    assert "id2" not in result
    assert sorted(result) == ["value1", "value2"]


def test_columns_with_mismatches_empty_dataframes():
    """Test columns_with_mismatches with empty dataframes."""
    df1 = pd.DataFrame({"id": [], "value": []})
    df2 = pd.DataFrame({"id": [], "value": []})
    compare = PandasCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == []


def test_compare_empty_arrow_backed_join_keys():
    """Regression for #514: empty Arrow-backed join keys must not crash merge."""
    import pyarrow as pa

    for arrow_type in (pa.string(), pa.int64()):
        dtype = pd.ArrowDtype(arrow_type)
        df1 = pd.DataFrame(
            {
                "key1": pd.Series([], dtype=dtype),
                "key2": pd.Series([], dtype=dtype),
                "value": pd.Series([], dtype=dtype),
            }
        )
        df2 = pd.DataFrame(
            {
                "key1": pd.Series([], dtype=dtype),
                "key2": pd.Series([], dtype=dtype),
                "value": pd.Series([], dtype=dtype),
            }
        )

        compare = PandasCompare(
            df1,
            df2,
            join_columns=["key1", "key2"],
            ignore_spaces=True,
            ignore_case=False,
        )

        assert len(compare.intersect_rows) == 0
        assert len(compare.df1_unq_rows) == 0
        assert len(compare.df2_unq_rows) == 0


def test_columns_with_mismatches_on_index():
    """Test columns_with_mismatches when comparing on index."""
    df1 = pd.DataFrame(
        {"name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}, index=[1, 2, 3]
    )
    df2 = pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 31, 35],  # age differs for index=2
        },
        index=[1, 2, 3],
    )
    compare = PandasCompare(df1, df2, on_index=True)
    result = compare.columns_with_mismatches()
    # When on_index=True, join_columns is empty, so all mismatching columns should be returned
    assert result == ["age"]


@pytest.mark.parametrize(
    ("df1", "df2", "join_columns"),
    [
        # a column only in df1 whose name ends in "_match"
        (
            pd.DataFrame({"id": [1, 2], "amt": [1, 2], "is_match": [True, False]}),
            pd.DataFrame({"id": [1, 2], "amt": [1, 3]}),
            ["id"],
        ),
        # a column only in df2 whose name ends in "_match"
        (
            pd.DataFrame({"id": [1, 2], "amt": [1, 2]}),
            pd.DataFrame({"id": [1, 2], "amt": [1, 3], "is_match": [True, False]}),
            ["id"],
        ),
        # a join column whose name ends in "_match"
        (
            pd.DataFrame({"id_match": [1, 2], "amt": [1, 2]}),
            pd.DataFrame({"id_match": [1, 2], "amt": [1, 3]}),
            ["id_match"],
        ),
    ],
)
@pytest.mark.parametrize("ignore_matching_cols", [False, True])
def test_all_mismatch_column_name_ending_in_match(
    df1, df2, join_columns, ignore_matching_cols
):
    compare = datacompy.PandasCompare(df1, df2, join_columns)

    output = compare.all_mismatch(ignore_matching_cols=ignore_matching_cols)

    assert list(output.columns) == [*join_columns, "amt_df1", "amt_df2"]
    assert output[join_columns[0]].tolist() == [2]
    assert output["amt_df1"].tolist() == [2]
    assert output["amt_df2"].tolist() == [3]


def test_symmetric_tolerance():
    df1 = pd.DataFrame({"id": [1, 2], "value": [100.0, 1.0]})
    df2 = pd.DataFrame({"id": [1, 2], "value": [101.005, 1.0]})

    # By default the relative tolerance is scaled by df2's values, so swapping
    # the dataframes changes the result.
    assert datacompy.PandasCompare(df1, df2, join_columns="id", rel_tol=0.01).matches()
    assert not datacompy.PandasCompare(
        df2, df1, join_columns="id", rel_tol=0.01
    ).matches()

    for left, right in [(df1, df2), (df2, df1)]:
        compare = datacompy.PandasCompare(
            left, right, join_columns="id", rel_tol=0.01, symmetric_tolerance=True
        )
        assert compare.matches()
        assert compare.all_mismatch().empty

    # the symmetric rule takes the larger tolerance instead of adding them, so
    # with both set it can be stricter than the default
    df3 = pd.DataFrame({"id": [1], "value": [1.0]})
    df4 = pd.DataFrame({"id": [1], "value": [1.015]})
    tolerances = {"join_columns": "id", "abs_tol": 0.01, "rel_tol": 0.01}
    assert datacompy.PandasCompare(df3, df4, **tolerances).matches()
    compare = datacompy.PandasCompare(df3, df4, symmetric_tolerance=True, **tolerances)
    assert not compare.matches()
    assert len(compare.all_mismatch()) == 1


def test_numeric_comparator_subclass_without_symmetric():
    # custom comparators written against the old compare() signature must keep
    # working when symmetric_tolerance is left off
    from datacompy.comparator.numeric import PandasNumericComparator

    class OldSignatureComparator(PandasNumericComparator):
        def compare(self, col1, col2, rtol=1e-5, atol=1e-8):
            return super().compare(col1, col2, rtol=rtol, atol=atol)

    result = columns_equal(
        pd.Series([1.0, 2.0]),
        pd.Series([1.0, 2.5]),
        comparators=[OldSignatureComparator()],
    )
    assert result.tolist() == [True, False]
