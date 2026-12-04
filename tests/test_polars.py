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

import inspect
import io
import logging
import os
import re
import sys
import tempfile
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from unittest import mock

import numpy as np
import polars as pl
import pytest
from datacompy.comparator.base import BaseComparator
from datacompy.comparator.string import polars_normalize_string_column
from datacompy.polars import (
    PolarsCompare,
    columns_equal,
    generate_id_within_group,
    temp_column_name,
)
from polars.exceptions import ComputeError, SchemaError
from polars.testing import assert_frame_equal, assert_series_equal
from pytest import raises

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)


def read_fixture_csv(data: str) -> pl.DataFrame:
    """Read a pipe-delimited fixture, keeping empty fields as empty strings.

    ``missing_utf8_is_empty_string`` was renamed to ``empty_string_is_null`` in
    polars 1.43 with the meaning inverted (``missing_utf8_is_empty_string=True``
    is ``empty_string_is_null=False``) and removed in polars 2.0, so the keyword
    has to follow whichever version is installed.
    """
    if "empty_string_is_null" in inspect.signature(pl.read_csv).parameters:
        return pl.read_csv(
            io.StringIO(data),
            separator="|",
            null_values=["NULL"],
            empty_string_is_null=False,
        )
    return pl.read_csv(
        io.StringIO(data),
        separator="|",
        null_values=["NULL"],
        missing_utf8_is_empty_string=True,
    )


def test_numeric_columns_equal_abs():
    data = """a|b|expected
1|1|True
2|2.1|True
3|4|False
4|NULL|False
NULL|4|False
NULL|NULL|True"""
    df = pl.read_csv(io.StringIO(data), separator="|", null_values=["NULL"])
    actual_out = df.select(
        columns_equal(
            pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], abs_tol=0.2
        )
    ).to_series()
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
    df = pl.read_csv(io.StringIO(data), separator="|", null_values=["NULL"])
    actual_out = df.select(
        columns_equal(
            pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], rel_tol=0.2
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_columns_equal_returns_expression():
    df = pl.DataFrame({"a": [1, 2], "b": [1, 3]})
    expr = columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    assert isinstance(expr, pl.Expr)
    assert df.select(expr).to_series().to_list() == [True, False]


def test_large_integer_columns_compared_exactly():
    df1 = pl.DataFrame({"id": [1, 2], "v": [2**60, 2**60 + 1]})
    df2 = pl.DataFrame({"id": [1, 2], "v": [2**60 + 1, 2**60 + 1]})
    compare = PolarsCompare(df1, df2, join_columns="id")
    assert not compare.matches()
    assert compare.intersect_rows.sort("id")["v_match"].to_list() == [False, True]


def test_string_columns_equal():
    data = """a|b|expected
Hi|Hi|True
Yo|Yo|True
Hey|Hey |False
résumé|resume|False
résumé|résumé|True
💩|💩|True
💩|🤔|False
" "|" "|True
"  "|" "|False
datacompy|DataComPy|False
something|NULL|False
NULL|something|False
NULL|NULL|True"""
    df = read_fixture_csv(data)
    actual_out = df.select(
        columns_equal(
            pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], rel_tol=0.2
        )
    ).to_series()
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
" "|" "|True
"  "|"       "|True
datacompy|DataComPy|False
something||False
NULL|something|False
NULL|NULL|True"""
    df = read_fixture_csv(data)
    actual_out = df.select(
        columns_equal(
            pl.col("a"),
            pl.col("b"),
            df.schema["a"],
            df.schema["b"],
            rel_tol=0.2,
            ignore_spaces=True,
        )
    ).to_series()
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
" "|" "|True
"  "|"       "|True
datacompy|DataComPy|True
something||False
NULL|something|False
NULL|NULL|True"""
    df = read_fixture_csv(data)
    actual_out = df.select(
        columns_equal(
            pl.col("a"),
            pl.col("b"),
            df.schema["a"],
            df.schema["b"],
            rel_tol=0.2,
            ignore_spaces=True,
            ignore_case=True,
        )
    ).to_series()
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
    df = read_fixture_csv(data)
    # First compare just the strings
    actual_out = df.select(
        columns_equal(
            pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], rel_tol=0.2
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Then compare converted to datetime objects
    df = df.with_columns(
        pl.col("a").str.to_datetime(strict=False).alias("a_dt"),
        pl.col("b").str.to_datetime(strict=False).alias("b_dt"),
    )
    actual_out = df.select(
        columns_equal(
            pl.col("a_dt"),
            pl.col("b_dt"),
            df.schema["a_dt"],
            df.schema["b_dt"],
            rel_tol=0.2,
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_date_columns_equal_with_ignore_spaces():
    data = """a|b|expected
2017-01-01|2017-01-01   |True
2017-01-02  |2017-01-02|True
2017-10-01  |2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||True"""
    df = read_fixture_csv(data)
    # First compare just the strings
    actual_out = df.select(
        columns_equal(
            pl.col("a"),
            pl.col("b"),
            df.schema["a"],
            df.schema["b"],
            rel_tol=0.2,
            ignore_spaces=True,
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Then compare converted to datetime objects
    df = df.with_columns(
        pl.col("a").str.strip_chars().str.to_date(strict=False).alias("a_dt"),
        pl.col("b").str.strip_chars().str.to_date(strict=False).alias("b_dt"),
    )
    actual_out = df.select(
        columns_equal(
            pl.col("a_dt"),
            pl.col("b_dt"),
            df.schema["a_dt"],
            df.schema["b_dt"],
            rel_tol=0.2,
            ignore_spaces=True,
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_date_columns_equal_with_ignore_spaces_and_case():
    data = """a|b|expected
2017-01-01|2017-01-01   |True
2017-01-02  |2017-01-02|True
2017-10-01  |2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||True"""
    df = read_fixture_csv(data)
    # First compare just the strings
    actual_out = df.select(
        columns_equal(
            pl.col("a"),
            pl.col("b"),
            df.schema["a"],
            df.schema["b"],
            rel_tol=0.2,
            ignore_spaces=True,
            ignore_case=True,
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Then compare converted to datetime objects
    df = df.with_columns(
        pl.col("a").str.strip_chars().str.to_date(strict=False).alias("a_dt"),
        pl.col("b").str.strip_chars().str.to_date(strict=False).alias("b_dt"),
    )
    actual_out = df.select(
        columns_equal(
            pl.col("a_dt"),
            pl.col("b_dt"),
            df.schema["a_dt"],
            df.schema["b_dt"],
            rel_tol=0.2,
            ignore_spaces=True,
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_date_columns_unequal():
    """I want datetime fields to match with dates stored as strings"""
    df = pl.DataFrame([{"a": "2017-01-01", "b": "2017-01-02"}, {"a": "2017-01-01"}])
    df = df.with_columns(df["a"].str.to_date().alias("a_dt"))
    df = df.with_columns(df["b"].str.to_date().alias("b_dt"))
    assert (
        df.select(
            columns_equal(
                pl.col("a"), pl.col("a_dt"), df.schema["a"], df.schema["a_dt"]
            )
        )
        .to_series()
        .all()
    )
    assert (
        df.select(
            columns_equal(
                pl.col("b"), pl.col("b_dt"), df.schema["b"], df.schema["b_dt"]
            )
        )
        .to_series()
        .all()
    )
    assert (
        df.select(
            columns_equal(
                pl.col("a_dt"), pl.col("a"), df.schema["a_dt"], df.schema["a"]
            )
        )
        .to_series()
        .all()
    )
    assert (
        df.select(
            columns_equal(
                pl.col("b_dt"), pl.col("b"), df.schema["b_dt"], df.schema["b"]
            )
        )
        .to_series()
        .all()
    )
    assert (
        not df.select(
            columns_equal(
                pl.col("b_dt"), pl.col("a"), df.schema["b_dt"], df.schema["a"]
            )
        )
        .to_series()
        .any()
    )
    assert (
        not df.select(
            columns_equal(
                pl.col("a_dt"), pl.col("b"), df.schema["a_dt"], df.schema["b"]
            )
        )
        .to_series()
        .any()
    )
    assert (
        not df.select(
            columns_equal(
                pl.col("a"), pl.col("b_dt"), df.schema["a"], df.schema["b_dt"]
            )
        )
        .to_series()
        .any()
    )
    assert (
        not df.select(
            columns_equal(
                pl.col("b"), pl.col("a_dt"), df.schema["b"], df.schema["a_dt"]
            )
        )
        .to_series()
        .any()
    )


def test_bad_date_columns():
    """If strings can't be coerced into dates then it should be false for the
    whole column.
    """
    df = pl.DataFrame(
        [{"a": "2017-01-01", "b": "2017-01-01"}, {"a": "2017-01-01", "b": "2A17-01-01"}]
    )
    df = df.with_columns(
        pl.col("a").str.to_date().alias("a_dt"),
        pl.col("b").str.to_date(strict=False).alias("b_dt"),
    )
    actual_out = df.select(
        columns_equal(pl.col("a_dt"), pl.col("b"), df.schema["a_dt"], df.schema["b"])
    ).to_series()
    assert actual_out.to_list() == [True, False]

    actual_out = df.select(
        columns_equal(pl.col("a"), pl.col("b_dt"), df.schema["a"], df.schema["b_dt"])
    ).to_series()
    assert actual_out.to_list() == [True, False]


def test_rounded_date_columns():
    """If strings can't be coerced into dates then it should be false for the
    whole column.
    """
    df = pl.DataFrame(
        [
            {"a": "2017-01-01", "b": "2017-01-01 00:00:00.000000", "exp": True},
            {"a": "2017-01-01", "b": "2017-01-01 00:00:00.123456", "exp": False},
            {"a": "2017-01-01", "b": "2017-01-01 00:00:01.000000", "exp": False},
            {"a": "2017-01-01", "b": "2017-01-01 00:00:00", "exp": True},
        ]
    )

    df = df.with_columns(df["a"].str.to_date().alias("a_dt"))
    actual = df.select(
        columns_equal(pl.col("a_dt"), pl.col("b"), df.schema["a_dt"], df.schema["b"])
    ).to_series()
    expected = df["exp"]
    assert_series_equal(actual, expected, check_names=False)


def test_decimal_float_columns_equal():
    df = pl.DataFrame(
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
    actual_out = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_float_columns_equal_rel():
    df = pl.DataFrame(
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
    actual_out = df.select(
        columns_equal(
            pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], abs_tol=0.001
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_columns_equal():
    df = pl.DataFrame(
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
    actual_out = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_columns_equal_rel():
    df = pl.DataFrame(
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
    actual_out = df.select(
        columns_equal(
            pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"], abs_tol=0.001
        )
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_infinity_and_beyond():
    df = pl.DataFrame(
        [
            {"a": np.inf, "b": np.inf, "expected": True},
            {"a": -np.inf, "b": -np.inf, "expected": True},
            {"a": -np.inf, "b": np.inf, "expected": False},
            {"a": np.inf, "b": -np.inf, "expected": False},
            {"a": 1, "b": 1, "expected": True},
            {"a": 1, "b": 0, "expected": False},
        ]
    )
    actual_out = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_compare_df_setter_bad():
    df = pl.DataFrame([{"a": 1, "c": 2}, {"a": 2, "c": 2}])
    df_same_col_names = pl.DataFrame([{"a": 1, "A": 2}, {"a": 2, "A": 2}])
    df_dupe = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    with raises(TypeError, match="df1 must be a Polars DataFrame"):
        PolarsCompare("a", "a", ["a"])
    with raises(ValueError, match="df1 must have all columns from join_columns"):
        PolarsCompare(df, df.clone(), ["b"])
    with raises(ValueError, match="df1 must have unique column names"):
        PolarsCompare(df_same_col_names, df_same_col_names.clone(), ["a"])
    assert PolarsCompare(df_dupe, df_dupe.clone(), ["a", "b"]).df1.equals(df_dupe)


def test_columns_differing_only_by_case_raise_value_error():
    df = pl.DataFrame({"A": [1, 2], "a": [3, 4]})
    with raises(ValueError, match="df1 must have unique column names"):
        PolarsCompare(df, df.clone(), ["a"])


def test_compare_df_setter_good():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pl.DataFrame([{"A": 1, "B": 2}, {"A": 2, "B": 3}])
    compare = PolarsCompare(df1, df2, ["a"])
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)
    assert compare.join_columns == ["a"]
    compare = PolarsCompare(df1, df2, ["A", "b"])
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)
    assert compare.join_columns == ["a", "b"]


def test_compare_df_setter_different_cases():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pl.DataFrame([{"A": 1, "b": 2}, {"A": 2, "b": 3}])
    compare = PolarsCompare(df1, df2, ["a"])
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)


def test_compare_df_setter_bad_index():
    df = pl.DataFrame([{"a": 1, "A": 2}, {"a": 2, "A": 2}])
    with raises(TypeError, match="df1 must be a Polars DataFrame"):
        PolarsCompare("a", "a", join_columns="a")
    with raises(ValueError, match="df1 must have unique column names"):
        PolarsCompare(df, df.clone(), join_columns="a")


def test_compare_df_setter_good_index():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    compare = PolarsCompare(df1, df2, join_columns="a")
    assert compare.df1.equals(df1)
    assert compare.df2.equals(df2)


def test_columns_overlap():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    compare = PolarsCompare(df1, df2, ["a"])
    assert compare.df1_unq_columns() == set()
    assert compare.df2_unq_columns() == set()
    assert compare.intersect_columns() == {"a", "b"}


def test_columns_no_overlap():
    df1 = pl.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}])
    df2 = pl.DataFrame([{"a": 1, "b": 2, "d": "oh"}, {"a": 2, "b": 3, "d": "ya"}])
    compare = PolarsCompare(df1, df2, ["a"])
    assert compare.df1_unq_columns() == {"c"}
    assert compare.df2_unq_columns() == {"d"}
    assert compare.intersect_columns() == {"a", "b"}


def test_columns_maintain_order_through_set_operations():
    df1 = pl.DataFrame(
        [
            (("A"), (0), (1), (2), (3), (4), (-2)),
            (("B"), (0), (2), (2), (3), (4), (-3)),
        ],
        schema=["join", "f", "g", "b", "h", "a", "c"],
        orient="row",
    )
    df2 = pl.DataFrame(
        [
            (("A"), (0), (1), (2), (-1), (4), (-3)),
            (("B"), (1), (2), (3), (-1), (4), (-2)),
        ],
        schema=["join", "e", "h", "b", "a", "g", "d"],
        orient="row",
    )
    compare = PolarsCompare(df1, df2, ["join"])
    assert list(compare.df1_unq_columns()) == ["f", "c"]
    assert list(compare.df2_unq_columns()) == ["e", "d"]
    assert list(compare.intersect_columns()) == ["join", "g", "b", "h", "a"]


def test_10k_rows():
    rng = np.random.default_rng()
    df1 = pl.DataFrame(rng.integers(0, 100, size=(10000, 2)), schema=["b", "c"])
    df1 = df1.with_row_index()
    df1.columns = ["a", "b", "c"]
    df2 = df1.clone()
    df2 = df2.with_columns(pl.col("b") + 0.1)
    compare_tol = PolarsCompare(df1, df2, ["a"], abs_tol=0.2)
    assert compare_tol.matches()
    assert len(compare_tol.df1_unq_rows) == 0
    assert len(compare_tol.df2_unq_rows) == 0
    assert compare_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert compare_tol.intersect_rows_match()

    compare_no_tol = PolarsCompare(df1, df2, ["a"])
    assert not compare_no_tol.matches()
    assert len(compare_no_tol.df1_unq_rows) == 0
    assert len(compare_no_tol.df2_unq_rows) == 0
    assert compare_no_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_no_tol.all_columns_match()
    assert compare_no_tol.all_rows_overlap()
    assert not compare_no_tol.intersect_rows_match()


def test_subset(caplog):
    caplog.set_level(logging.DEBUG)
    df1 = pl.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}])
    df2 = pl.DataFrame([{"a": 1, "c": "hi"}])
    comp = PolarsCompare(df1, df2, ["a"])
    assert comp.subset()
    assert "Checking equality" in caplog.text


def test_not_subset(caplog):
    caplog.set_level(logging.INFO)
    df1 = pl.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}])
    df2 = pl.DataFrame([{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "great"}])
    comp = PolarsCompare(df1, df2, ["a"])
    assert not comp.subset()
    assert "c: 1 / 2 (50.00%) match" in caplog.text


def test_large_subset():
    rng = np.random.default_rng()
    df1 = pl.DataFrame(rng.integers(0, 100, size=(10000, 2)), schema=["b", "c"])
    df1 = df1.with_row_index()
    df1.columns = ["a", "b", "c"]
    df2 = df1[["a", "b"]].sample(50).clone()
    comp = PolarsCompare(df1, df2, ["a"])
    assert not comp.matches()
    assert comp.subset()


def test_string_joiner():
    df1 = pl.DataFrame([{"ab": 1, "bc": 2}, {"ab": 2, "bc": 2}])
    df2 = pl.DataFrame([{"ab": 1, "bc": 2}, {"ab": 2, "bc": 2}])
    compare = PolarsCompare(df1, df2, "ab")
    assert compare.matches()


def test_float_and_string_with_joins():
    df1 = pl.DataFrame([{"a": float("1"), "b": 2}, {"a": float("2"), "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    with raises((ComputeError, SchemaError)):
        PolarsCompare(df1, df2, "a")


def test_decimal_with_nulls():
    df1 = pl.DataFrame([{"a": 1, "b": Decimal("2")}, {"a": 2, "b": Decimal("2")}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}, {"a": 3, "b": 2}])
    compare = PolarsCompare(df1, df2, "a")
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_strings_with_joins():
    df1 = pl.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pl.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    compare = PolarsCompare(df1, df2, "a")
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_temp_column_name():
    df1 = pl.DataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = pl.DataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_0"


def test_temp_column_name_one_has():
    df1 = pl.DataFrame([{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}])
    df2 = pl.DataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_1"


def test_temp_column_name_both_have_temp_1():
    df1 = pl.DataFrame([{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}])
    df2 = pl.DataFrame(
        [
            {"_temp_0": "hi", "b": 2},
            {"_temp_0": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_1"


def test_temp_column_name_both_have_temp_2():
    df1 = pl.DataFrame([{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}])
    df2 = pl.DataFrame(
        [
            {"_temp_0": "hi", "b": 2},
            {"_temp_1": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_2"


def test_temp_column_name_one_already():
    df1 = pl.DataFrame([{"_temp_1": "hi", "b": 2}, {"_temp_1": "bye", "b": 2}])
    df2 = pl.DataFrame(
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
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_two_fields():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 2}])
    compare = PolarsCompare(df1, df2, join_columns=["a", "b"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_two_vals_1():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_two_vals_2():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    assert not compare.matches()
    assert len(compare.df1_unq_rows) == 1
    assert len(compare.df2_unq_rows) == 1
    assert len(compare.intersect_rows) == 1
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_three_to_two_vals():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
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
    df1 = pl.read_csv(io.StringIO(data), separator=",")
    df2 = df1.clone()
    compare_acct = PolarsCompare(df1, df2, join_columns=["acct_id"])
    assert compare_acct.matches()
    compare_unq = PolarsCompare(
        df1,
        df2,
        join_columns=["acct_id", "acct_sfx_num", "trxn_post_dt", "trxn_post_seq_num"],
    )
    assert compare_unq.matches()
    # Just render the report to make sure it renders.
    compare_acct.report()
    compare_unq.report()


def test_strings_with_joins_with_ignore_spaces():
    df1 = pl.DataFrame([{"a": "hi", "b": " A"}, {"a": "bye", "b": "A"}])
    df2 = pl.DataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "A "}])
    compare = PolarsCompare(df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = PolarsCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_strings_with_joins_with_ignore_case():
    df1 = pl.DataFrame([{"a": "hi", "b": "a"}, {"a": "bye", "b": "A"}])
    df2 = pl.DataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "a"}])
    compare = PolarsCompare(df1, df2, "a", ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = PolarsCompare(df1, df2, "a", ignore_case=True)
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
    df1 = pl.DataFrame([{"a": "hi", "b": 1}, {"a": "hi ", "b": 2}])
    df2 = pl.DataFrame([{"a": keys2[0], "b": 1}, {"a": keys2[1], "b": 2}])
    compare = PolarsCompare(df1, df2, "a", ignore_spaces=True)
    assert compare._any_dupes
    assert len(compare.intersect_rows) == 2
    assert len(compare.df1_unq_rows) == 0
    assert len(compare.df2_unq_rows) == 0
    assert compare.matches()


def test_decimal_with_joins_with_ignore_spaces():
    df1 = pl.DataFrame([{"a": 1, "b": " A"}, {"a": 2, "b": "A"}])
    df2 = pl.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A "}])
    compare = PolarsCompare(df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = PolarsCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_decimal_with_joins_with_ignore_case():
    df1 = pl.DataFrame([{"a": 1, "b": "a"}, {"a": 2, "b": "A"}])
    df2 = pl.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "a"}])
    compare = PolarsCompare(df1, df2, "a", ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = PolarsCompare(df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_joins_with_ignore_spaces():
    df1 = pl.DataFrame([{"a": 1, "b": " A"}, {"a": 2, "b": "A"}])
    df2 = pl.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A "}])
    compare = PolarsCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_joins_with_ignore_case():
    df1 = pl.DataFrame([{"a": 1, "b": "a"}, {"a": 2, "b": "A"}])
    df2 = pl.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "a"}])
    compare = PolarsCompare(df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_full_join_counts_all_matches():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = PolarsCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert compare.count_matching_rows() == 2


def test_strings_with_ignore_spaces_and_join_columns():
    df1 = pl.DataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "A"}])
    df2 = pl.DataFrame([{"a": " hi ", "b": "A"}, {"a": " bye ", "b": "A"}])
    compare = PolarsCompare(df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.count_matching_rows() == 0

    compare = PolarsCompare(df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2


def test_integers_with_ignore_spaces_and_join_columns():
    df1 = pl.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A"}])
    df2 = pl.DataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A"}])
    compare = PolarsCompare(df1, df2, "a", ignore_spaces=False)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2

    compare = PolarsCompare(df1, df2, "a", ignore_spaces=True)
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
    df1 = pl.read_csv(io.StringIO(data1), separator=",")
    df2 = pl.read_csv(io.StringIO(data2), separator=",")
    compare = PolarsCompare(df1, df2, "acct_id")

    output = compare.sample_mismatch(column="name", sample_count=1)
    assert output.shape[0] == 1
    assert (output["name_df1"] != output["name_df2"]).all()

    output = compare.sample_mismatch(column="name", sample_count=2)
    assert output.shape[0] == 2
    assert (output["name_df1"] != output["name_df2"]).all()

    output = compare.sample_mismatch(column="name", sample_count=3)
    assert output.shape[0] == 2
    assert (output["name_df2"] != ["name_df1"]).all()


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
    df1 = pl.read_csv(io.StringIO(data1), separator=",")
    df2 = pl.read_csv(io.StringIO(data2), separator=",")
    compare = PolarsCompare(df1, df2, "acct_id")

    output = compare.all_mismatch()
    assert output.shape[0] == 4
    assert output.shape[1] == 9

    assert (output["name_df1"] != output["name_df2"]).sum() == 2
    assert (~(output["name_df1"] != output["name_df2"])).sum() == 2

    assert (output["dollar_amt_df1"] != output["dollar_amt_df2"]).sum() == 1
    assert (~(output["dollar_amt_df1"] != output["dollar_amt_df2"])).sum() == 3

    # need to use eq_missing
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2).not_())[
            "acct_id"
        ].count()
        == 3
    )
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2))[
            "acct_id"
        ].count()
        == 1
    )

    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2).not_())[
            "acct_id"
        ].count()
        == 4
    )
    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2))[
            "acct_id"
        ].count()
        == 0
    )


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
    df1 = pl.read_csv(io.StringIO(data1), separator=",")
    df2 = pl.read_csv(io.StringIO(data2), separator=",")
    compare = PolarsCompare(df1, df2, "acct_id")

    output = compare.all_mismatch()
    assert output.shape[0] == 4
    assert output.shape[1] == 9

    assert (output["name_df1"] != output["name_df2"]).sum() == 0
    assert (~(output["name_df1"] != output["name_df2"])).sum() == 4

    assert (output["dollar_amt_df1"] != output["dollar_amt_df2"]).sum() == 0
    assert (~(output["dollar_amt_df1"] != output["dollar_amt_df2"])).sum() == 4

    # need to use eq_missing
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2).not_())[
            "acct_id"
        ].count()
        == 3
    )
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2))[
            "acct_id"
        ].count()
        == 1
    )

    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2).not_())[
            "acct_id"
        ].count()
        == 4
    )
    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2))[
            "acct_id"
        ].count()
        == 0
    )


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
    df1 = pl.read_csv(io.StringIO(data1), separator=",")
    df2 = pl.read_csv(io.StringIO(data2), separator=",")
    compare = PolarsCompare(df1, df2, "acct_id")

    output = compare.all_mismatch(ignore_matching_cols=True)

    assert output.shape[0] == 4
    assert output.shape[1] == 5

    # need to use eq_missing
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2).not_())[
            "acct_id"
        ].count()
        == 3
    )
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2))[
            "acct_id"
        ].count()
        == 1
    )

    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2).not_())[
            "acct_id"
        ].count()
        == 4
    )
    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2))[
            "acct_id"
        ].count()
        == 0
    )

    assert not ("name_df1" in output and "name_df2" in output)
    assert not ("dollar_amt_df1" in output and "dollar_amt_df1" in output)


def test_all_mismatch_ignore_matching_cols_some_cols_matching():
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
    df1 = pl.read_csv(io.StringIO(data1), separator=",")
    df2 = pl.read_csv(io.StringIO(data2), separator=",")
    compare = PolarsCompare(df1, df2, "acct_id")

    output = compare.all_mismatch(ignore_matching_cols=True)

    assert output.shape[0] == 4
    assert output.shape[1] == 5

    # need to use eq_missing
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2).not_())[
            "acct_id"
        ].count()
        == 3
    )
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2))[
            "acct_id"
        ].count()
        == 1
    )

    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2).not_())[
            "acct_id"
        ].count()
        == 4
    )
    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2))[
            "acct_id"
        ].count()
        == 0
    )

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
    df1 = pl.read_csv(io.StringIO(data1), separator=",")
    df2 = pl.read_csv(io.StringIO(data2), separator=",")
    compare = PolarsCompare(df1, df2, "acct_id")

    output = compare.all_mismatch()
    assert output.shape[0] == 4
    assert output.shape[1] == 9

    assert (output["name_df1"] != output["name_df2"]).sum() == 2
    assert (~(output["name_df1"] != output["name_df2"])).sum() == 2

    assert (output["dollar_amt_df1"] != output["dollar_amt_df2"]).sum() == 1
    assert (~(output["dollar_amt_df1"] != output["dollar_amt_df2"])).sum() == 3

    # need to use eq_missing
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2).not_())[
            "acct_id"
        ].count()
        == 3
    )
    assert (
        output.filter(pl.col.float_fld_df1.eq_missing(pl.col.float_fld_df2))[
            "acct_id"
        ].count()
        == 1
    )

    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2).not_())[
            "acct_id"
        ].count()
        == 4
    )
    assert (
        output.filter(pl.col.date_fld_df1.eq_missing(pl.col.date_fld_df2))[
            "acct_id"
        ].count()
        == 0
    )


MAX_DIFF_DF = pl.DataFrame(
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
        "nulls": [None, None, None, None, None],
        "some_nulls": [10, 10, 10, None, None],
    },
    strict=False,
)


@pytest.mark.skipif(pl.__version__ < "1.0.0", reason="polars breaking changes")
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
        ("nulls", 1),
        ("some_nulls", 9),
    ],
)
def test_max_diff_column_stat(column, expected):
    df1 = pl.DataFrame({"id": range(MAX_DIFF_DF.height), "value": MAX_DIFF_DF["base"]})
    df2 = pl.DataFrame({"id": range(MAX_DIFF_DF.height), "value": MAX_DIFF_DF[column]})
    compare = PolarsCompare(df1, df2, join_columns="id")
    stat = next(stat for stat in compare.column_stats if stat["column"] == "value")
    assert np.isclose(stat["max_diff"], expected)


@pytest.mark.parametrize(
    "values",
    [
        [date(2020, 1, 1), date(2020, 1, 3)],
        [datetime(2020, 1, 1), datetime(2020, 1, 3)],
        [timedelta(days=1), timedelta(days=3)],
        [time(1, 0), time(3, 0)],
    ],
)
def test_max_diff_column_stat_temporal(values):
    df1 = pl.DataFrame({"id": [1, 2], "value": [values[0], values[0]]})
    df2 = pl.DataFrame({"id": [1, 2], "value": values})
    compare = PolarsCompare(df1, df2, join_columns="id")
    stat = next(stat for stat in compare.column_stats if stat["column"] == "value")
    assert stat["max_diff"] == 0


@pytest.mark.parametrize(
    "temporal",
    [
        pl.Series([date(2020, 1, 1), date(2020, 1, 3)]),
        pl.Series([datetime(2020, 1, 1), datetime(2020, 1, 3)]),
        pl.Series([time(1, 0), time(3, 0)]),
    ],
)
def test_max_diff_column_stat_mixed_temporal_numeric(temporal):
    numeric = pl.Series([1, 2], dtype=pl.Int64)
    for left, right in ((temporal, numeric), (numeric, temporal)):
        df1 = pl.DataFrame({"id": [1, 2], "value": left})
        df2 = pl.DataFrame({"id": [1, 2], "value": right})
        compare = PolarsCompare(df1, df2, join_columns="id")
        stat = next(stat for stat in compare.column_stats if stat["column"] == "value")
        assert stat["max_diff"] == 0


def test_dupes_with_nulls():
    df1 = pl.DataFrame(
        {
            "fld_1": [1, 2, 2, 3, 3, 4, 5, 5],
            "fld_2": ["A", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        },
        strict=False,
    )
    df2 = pl.DataFrame(
        {"fld_1": [1, 2, 3, 4, 5], "fld_2": ["A", np.nan, np.nan, np.nan, np.nan]},
        strict=False,
    )
    comp = PolarsCompare(df1, df2, join_columns=["fld_1", "fld_2"])
    assert comp.subset()


def test_dupes_with_nulls_in_leading_non_join_column():
    df1 = pl.DataFrame({"a": [None, None, "x"], "b": [1, 1, 1], "c": [1, 2, 3]})
    df2 = pl.DataFrame({"a": [None, None, "x"], "b": [1, 1, 1], "c": [1, 2, 3]})
    compare = PolarsCompare(df1, df2, join_columns=["b"])
    assert compare.matches()
    assert len(compare.intersect_rows) == 3


def test_dupes_with_all_null_leading_non_join_column():
    df1 = pl.DataFrame(
        {"a": [None, None, None], "b": [1, 1, 2], "c": [1, 2, 3]},
        schema_overrides={"a": pl.String},
    )
    df2 = pl.DataFrame(
        {"a": [None, None, None], "b": [1, 1, 2], "c": [1, 5, 3]},
        schema_overrides={"a": pl.String},
    )
    compare = PolarsCompare(df1, df2, join_columns=["b"])
    assert not compare.matches()
    assert len(compare.intersect_rows) == 3
    assert len(compare.df1_unq_rows) == 0
    assert len(compare.df2_unq_rows) == 0
    assert compare.count_matching_rows() == 2


def test_dupes_with_nulls_in_leading_non_join_column_multi_key():
    df1 = pl.DataFrame(
        {"a": [None, None, None, "y"], "b": [1, 1, 2, 2], "c": [10, 10, 20, 21]}
    )
    df2 = df1.clone()
    compare = PolarsCompare(df1, df2, join_columns=["b", "c"])
    assert compare.matches()
    assert len(compare.intersect_rows) == 4

    df3 = pl.DataFrame(
        {"a": [None, "z", None, "y"], "b": [1, 1, 2, 2], "c": [10, 10, 20, 21]}
    )
    compare = PolarsCompare(df1, df3, join_columns=["b", "c"])
    assert not compare.matches()
    assert len(compare.intersect_rows) == 4
    assert compare.count_matching_rows() == 3


@pytest.mark.parametrize(
    "dataframe,expected",
    [
        (
            pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]}),
            pl.Series([1, 1, 1], strict=False),
        ),
        (
            pl.DataFrame(
                {"a": ["a", "a", "DATACOMPY_NULL"], "b": [1, 1, 2]}, strict=False
            ),
            pl.Series([1, 2, 1], strict=False),
        ),
        (
            pl.DataFrame({"a": [-999, 2, 3], "b": [1, 2, 3]}, strict=False),
            pl.Series([1, 1, 1], strict=False),
        ),
        (
            pl.DataFrame({"a": [1, np.nan, np.nan], "b": [1, 2, 2]}, strict=False),
            pl.Series([1, 1, 2], strict=False),
        ),
        (
            pl.DataFrame(
                {"a": ["1", np.nan, np.nan], "b": ["1", "2", "2"]}, strict=False
            ),
            pl.Series([1, 1, 2], strict=False),
        ),
        (
            pl.DataFrame(
                {"a": [datetime(2018, 1, 1), None, None], "b": ["1", "2", "2"]},
                strict=False,
            ),
            pl.Series([1, 1, 2], strict=False),
        ),
        (
            pl.DataFrame({"c": [None, None, 1], "a": [1, 1, 1], "b": [1, 1, 1]}),
            pl.Series([1, 2, 3], strict=False),
        ),
        (
            pl.DataFrame({"c": [None, "x", None], "a": [1, 1, 2], "b": [1, 1, 2]}),
            pl.Series([1, 2, 1], strict=False),
        ),
    ],
)
def test_generate_id_within_group(dataframe, expected):
    assert (generate_id_within_group(dataframe, ["a", "b"]) == expected).all()


@pytest.mark.skipif(pl.__version__ < "1.0.0", reason="polars breaking changes")
@pytest.mark.parametrize(
    "dataframe, message",
    [
        (
            pl.DataFrame(
                {"a": [1, None, "DATACOMPY_NULL"], "b": [1, 2, 3]}, strict=False
            ),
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
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pl.DataFrame({"a": [1, 2, 3], "B": [0, 1, 2]})
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # should not match
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pl.DataFrame({"a": [1, 2, 3], "B": [0, 1, 2]})
    compare = PolarsCompare(df1, df2, join_columns=["a"], cast_column_names_lower=False)
    assert not compare.matches()

    # test join column
    # should match
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pl.DataFrame({"A": [1, 2, 3], "B": [0, 1, 2]})
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    assert compare.matches()
    # should fail because "a" is not found in df2
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]})
    df2 = pl.DataFrame({"A": [1, 2, 3], "B": [0, 1, 2]})
    expected_message = "df2 must have all columns from join_columns"
    with raises(ValueError, match=expected_message):
        compare = PolarsCompare(
            df1, df2, join_columns=["a"], cast_column_names_lower=False
        )


@mock.patch("datacompy.report.render")
@mock.patch("datacompy.base.save_html_report")
def test_save_html(mock_save_html, mock_render):
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])

    # Test without HTML file
    compare.report()
    mock_render.assert_called_once()
    mock_save_html.assert_not_called()

    mock_render.reset_mock()
    mock_save_html.reset_mock()

    # Test with HTML file
    compare.report(html_file="test.html")
    mock_render.assert_called_once()
    mock_save_html.assert_called_once()
    args, _ = mock_save_html.call_args
    assert len(args) == 2
    assert args[1] == "test.html"  # The filename


def test_full_join_counts_no_matches():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df2 = pl.DataFrame([{"a": 1, "b": 4}, {"a": 1, "b": 5}])
    compare = PolarsCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 0
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort("a"),
        pl.DataFrame([1, 1, 1, 1], schema=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort("b"),
        pl.DataFrame([2, 3, 4, 5], schema=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort(["a", "b"]),
        pl.DataFrame(
            [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 1, "b": 4}, {"a": 1, "b": 5}]
        ),
    )


def test_full_join_counts_some_matches():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 5}])
    compare = PolarsCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 1
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort("a"),
        pl.DataFrame([1, 1], schema=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort("b"),
        pl.DataFrame([3, 5], schema=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort(["a", "b"]),
        pl.DataFrame(
            [
                {"a": 1, "b": 3},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_non_full_join_counts_no_matches():
    df1 = pl.DataFrame([{"a": 1, "b": 2, "c": 4}, {"a": 1, "b": 3, "c": 4}])
    df2 = pl.DataFrame([{"a": 1, "b": 4, "d": 5}, {"a": 1, "b": 5, "d": 5}])
    compare = PolarsCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert not compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 0
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort("a"),
        pl.DataFrame([1, 1, 1, 1], schema=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort("b"),
        pl.DataFrame([2, 3, 4, 5], schema=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort(["a", "b"]),
        pl.DataFrame(
            [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 1, "b": 4}, {"a": 1, "b": 5}]
        ),
    )


def test_non_full_join_counts_some_matches():
    df1 = pl.DataFrame([{"a": 1, "b": 2, "c": 4}, {"a": 1, "b": 3, "c": 4}])
    df2 = pl.DataFrame([{"a": 1, "b": 2, "d": 5}, {"a": 1, "b": 5, "d": 5}])
    compare = PolarsCompare(df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert not compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 1
    assert_frame_equal(
        compare.sample_mismatch(column="a").sort("a"),
        pl.DataFrame([1, 1], schema=["a"]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b").sort("b"),
        pl.DataFrame([3, 5], schema=["b"]),
    )
    assert_frame_equal(
        compare.all_mismatch().sort(["a", "b"]),
        pl.DataFrame(
            [
                {"a": 1, "b": 3},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_full_join_null_key_sample_mismatch():
    df1 = pl.DataFrame({"a": [1, None, 3], "b": ["x", "y", "z"]})
    df2 = pl.DataFrame({"a": [1, None], "b": ["x", "y"]})
    compare = PolarsCompare(df1, df2, ["a", "b"])
    assert compare.count_matching_rows() == 2
    assert_frame_equal(
        compare.sample_mismatch(column="a"),
        pl.DataFrame({"a": [3]}),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b"),
        pl.DataFrame({"b": ["z"]}),
    )
    assert "z" in compare.report()
    # a null key without any unique rows gives an empty sample
    same = PolarsCompare(df2, df2.clone(), ["a", "b"])
    assert len(same.sample_mismatch(column="a")) == 0


def test_all_null_column_equal():
    df = pl.DataFrame({"a": [None, None, None], "b": [None, None, None]})
    actual_out = (
        df.select(
            columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
        )
        .to_series()
        .to_list()
    )
    assert actual_out == [True, True, True]


def test_all_null_column_compare_matches():
    df1 = pl.DataFrame({"id": [1, 2, 3], "note": [None, None, None]})
    df2 = pl.DataFrame({"id": [1, 2, 3], "note": [None, None, None]})
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    assert compare.matches()
    assert compare.count_matching_rows() == 3


def test_all_null_column_vs_string_column():
    df1 = pl.DataFrame({"id": [1, 2, 3], "note": [None, None, None]})
    df2 = pl.DataFrame({"id": [1, 2, 3], "note": [None, "b", None]})
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    assert not compare.matches()
    assert compare.count_matching_rows() == 2


def test_all_null_column_empty_frames_report():
    df = pl.DataFrame(schema={"id": pl.Int64, "note": pl.Null})
    compare = PolarsCompare(df, df.clone(), join_columns=["id"])
    assert "Number of rows in common: 0" in compare.report()


def test_categorical_column():
    df = pl.DataFrame(
        {
            "idx": [1, 2, 3],
            "foo": ["A", "B", np.nan],
            "bar": ["A", "B", np.nan],
            "foo_bad": ["    A   ", "B", np.nan],
        },
        strict=False,
        schema={
            "idx": pl.Int32,
            "foo": pl.Categorical,
            "bar": pl.Categorical,
            "foo_bad": pl.Categorical,
        },
    )

    actual_out = df.select(
        columns_equal(
            pl.col("foo"),
            pl.col("bar"),
            df.schema["foo"],
            df.schema["bar"],
            ignore_spaces=True,
            ignore_case=True,
        )
    ).to_series()
    assert actual_out.all()

    actual_out = df.select(
        columns_equal(
            pl.col("foo"),
            pl.col("foo_bad"),
            df.schema["foo"],
            df.schema["foo_bad"],
            ignore_spaces=True,
            ignore_case=True,
        )
    ).to_series()
    assert list(actual_out) == [False, True, True]

    compare = PolarsCompare(df, df, join_columns=["idx"])
    assert compare.intersect_rows["foo_match"].all()
    assert compare.intersect_rows["bar_match"].all()


def test_enum_column():
    enum_abc = pl.Enum(["A", "B", "C"])
    df1 = pl.DataFrame(
        {"id": [1, 2, 3], "status": ["A", "B", None]},
        schema={"id": pl.Int64, "status": enum_abc},
    )
    df2 = df1.clone()

    compare = PolarsCompare(df1, df2, join_columns=["id"])
    assert compare.matches()
    assert compare.intersect_rows["status_match"].all()

    df3 = pl.DataFrame(
        {"id": [1, 2, 3], "status": ["B", "B", None]},
        schema={"id": pl.Int64, "status": pl.Enum(["C", "B"])},
    )
    mismatch_compare = PolarsCompare(df1, df3, join_columns=["id"])
    assert not mismatch_compare.matches()
    assert mismatch_compare.intersect_rows["status_match"].to_list() == [
        False,
        True,
        True,
    ]
    assert mismatch_compare.sample_mismatch("status")["id"].to_list() == [1]
    assert mismatch_compare.all_mismatch()["id"].to_list() == [1]


def test_string_as_numeric():
    df = pl.DataFrame(
        {
            "a": ["9998700990704001708177961516923014"],
            "b": ["9998700990704001708177961516923015"],
        }
    )
    actual_out = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert not actual_out.all()


def test_single_date_columns_equal_to_string():
    data = """a|b|expected
2017-01-01|2017-01-01   |False
2017-01-02  |2017-01-02|True
2017-10-01  |2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||True"""
    df = read_fixture_csv(data)
    df = df.with_columns(
        pl.col("a").str.strip_chars().str.to_date(strict=False).alias("a_dt")
    )

    actual_out = df.select(
        columns_equal(
            pl.col("a_dt"),
            pl.col("b"),
            df.schema["a_dt"],
            df.schema["b"],
            rel_tol=0.2,
            ignore_spaces=True,
        )
    ).to_series()  # ignore_spaces is ignored
    expect_out = df["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_temporal_equal():
    data = """a|b|expected
2017-01-01|2017-01-01|True
2017-01-02|2017-01-02|True
2017-10-01|2017-10-10   |False
2017-01-01||False
|2017-01-01|False
||True"""
    df = read_fixture_csv(data)
    expect_out = df["expected"]

    df = df.with_columns(
        pl.col("a").str.to_date(strict=False).alias("a_date"),
        pl.col("b").str.to_date(strict=False).alias("b_date"),
        pl.col("a").str.to_datetime(strict=False).alias("a_datetime"),
        pl.col("b").str.to_datetime(strict=False).alias("b_datetime"),
    )

    actual_out = df.select(
        columns_equal(
            pl.col("a_date"), pl.col("b_date"), df.schema["a_date"], df.schema["b_date"]
        )
    ).to_series()
    assert_series_equal(expect_out, actual_out, check_names=False)

    actual_out = df.select(
        columns_equal(
            pl.col("a_datetime"),
            pl.col("b_datetime"),
            df.schema["a_datetime"],
            df.schema["b_datetime"],
        )
    ).to_series()
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_columns_equal_arrays():
    # all equal
    df = pl.DataFrame(
        {"a": [[1], [2], [3], [4], [5]], "b": [[1], [2], [3], [4], [5]]},
        schema={"a": pl.Array(pl.Int64, 1), "b": pl.Array(pl.Int64, 1)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert actual.explode().all()

    # all mismatch
    df = pl.DataFrame(
        {"a": [[1], [2], [3], [4], [5]], "b": [[2], [3], [4], [5], [6]]},
        schema={"a": pl.Array(pl.Int64, 1), "b": pl.Array(pl.Int64, 1)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert not actual.explode().all()

    # some equal
    df = pl.DataFrame(
        {"a": [[1], [2], [3], [4], [5]], "b": [[1], [1], [3], [4], [5]]},
        schema={"a": pl.Array(pl.Int64, 1), "b": pl.Array(pl.Int64, 1)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert (actual.explode() == pl.Series([True, False, True, True, True])).all()

    # empty
    df = pl.DataFrame(
        {"a": [[], [], [], [], []], "b": [[], [], [], [], []]},
        schema={"a": pl.Array(pl.Int64, 0), "b": pl.Array(pl.Int64, 0)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert actual.explode().all()


def test_columns_equal_lists():
    # all equal
    df = pl.DataFrame(
        {"a": [[1], [2], [3], [4], [5]], "b": [[1], [2], [3], [4], [5]]},
        schema={"a": pl.List(pl.Int64), "b": pl.List(pl.Int64)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert actual.all()

    # all mismatch
    df = pl.DataFrame(
        {"a": [[1], [2], [3], [4], [5]], "b": [[2], [3], [4], [5], [6]]},
        schema={"a": pl.List(pl.Int64), "b": pl.List(pl.Int64)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert not actual.all()

    # some equal
    df = pl.DataFrame(
        {"a": [[1], [2], [3], [4], [5]], "b": [[1], [1], [3], [4], [5]]},
        schema={"a": pl.List(pl.Int64), "b": pl.List(pl.Int64)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert (actual == pl.Series([True, False, True, True, True])).all()

    # different shapes
    df = pl.DataFrame(
        {
            "a": [[], [np.nan], [1, 2], [1, 3], [2, 3], [1, 2, 3]],
            "b": [[], [np.nan], [1, 2, 3], [1, 3], [2, 3], [1, 2]],
        },
        schema={"a": pl.List(pl.Float64), "b": pl.List(pl.Float64)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert (actual == pl.Series([True, True, False, True, True, False])).all()

    # empty
    df = pl.DataFrame(
        {"a": [[], [], [], [], []], "b": [[], [], [], [], []]},
        schema={"a": pl.Array(pl.Int64, 0), "b": pl.Array(pl.Int64, 0)},
    )
    actual = df.select(
        columns_equal(pl.col("a"), pl.col("b"), df.schema["a"], df.schema["b"])
    ).to_series()
    assert actual.all()


@pytest.mark.parametrize(
    "input_data, ignore_spaces, ignore_case, expected",
    [  # Categorical datatype should just passthough
        (
            pl.Series(["  cat  ", "dog", "  mouse  ", None], dtype=pl.Categorical),
            True,
            True,
            pl.Series(["  cat  ", "dog", "  mouse  ", None], dtype=pl.Categorical),
        ),
        # mixed types
        (
            pl.Series(["  hello  ", 1, 2.5, None], strict=False),
            True,
            True,
            pl.Series(["HELLO", 1, 2.5, None], strict=False),
        ),
        # test case for integers
        (pl.Series([1, 2, 3, 4]), True, True, pl.Series([1, 2, 3, 4])),
        (pl.Series([1, 2, 3, 4]), True, False, pl.Series([1, 2, 3, 4])),
        (pl.Series([1, 2, 3, 4]), False, True, pl.Series([1, 2, 3, 4])),
        (pl.Series([1, 2, 3, 4]), False, False, pl.Series([1, 2, 3, 4])),
        # test case for floats
        (pl.Series([1.1, 2.2, 3.3, 4.4]), True, True, pl.Series([1.1, 2.2, 3.3, 4.4])),
        (pl.Series([1.1, 2.2, 3.3, 4.4]), True, False, pl.Series([1.1, 2.2, 3.3, 4.4])),
        (pl.Series([1.1, 2.2, 3.3, 4.4]), False, True, pl.Series([1.1, 2.2, 3.3, 4.4])),
        (
            pl.Series([1.1, 2.2, 3.3, 4.4]),
            False,
            False,
            pl.Series([1.1, 2.2, 3.3, 4.4]),
        ),
        # list of strings should just passthrough
        (
            pl.Series([["  hello  ", "WORLD", "  Foo  ", None]]),
            True,
            True,
            pl.Series([["  hello  ", "WORLD", "  Foo  ", None]]),
        ),
        # array of strings should just passthrough
        (
            pl.Series([["  hello  ", "WORLD", "  Foo  ", None]]),
            True,
            True,
            pl.Series([["  hello  ", "WORLD", "  Foo  ", None]]),
        ),
        # strings
        (
            pl.Series(["  hello  ", "WORLD", "  Foo  ", None]),
            True,
            True,
            pl.Series(["HELLO", "WORLD", "FOO", None]),
        ),
        (
            pl.Series(["  hello  ", "WORLD", "  Foo  ", None]),
            True,
            False,
            pl.Series(["hello", "WORLD", "Foo", None]),
        ),
        (
            pl.Series(["  hello  ", "WORLD", "  Foo  ", None]),
            False,
            True,
            pl.Series(["  HELLO  ", "WORLD", "  FOO  ", None]),
        ),
        (
            pl.Series(["  hello  ", "WORLD", "  Foo  ", None]),
            False,
            False,
            pl.Series(["  hello  ", "WORLD", "  Foo  ", None]),
        ),
        # emoji
        (
            pl.Series(["👋", "🌍", "🍕", None]),
            True,
            True,
            pl.Series(["👋", "🌍", "🍕", None]),
        ),
        (
            pl.Series(["  👋  ", "🌍", "  🍕  ", None]),
            False,
            True,
            pl.Series(["  👋  ", "🌍", "  🍕  ", None]),
        ),
    ],
)
def test_normalize_string_column(input_data, ignore_spaces, ignore_case, expected):
    df = pl.DataFrame({"col": input_data})
    result = df.select(
        polars_normalize_string_column(
            pl.col("col"),
            df.schema["col"],
            ignore_spaces=ignore_spaces,
            ignore_case=ignore_case,
        )
    ).to_series()
    assert_series_equal(result, expected, check_names=False)


def test_custom_template_usage():
    """Test using a custom template with template_path parameter."""
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PolarsCompare(df1, df2, ["a"])

    # Create a simple test template
    with tempfile.NamedTemporaryFile(suffix=".j2", delete=False, mode="w") as tmp:
        tmp.write("Custom Template\n")
        tmp.write(
            "Columns: {{ mismatch_stats.stats|map(attribute='column')|join(', ') if mismatch_stats.has_mismatches else '' }}\n"
        )
        tmp.write(
            "Matches: "
            "{% if mismatch_stats.has_mismatches %}"
            "{% for col in mismatch_stats.stats %}"
            "{% if col.unequal_cnt > 0 %}False{% else %}True{% endif %}"
            "{% endfor %}"
            "{% else %}All match{% endif %}"
        )
        template_path = tmp.name

    try:
        # Test with custom template
        result = compare.report(template_path=template_path)
        assert "Custom Template" in result
        # Should list the column with mismatches (b)
        assert "b" in result
        # Should show False for column b (has mismatches)
        assert "False" in result
    finally:
        # Clean up the temporary file
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_template_without_extension():
    """Test that template files without .j2 extension still work."""
    df1 = pl.DataFrame([{"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}])
    compare = PolarsCompare(df1, df2, ["a"])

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
    df1 = pl.DataFrame([{"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}])
    compare = PolarsCompare(df1, df2, ["a"])

    with pytest.raises(FileNotFoundError):
        compare.report(template_path="/nonexistent/path/template.j2")


def test_template_context_variables():
    """Test that all expected context variables are available in the template."""
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PolarsCompare(df1, df2, ["a"])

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
            "Columns: {{ mismatch_stats.stats|map(attribute='column')|join(', ') if mismatch_stats.has_mismatches else '' }}"
        )
        template_path = tmp.name

    try:
        result = compare.report(template_path=template_path)
        assert "All required variables present" in result
        # Should list the column with mismatches (b)
        assert "b" in result
    finally:
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_html_report_generation():
    """Test that HTML report is properly generated and saved."""
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])
    compare = PolarsCompare(df1, df2, ["a"])

    # Create a temporary directory for the test
    with tempfile.TemporaryDirectory() as temp_dir:
        html_file = os.path.join(temp_dir, "test_report.html")

        # Generate the report
        result = compare.report(html_file=html_file)

        # Check that the file was created
        assert os.path.exists(html_file)

        # Check that the file has content
        with open(html_file, encoding="utf-8") as f:
            content = f.read()
            assert len(content) > 0
            # Should contain some HTML tags
            assert "<html" in content.lower()
            assert "</html>" in content.lower()

        # The result should be the same as the rendered HTML content
        assert isinstance(result, str)
        assert len(result) > 0


def test_per_column_tolerances() -> None:
    """Test comparison with per-column tolerances."""
    df1 = pl.DataFrame(
        {"id": [1, 2, 3], "col1": [1.0, 2.0, 3.0], "col2": [1.0, 2.0, 3.0]}
    )
    df2 = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "col1": [1.1, 2.2, 3.3],  # Larger differences
            "col2": [1.01, 2.01, 3.01],  # Smaller differences
        }
    )

    compare = PolarsCompare(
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
    df1 = pl.DataFrame({"id": [1, 2], "col1": [1.0, 2.0], "col2": [1.0, 2.0]})
    df2 = pl.DataFrame({"id": [1, 2], "col1": [1.1, 2.1], "col2": [1.1, 2.1]})

    compare = PolarsCompare(
        df1, df2, join_columns=["id"], abs_tol={"col1": 0.05, "default": 0.2}
    )

    col1_stats = next(stat for stat in compare.column_stats if stat["column"] == "col1")
    col2_stats = next(stat for stat in compare.column_stats if stat["column"] == "col2")
    assert col1_stats["unequal_cnt"] > 0  # col1 should not match (tolerance 0.05)
    assert col2_stats["unequal_cnt"] == 0  # col2 should match (default tolerance 0.2)
    assert compare._rel_tol_dict == {"default": 0.0}


def test_mixed_tolerances() -> None:
    """Test mixing absolute and relative tolerances."""
    df1 = pl.DataFrame(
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
    df2 = pl.DataFrame(
        {"id": [1, 2], "small_vals": [1.1, 2.1], "large_vals": [1001.0, 2002.0]}
    )

    compare = PolarsCompare(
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


def test_custom_comparator_polars():
    """Test that a custom comparator can be passed and used with Polars."""

    class StringLengthComparator(BaseComparator):
        """A custom comparator that matches strings based on length."""

        def compare(self, col1, col2, dtype1, dtype2, **kwargs):
            string_types = {"String", "Utf8"}
            if (
                str(dtype1.base_type()) in string_types
                and str(dtype2.base_type()) in string_types
            ):
                return col1.str.len_chars() == col2.str.len_chars()
            return None

    df1 = pl.DataFrame([{"id": 1, "value": "apple"}])
    df2 = pl.DataFrame([{"id": 1, "value": "grape"}])

    # With custom comparator, it should match because 'apple' and 'grape' have the same length
    compare_custom = PolarsCompare(
        df1, df2, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert compare_custom.matches()

    # Without custom comparator, it should not match
    compare_default = PolarsCompare(df1, df2, join_columns=["id"])
    assert not compare_default.matches()

    # Test case where custom comparator does not apply (returns None)
    # and default comparison should be used.
    df3 = pl.DataFrame([{"id": 1, "value": 10}])
    df4 = pl.DataFrame([{"id": 1, "value": 20}])

    # With custom comparator, but it won't apply to integer 'value' column
    # so default comparison for integers should kick in, resulting in a mismatch.
    compare_custom_fallback = PolarsCompare(
        df3, df4, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert not compare_custom_fallback.matches()

    # Test case where custom comparator does not apply (returns None)
    # and default comparison should be used.
    df5 = pl.DataFrame([{"id": 1, "value": 10}])
    df6 = pl.DataFrame([{"id": 1, "value": 10}])

    # With custom comparator, but it won't apply to integer 'value' column
    # so default comparison for integers should kick in, resulting in a match.
    compare_custom_fallback = PolarsCompare(
        df5, df6, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert compare_custom_fallback.matches()

    # Ensure the StringLengthComparator is actually used for string columns
    df7 = pl.DataFrame([{"id": 1, "value": "test"}])
    df8 = pl.DataFrame([{"id": 1, "value": "abcd"}])

    compare_string_custom = PolarsCompare(
        df7, df8, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert compare_string_custom.matches()

    compare_string_default = PolarsCompare(df7, df8, join_columns=["id"])
    assert not compare_string_default.matches()

    # StringLengthComparator mismatch case
    df9 = pl.DataFrame([{"id": 1, "value": "test"}])
    df10 = pl.DataFrame([{"id": 1, "value": "abcde"}])

    compare_string_custom_mismatch = PolarsCompare(
        df9, df10, join_columns=["id"], custom_comparators=[StringLengthComparator()]
    )
    assert not compare_string_custom_mismatch.matches()


def test_failed_column_falls_back_to_string_compare(caplog):
    class StrictIntCastComparator(BaseComparator):
        """Claims string columns with an expression that raises on non-integers."""

        def compare(self, col1, col2, dtype1, dtype2, **kwargs):
            if dtype1 == pl.String and dtype2 == pl.String:
                return col1.cast(pl.Int64, strict=True).eq_missing(
                    col2.cast(pl.Int64, strict=True)
                )
            return None

    caplog.set_level(logging.WARNING, logger="datacompy.polars")
    df1 = pl.DataFrame({"id": [1, 2, 3], "s": ["1", "abc", None], "n": [1, 2, 3]})
    df2 = pl.DataFrame({"id": [1, 2, 3], "s": ["1", "abd", None], "n": [1, 2, 4]})

    PolarsCompare(df1, df2, join_columns="id")
    assert "per-column comparison" not in caplog.text

    compare = PolarsCompare(
        df1, df2, join_columns="id", custom_comparators=[StrictIntCastComparator()]
    )

    rows = compare.intersect_rows.sort("id")
    assert rows["s_match"].to_list() == [True, False, True]
    assert rows["n_match"].to_list() == [True, True, False]
    stats = {stat["column"]: stat for stat in compare.column_stats}
    assert stats["s"]["match_cnt"] == 2
    assert stats["n"]["match_cnt"] == 2
    assert stats["n"]["max_diff"] == 1
    assert compare.count_matching_rows() == 1
    assert "falling back to slower per-column comparison" in caplog.text
    assert "Column comparison failed for (s_df1, s_df2)" in caplog.text
    assert "(n_df1, n_df2)" not in caplog.text


@pytest.mark.parametrize(
    ("strings", "other", "expected"),
    [
        (
            ["abc", "def", None],
            pl.Series([date(2020, 1, 1), date(2020, 1, 2), None]),
            [False, False, True],
        ),
        (
            ["2020-01-01T00:00:00+00:00", None],
            pl.Series([datetime(2020, 1, 1), None]),
            [False, True],
        ),
    ],
)
def test_unparseable_strings_vs_temporal_column_do_not_raise(strings, other, expected):
    ids = list(range(len(strings)))
    df1 = pl.DataFrame({"id": ids, "v": strings})
    df2 = pl.DataFrame({"id": ids, "v": other})

    compare = PolarsCompare(df1, df2, join_columns="id")

    assert compare.intersect_rows.sort("id")["v_match"].to_list() == expected


def test_null_vs_nan_float_columns_match():
    df1 = pl.DataFrame({"id": [1, 2, 3], "v": [1.0, None, 3.0]})
    df2 = pl.DataFrame({"id": [1, 2, 3], "v": [1.0, float("nan"), 3.0]})

    compare = PolarsCompare(df1, df2, join_columns="id")

    assert compare.matches()
    assert compare.intersect_rows["v_match"].to_list() == [True, True, True]


def test_strings_vs_tz_aware_datetime_column():
    df1 = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "v": [
                "2020-01-01T00:00:00+00:00",
                "2020-01-01T00:00:00-05:00",
                "abc",
                None,
            ],
        }
    )
    df2 = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "v": pl.Series(
                [
                    datetime(2020, 1, 1),
                    datetime(2020, 1, 1, 5),
                    datetime(2020, 1, 1),
                    None,
                ]
            ).dt.replace_time_zone("UTC"),
        }
    )

    compare = PolarsCompare(df1, df2, join_columns="id")

    actual = compare.intersect_rows.sort("id")["v_match"].to_list()
    assert actual == [True, True, False, True]


def test_high_precision_decimals_compared_exactly():
    schema = {"id": pl.Int64, "v": pl.Decimal(38, 20)}
    df1 = pl.DataFrame(
        {"id": [1, 2], "v": [Decimal("1.00000000000000000001"), Decimal("2")]},
        schema=schema,
    )
    df2 = pl.DataFrame(
        {"id": [1, 2], "v": [Decimal("1.00000000000000000002"), Decimal("2")]},
        schema=schema,
    )

    compare = PolarsCompare(df1, df2, join_columns="id")

    assert not compare.matches()
    assert compare.intersect_rows.sort("id")["v_match"].to_list() == [False, True]


def test_columns_equal_logging_with_undetermined_output_name(caplog):
    caplog.set_level(logging.INFO, logger="datacompy.polars")
    df = pl.DataFrame({"a": [1, 2]})

    expr = columns_equal(pl.all(), pl.all(), pl.Int64, pl.Int64)

    assert df.select(expr).to_series().to_list() == [True, True]
    assert "Using comparator: PolarsNumericComparator" in caplog.text


def test_columns_equal_without_matching_comparator_is_null_safe():
    df = pl.DataFrame({"flag": [True, None], "day": [date(2020, 1, 1), None]})

    expr = columns_equal(
        pl.col("flag"), pl.col("day"), df.schema["flag"], df.schema["day"]
    )

    assert df.select(expr).to_series().to_list() == [False, True]


def test_array_comparator_polars():
    """Test that the PolarsCompare can handle array columns."""
    # all equal
    df1 = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.Array(pl.Int64, 2)},
    )
    df2 = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.Array(pl.Int64, 2)},
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()

    # some mismatch (different order)
    df2_order = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [4, 3], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.Array(pl.Int64, 2)},
    )
    compare_order = PolarsCompare(df1, df2_order, join_columns=["id"])
    assert not compare_order.matches()
    list_col_stats = next(
        stat for stat in compare_order.column_stats if stat["column"] == "list_col"
    )
    assert list_col_stats["unequal_cnt"] == 1
    assert list_col_stats["match_cnt"] == 2

    # with nulls matching
    df1_null = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], None, [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.Array(pl.Int64, 2)},
    )
    df2_null = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], None, [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.Array(pl.Int64, 2)},
    )
    compare_null = PolarsCompare(df1_null, df2_null, join_columns=["id"])
    assert compare_null.matches()

    # with nulls mismatching
    df2_null_mismatch = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.Array(pl.Int64, 2)},
    )
    compare_null_mismatch = PolarsCompare(
        df1_null, df2_null_mismatch, join_columns=["id"]
    )
    assert not compare_null_mismatch.matches()
    list_col_stats = next(
        stat
        for stat in compare_null_mismatch.column_stats
        if stat["column"] == "list_col"
    )
    assert list_col_stats["unequal_cnt"] == 1
    assert list_col_stats["match_cnt"] == 2


def test_list_comparator_polars():
    """Test that the PolarsCompare can handle list columns."""
    # all equal
    df1 = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    df2 = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()

    # some mismatch (different order)
    df2_order = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [4, 3], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    compare_order = PolarsCompare(df1, df2_order, join_columns=["id"])
    assert not compare_order.matches()
    list_col_stats = next(
        stat for stat in compare_order.column_stats if stat["column"] == "list_col"
    )
    assert list_col_stats["unequal_cnt"] == 1
    assert list_col_stats["match_cnt"] == 2

    # some mismatch (different shapes)
    df2_shape = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4, 5], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    compare_shape = PolarsCompare(df1, df2_shape, join_columns=["id"])
    assert not compare_shape.matches()
    list_col_stats = next(
        stat for stat in compare_shape.column_stats if stat["column"] == "list_col"
    )
    assert list_col_stats["unequal_cnt"] == 1
    assert list_col_stats["match_cnt"] == 2

    # with nulls matching
    df1_null = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], None, [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    df2_null = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], None, [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    compare_null = PolarsCompare(df1_null, df2_null, join_columns=["id"])
    assert compare_null.matches()

    # with nulls mismatching
    df2_null_mismatch = pl.DataFrame(
        {"id": [1, 2, 3], "list_col": [[1, 2], [3, 4], [5, 6]]},
        schema={"id": pl.Int64, "list_col": pl.List(pl.Int64)},
    )
    compare_null_mismatch = PolarsCompare(
        df1_null, df2_null_mismatch, join_columns=["id"]
    )
    assert not compare_null_mismatch.matches()
    list_col_stats = next(
        stat
        for stat in compare_null_mismatch.column_stats
        if stat["column"] == "list_col"
    )
    assert list_col_stats["unequal_cnt"] == 1
    assert list_col_stats["match_cnt"] == 2


def test_columns_with_mismatches_single_column():
    """Test columns_with_mismatches with a single mismatched column."""
    df1 = pl.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    df2 = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 31, 35],  # age differs for id=2
        }
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == ["age"]


def test_columns_with_mismatches_multiple_columns():
    """Test columns_with_mismatches with multiple mismatched columns."""
    df1 = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
            "city": ["NYC", "LA", "Chicago"],
        }
    )
    df2 = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 31, 35],  # age differs for id=2
            "city": ["NYC", "LA", "Boston"],  # city differs for id=3
        }
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert sorted(result) == ["age", "city"]


def test_columns_with_mismatches_no_mismatches():
    """Test columns_with_mismatches when all columns match."""
    df1 = pl.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    df2 = pl.DataFrame(
        {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]}
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == []


def test_columns_with_mismatches_excludes_join_columns():
    """Test that join columns are excluded from the result."""
    df1 = pl.DataFrame({"id": [1, 2, 3], "value": ["a", "b", "c"]})
    df2 = pl.DataFrame(
        {
            "id": [1, 2, 4],  # id=3 missing, id=4 added
            "value": ["a", "b", "d"],
        }
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    # 'id' should not be in the result even though there are row mismatches
    assert "id" not in result
    # Result should be empty because 'value' matches for the intersecting rows
    assert result == []


def test_columns_with_mismatches_with_nulls():
    """Test columns_with_mismatches with null values."""
    df1 = pl.DataFrame({"id": [1, 2, 3], "value": ["a", None, "c"]}, strict=False)
    df2 = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "value": ["a", "b", "c"],  # null differs to 'b' for id=2
        },
        strict=False,
    )
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == ["value"]


def test_columns_with_mismatches_multiple_join_columns():
    """Test columns_with_mismatches with multiple join columns."""
    df1 = pl.DataFrame(
        {
            "id1": [1, 1, 2, 2],
            "id2": ["a", "b", "a", "b"],
            "value1": [10, 20, 30, 40],
            "value2": [100, 200, 300, 400],
        }
    )
    df2 = pl.DataFrame(
        {
            "id1": [1, 1, 2, 2],
            "id2": ["a", "b", "a", "b"],
            "value1": [10, 25, 30, 40],  # value1 differs for (1, 'b')
            "value2": [100, 200, 305, 400],  # value2 differs for (2, 'a')
        }
    )
    compare = PolarsCompare(df1, df2, join_columns=["id1", "id2"])
    result = compare.columns_with_mismatches()
    assert "id1" not in result
    assert "id2" not in result
    assert sorted(result) == ["value1", "value2"]


def test_sensitive_columns_hide():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == "*******"
    assert compare.intersect_rows[0, "b_df2"] == "*******"
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_masks_max_diff():
    # Issue #565: max_diff/null_diff are derived from raw values and must not
    # leak through the report for a hidden column.
    df1 = pl.DataFrame({"id": [1, 2], "salary": [50000, 60000]})
    df2 = pl.DataFrame({"id": [1, 2], "salary": [79000, 60000]})
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    compare.hide_sensitive_columns(["salary"])

    stat = next(s for s in compare.column_stats if s["column"] == "salary")
    assert stat["max_diff"] is None
    assert stat["null_diff"] is None

    report = compare.report()
    assert "29000" not in report
    assert "*******" in report


def test_sensitive_columns_reveal_restores_max_diff():
    df1 = pl.DataFrame({"id": [1, 2], "salary": [50000, 60000]})
    df2 = pl.DataFrame({"id": [1, 2], "salary": [79000, 60000]})
    compare = PolarsCompare(df1, df2, join_columns=["id"])
    compare.hide_sensitive_columns(["salary"])
    compare.reveal_sensitive_columns()

    stat = next(s for s in compare.column_stats if s["column"] == "salary")
    assert stat["max_diff"] == pytest.approx(29000.0)
    assert stat["null_diff"] == 0
    assert "29000.0000" in compare.report()


def test_sensitive_columns_hide_hide():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])

    with pytest.raises(
        ValueError,
        match=re.escape(
            "sensitive columns are already hidden, call reveal_sensitive_columns() first"
        ),
    ):
        compare.hide_sensitive_columns(["c"])


def test_sensitive_columns_hide_reveal():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])
    compare.reveal_sensitive_columns()

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == 2
    assert compare.intersect_rows[0, "b_df2"] == 2
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_hide():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])
    compare.reveal_sensitive_columns()
    compare.hide_sensitive_columns(["b"])

    assert compare.df1[0, "b"] == 2
    assert compare.df2[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == "*******"
    assert compare.intersect_rows[0, "b_df2"] == "*******"
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_cast_lower():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["B"])

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == "*******"
    assert compare.intersect_rows[0, "b_df2"] == "*******"
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_no_cast_lower():
    df1 = pl.DataFrame([{"a": 1, "b": 2, "B": 1}, {"a": 3, "b": 1, "B": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2, "B": 2}, {"a": 2, "b": 0, "B": 0}])
    compare = PolarsCompare(
        df1,
        df2,
        join_columns=["a"],
        cast_column_names_lower=False,
    )
    compare.hide_sensitive_columns(["B"])

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 1
    assert compare.df1[0, "B"] == 1
    assert compare.df1[1, "B"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 3
    assert compare.df1_unq_rows[0, "B"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "B"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == 2
    assert compare.intersect_rows[0, "b_df2"] == 2
    assert compare.intersect_rows[0, "B_df1"] == "*******"
    assert compare.intersect_rows[0, "B_df2"] == "*******"
    assert not compare.intersect_rows[0, "B_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_join_columns():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["a"])

    assert compare.df1[0, "a"] == 1
    assert compare.df1[1, "a"] == 1
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == "*******"
    assert len(compare.sample_mismatch("a")) == 2
    assert compare.sample_mismatch("a")[0, "a"] == "*******"
    assert compare.sample_mismatch("a")[1, "a"] == "*******"
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_join_columns():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["a"])
    compare.reveal_sensitive_columns()

    assert compare.df1[0, "a"] == 1
    assert compare.df1[1, "a"] == 1
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert len(compare.sample_mismatch("a")) == 2
    assert compare.sample_mismatch("a").sort("a")[0, "a"] == 1
    assert compare.sample_mismatch("a").sort("a")[1, "a"] == 2
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_missing():
    df1 = pl.DataFrame([{"a": 1, "b": "bruh", "c": 3}, {"a": 3, "b": "67", "c": 6}])
    df2 = pl.DataFrame([{"a": 1, "b": "hello", "d": 4}, {"a": 2, "b": "yo", "d": 7}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b", "c"])

    assert compare.df1[0, "b"] == "bruh"
    assert compare.df1[1, "b"] == "67"
    assert compare.df1[0, "c"] == 3
    assert compare.df1[1, "c"] == 6
    assert compare.df2[0, "d"] == 4
    assert compare.df2[1, "d"] == 7
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 3
    assert compare.df1_unq_rows[0, "b"] == "*******"
    assert compare.df1_unq_rows[0, "c"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == "*******"
    assert compare.df2_unq_rows[0, "d"] == 7
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "b_df1"] == "*******"
    assert compare.intersect_rows[0, "b_df2"] == "*******"
    assert compare.intersect_rows[0, "c_df1"] == "*******"
    assert compare.intersect_rows[0, "d_df2"] == 4
    assert "c" not in compare.intersect_rows.columns
    assert "d" not in compare.intersect_rows.columns
    assert not compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_unused(caplog):
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    with caplog.at_level(logging.WARNING):
        compare.hide_sensitive_columns(["c"])
        assert (
            "sensitive columns not found in either df1 or df2 will be ignored: ['c']"
            in caplog.text
        )

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == 2
    assert compare.intersect_rows[0, "b_df2"] == 2
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_empty():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns([])

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == 2
    assert compare.intersect_rows[0, "b_df2"] == 2
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_empty():
    df1 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns([])
    compare.reveal_sensitive_columns()

    assert compare.df1[0, "b"] == 2
    assert compare.df1[1, "b"] == 0
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "a"] == 1
    assert compare.df1_unq_rows[0, "b"] == 0
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "a"] == 2
    assert compare.df2_unq_rows[0, "b"] == 0
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "a"] == 1
    assert compare.intersect_rows[0, "b_df1"] == 2
    assert compare.intersect_rows[0, "b_df2"] == 2
    assert compare.intersect_rows[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_setter():
    df1 = pl.DataFrame([{"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}])
    compare = PolarsCompare(df1, df2, join_columns=["a"])

    # Valid setter call
    compare._set_and_validate_sensitive_columns(["b"])
    assert compare.sensitive_columns == ["b"]

    # Invalid setter call - not a list of strings
    with pytest.raises(TypeError, match="sensitive_columns must be a list of strings"):
        compare._set_and_validate_sensitive_columns([1, 2, 3])


def test_sensitive_columns_duplicates():
    df1 = pl.DataFrame([{"a": 1, "b": 2}])
    df2 = pl.DataFrame([{"a": 1, "b": 2}])

    compare = PolarsCompare(df1, df2, join_columns=["a"])
    # Duplicate columns should raise ValueError during hide_sensitive_columns()
    with pytest.raises(ValueError, match=r"duplicate columns: {'b'}"):
        compare.hide_sensitive_columns(["b", "b"])


def test_sensitive_columns_numeric_types():
    """Verify that hiding works for different numeric types without LossySetitemError."""
    df1 = pl.DataFrame({"a": [1, 2], "b": [10, 20], "c": [1.1, 2.2]})
    df2 = pl.DataFrame({"a": [1, 2], "b": [10, 20], "c": [1.1, 2.2]})

    compare = PolarsCompare(df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b", "c"])

    assert not isinstance(compare.df1[0, "b"], str)
    assert not isinstance(compare.df1[0, "c"], str)
    assert len(compare.df1_unq_rows) == 0
    assert compare.intersect_rows[0, "b_df1"] == "*******"
    assert compare.intersect_rows[0, "b_df2"] == "*******"
    assert compare.intersect_rows[0, "c_df1"] == "*******"
    assert compare.intersect_rows[0, "c_df2"] == "*******"


def test_sensitive_columns_numeric_types_with_tolerance():
    """Verify that hiding works for different numeric types with tolerance."""
    df1 = pl.DataFrame({"a": [1, 2], "b": [10, 20], "c": [1.1, 2.1]})
    df2 = pl.DataFrame({"a": [1, 3], "b": [10, 21], "c": [1.2, 2.1]})

    compare = PolarsCompare(df1, df2, join_columns=["a"], abs_tol=0.1)
    compare.hide_sensitive_columns(["b", "c"])

    assert not isinstance(compare.df1[0, "b"], str)
    assert not isinstance(compare.df1[0, "c"], str)
    assert len(compare.df1_unq_rows) == 1
    assert compare.df1_unq_rows[0, "b"] == "*******"
    assert compare.df1_unq_rows[0, "c"] == "*******"
    assert len(compare.df2_unq_rows) == 1
    assert compare.df2_unq_rows[0, "b"] == "*******"
    assert compare.df2_unq_rows[0, "c"] == "*******"
    assert len(compare.intersect_rows) == 1
    assert compare.intersect_rows[0, "b_df1"] == "*******"
    assert compare.intersect_rows[0, "b_df2"] == "*******"
    assert compare.intersect_rows[0, "b_match"]
    assert compare.intersect_rows[0, "c_df1"] == "*******"
    assert compare.intersect_rows[0, "c_df2"] == "*******"
    assert compare.intersect_rows[0, "c_match"]


@pytest.mark.parametrize(
    ("df1", "df2", "join_columns"),
    [
        # a column only in df1 whose name ends in "_match"
        (
            pl.DataFrame({"id": [1, 2], "amt": [1, 2], "is_match": [True, False]}),
            pl.DataFrame({"id": [1, 2], "amt": [1, 3]}),
            ["id"],
        ),
        # a column only in df2 whose name ends in "_match"
        (
            pl.DataFrame({"id": [1, 2], "amt": [1, 2]}),
            pl.DataFrame({"id": [1, 2], "amt": [1, 3], "is_match": [True, False]}),
            ["id"],
        ),
        # a join column whose name ends in "_match"
        (
            pl.DataFrame({"id_match": [1, 2], "amt": [1, 2]}),
            pl.DataFrame({"id_match": [1, 2], "amt": [1, 3]}),
            ["id_match"],
        ),
    ],
)
@pytest.mark.parametrize("ignore_matching_cols", [False, True])
def test_all_mismatch_column_name_ending_in_match(
    df1, df2, join_columns, ignore_matching_cols
):
    compare = PolarsCompare(df1, df2, join_columns)

    output = compare.all_mismatch(ignore_matching_cols=ignore_matching_cols)

    assert output.columns == [*join_columns, "amt_df1", "amt_df2"]
    assert output[join_columns[0]].to_list() == [2]
    assert output["amt_df1"].to_list() == [2]
    assert output["amt_df2"].to_list() == [3]


def test_symmetric_tolerance():
    df1 = pl.DataFrame({"id": [1, 2], "value": [100.0, 1.0]})
    df2 = pl.DataFrame({"id": [1, 2], "value": [101.005, 1.0]})

    # By default the relative tolerance is scaled by df2's values, so swapping
    # the dataframes changes the result.
    assert PolarsCompare(df1, df2, join_columns="id", rel_tol=0.01).matches()
    assert not PolarsCompare(df2, df1, join_columns="id", rel_tol=0.01).matches()

    for left, right in [(df1, df2), (df2, df1)]:
        compare = PolarsCompare(
            left, right, join_columns="id", rel_tol=0.01, symmetric_tolerance=True
        )
        assert compare.matches()
        assert compare.all_mismatch().is_empty()

    # the symmetric rule takes the larger tolerance instead of adding them, so
    # with both set it can be stricter than the default
    df3 = pl.DataFrame({"id": [1], "value": [1.0]})
    df4 = pl.DataFrame({"id": [1], "value": [1.015]})
    tolerances = {"join_columns": "id", "abs_tol": 0.01, "rel_tol": 0.01}
    assert PolarsCompare(df3, df4, **tolerances).matches()
    compare = PolarsCompare(df3, df4, symmetric_tolerance=True, **tolerances)
    assert not compare.matches()
    assert compare.all_mismatch().height == 1


def test_numeric_comparator_subclass_without_symmetric():
    # custom comparators written against the old compare() signature must keep
    # working when symmetric_tolerance is left off
    from datacompy.comparator.numeric import PolarsNumericComparator

    class OldSignatureComparator(PolarsNumericComparator):
        def compare(self, col1, col2, dtype1, dtype2, rtol=1e-5, atol=1e-8):
            return super().compare(col1, col2, dtype1, dtype2, rtol=rtol, atol=atol)

    df = pl.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.5]})
    expr = columns_equal(
        pl.col("a"),
        pl.col("b"),
        df.schema["a"],
        df.schema["b"],
        comparators=[OldSignatureComparator()],
    )
    assert df.select(expr).to_series().to_list() == [True, False]


def test_sample_mismatches_for_report_matches_sample_mismatch():
    df1 = pl.DataFrame(
        {"id": [1, 2, 3, 4], "a": [1.0, 2.0, 3.0, 4.0], "b": ["w", "x", "y", "z"]}
    )
    df2 = pl.DataFrame(
        {"id": [1, 2, 3, 4], "a": [1.0, 9.0, 3.0, 9.0], "b": ["w", "x", "q", "z"]}
    )
    compare = PolarsCompare(
        df1, df2, join_columns="id", df1_name="left", df2_name="right"
    )
    batched = compare._sample_mismatches_for_report(sample_count=10)
    expected = [
        compare.sample_mismatch(col, sample_count=10, for_display=True)
        for col in ["a", "b"]
    ]
    for got, want in zip(batched, expected, strict=True):
        assert_frame_equal(got.sort("id"), want.sort("id"))


def test_arrow_table_inputs_match_polars_inputs():
    pa = pytest.importorskip("pyarrow")
    df1 = pl.DataFrame({"id": [1, 2, 3], "score": [0.10, 0.20, 0.30]})
    df2 = pl.DataFrame({"id": [1, 2, 4], "score": [0.10, 0.25, 0.40]})
    from_polars = PolarsCompare(df1, df2, "id", abs_tol=0.01)
    from_arrow = PolarsCompare(df1.to_arrow(), df2.to_arrow(), "id", abs_tol=0.01)
    assert isinstance(from_arrow.df1, pl.DataFrame)
    assert isinstance(from_arrow.df2, pl.DataFrame)
    assert isinstance(df1.to_arrow(), pa.Table)
    assert from_arrow.matches() == from_polars.matches()
    assert from_arrow.count_matching_rows() == from_polars.count_matching_rows()
    assert_frame_equal(from_arrow.df1_unq_rows, from_polars.df1_unq_rows)
    assert_frame_equal(from_arrow.df2_unq_rows, from_polars.df2_unq_rows)
    assert_frame_equal(from_arrow.intersect_rows, from_polars.intersect_rows)


def test_mixed_polars_and_arrow_inputs():
    pytest.importorskip("pyarrow")
    df1 = pl.DataFrame({"id": [1, 2], "decision": ["approve", "decline"]})
    df2 = pl.DataFrame({"id": [1, 2], "decision": ["approve", "decline"]})
    assert PolarsCompare(df1, df2.to_arrow(), "id").matches()
    assert PolarsCompare(df1.to_arrow(), df2, "id").matches()


def test_arrow_record_batch_and_reader_inputs():
    pa = pytest.importorskip("pyarrow")
    table = pa.table({"ID": [1, 2], "Value": ["a", "b"]})
    batch = table.to_batches()[0]
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches())
    compare = PolarsCompare(batch, reader, "id")
    assert compare.matches()
    # column names are still lower-cased after conversion
    assert compare.df1.columns == ["id", "value"]
    assert compare.df2.columns == ["id", "value"]


def test_duckdb_arrow_result_input():
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    con = duckdb.connect()
    left = con.sql("select * from (values (1, 0.5), (2, 0.7)) t(id, score)").arrow()
    right = pl.DataFrame({"id": [1, 2], "score": [0.5, 0.7]})
    assert PolarsCompare(left, right, "id").matches()


def test_non_dataframe_input_still_raises():
    with raises(TypeError, match="df1 must be a Polars DataFrame or a PyArrow Table"):
        PolarsCompare({"id": [1]}, pl.DataFrame({"id": [1]}), "id")
