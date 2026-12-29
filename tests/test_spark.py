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

import logging
import os
import re
import tempfile
import uuid
from datetime import date, datetime
from decimal import Decimal
from io import StringIO
from unittest import mock

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from datacompy.comparator.base import BaseComparator
from datacompy.comparator.string import PYSPARK_STRING_TYPE
from datacompy.comparator.utility import (
    get_spark_column_dtypes,
    is_spark_connect_object,
)
from datacompy.spark import (
    SparkSQLCompare,
    _generate_id_within_group,
    calculate_max_diff,
    calculate_null_diff,
    columns_equal,
    temp_column_name,
)
from pandas.testing import assert_frame_equal, assert_series_equal
from pyspark.sql.functions import col, length, lit, when
from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)
from pytest import raises


def test_numeric_columns_equal_abs(spark_session):
    data = """a|b|expected
1|1|True
2|2.1|True
3|4|False
4|NULL|False
NULL|4|False
NULL|NULL|True"""

    df = spark_session.createDataFrame(pd.read_csv(StringIO(data), sep="|"))
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", abs_tol=0.2)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_numeric_columns_equal_rel(spark_session):
    data = """a|b|expected
1|1|True
2|2.1|True
3|4|False
4|NULL|False
NULL|4|False
NULL|NULL|True"""
    df = spark_session.createDataFrame(pd.read_csv(StringIO(data), sep="|"))
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", rel_tol=0.2)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_string_columns_equal(spark_session):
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
    df = spark_session.createDataFrame(pd.read_csv(StringIO(data), sep="|"))
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", rel_tol=0.2)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_string_columns_equal_with_ignore_spaces(spark_session):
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
    df = spark_session.createDataFrame(pd.read_csv(StringIO(data), sep="|"))
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", rel_tol=0.2, ignore_spaces=True)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_string_columns_equal_with_ignore_spaces_and_case(spark_session):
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
    df = spark_session.createDataFrame(pd.read_csv(StringIO(data), sep="|"))
    actual_out = df.withColumn(
        "actual",
        columns_equal(df, "a", "b", rel_tol=0.2, ignore_spaces=True, ignore_case=True),
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_date_columns_equal(spark_session):
    # Define schema for string comparison
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", StringType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data for string comparison
    data = [
        ("2017-01-01", "2017-01-01", True),
        ("2017-01-02", "2017-01-02", True),
        ("2017-10-01", "2017-10-10", False),
        ("2017-01-01", None, False),
        (None, "2017-01-01", False),
        (None, None, True),
    ]

    # Create DataFrame with string dates
    df = spark_session.createDataFrame(data, schema)

    # First compare as strings
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", rel_tol=0.2)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Define schema for date comparison
    date_schema = StructType(
        [
            StructField("a", DateType(), True),
            StructField("b", DateType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data with actual date objects
    date_data = [
        (datetime(2017, 1, 1), datetime(2017, 1, 1), True),
        (datetime(2017, 1, 2), datetime(2017, 1, 2), True),
        (datetime(2017, 10, 1), datetime(2017, 10, 10), False),
        (datetime(2017, 1, 1), None, False),
        (None, datetime(2017, 1, 1), False),
        (None, None, True),
    ]

    # Create DataFrame with date objects
    date_df = spark_session.createDataFrame(date_data, date_schema)

    # Compare date columns
    actual_out = date_df.withColumn(
        "actual", columns_equal(date_df, "a", "b", rel_tol=0.2)
    ).toPandas()["actual"]
    expect_out = date_df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Test reverse comparison
    actual_out_rev = date_df.withColumn(
        "actual", columns_equal(date_df, "b", "a", rel_tol=0.2)
    ).toPandas()["actual"]
    assert_series_equal(expect_out, actual_out_rev, check_names=False)

    # Define schema for date / string comparison
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", DateType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data for string comparison
    data = [
        ("2017-01-01", datetime(2017, 1, 1), True),
        ("2017-01-02", datetime(2017, 1, 2), True),
        ("2017-10-01", datetime(2017, 10, 10), False),
        ("2017-01-01", None, False),
        (None, datetime(2017, 1, 1), False),
        (None, None, True),
    ]

    # Create DataFrame with string dates
    df = spark_session.createDataFrame(data, schema)

    # First compare as strings
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", rel_tol=0.2)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_date_columns_equal_with_ignore_spaces(spark_session):
    # Define schema for string comparison
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", StringType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data with string dates including spaces
    string_data = [
        ("2017-01-01", "2017-01-01   ", True),
        ("2017-01-02  ", "2017-01-02", True),
        ("2017-10-01  ", "2017-10-10   ", False),
        ("2017-01-01", None, False),
        (None, "2017-01-01", False),
        (None, None, True),
    ]

    # Create DataFrame with string dates
    df = spark_session.createDataFrame(string_data, schema)

    # First compare as strings
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", rel_tol=0.2, ignore_spaces=True)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Define schema for date comparison
    date_schema = StructType(
        [
            StructField("a", DateType(), True),
            StructField("b", DateType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data with actual date objects
    date_data = [
        (datetime(2017, 1, 1), datetime(2017, 1, 1), True),
        (datetime(2017, 1, 2), datetime(2017, 1, 2), True),
        (datetime(2017, 10, 1), datetime(2017, 10, 10), False),
        (datetime(2017, 1, 1), None, False),
        (None, datetime(2017, 1, 1), False),
        (None, None, True),
    ]

    # Create DataFrame with date objects
    date_df = spark_session.createDataFrame(date_data, date_schema)

    # Compare date columns
    actual_out = date_df.withColumn(
        "actual", columns_equal(date_df, "a", "b", rel_tol=0.2, ignore_spaces=True)
    ).toPandas()["actual"]
    expect_out = date_df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Test reverse comparison
    actual_out_rev = date_df.withColumn(
        "actual", columns_equal(date_df, "b", "a", rel_tol=0.2, ignore_spaces=True)
    ).toPandas()["actual"]
    assert_series_equal(expect_out, actual_out_rev, check_names=False)


def test_date_columns_equal_with_ignore_spaces_and_case(spark_session):
    # Define schema for string comparison
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", StringType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data with string dates including spaces
    string_data = [
        ("2017-01-01", "2017-01-01   ", True),
        ("2017-01-02  ", "2017-01-02", True),
        ("2017-10-01  ", "2017-10-10   ", False),
        ("2017-01-01", None, False),
        (None, "2017-01-01", False),
        (None, None, True),
    ]

    # Create DataFrame with string dates
    df = spark_session.createDataFrame(string_data, schema)

    # First compare as strings
    actual_out = df.withColumn(
        "actual",
        columns_equal(df, "a", "b", rel_tol=0.2, ignore_spaces=True, ignore_case=True),
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Define schema for date comparison
    date_schema = StructType(
        [
            StructField("a", DateType(), True),
            StructField("b", DateType(), True),
            StructField("expected", BooleanType(), True),
        ]
    )

    # Create data with actual date objects
    date_data = [
        (datetime(2017, 1, 1), datetime(2017, 1, 1), True),
        (datetime(2017, 1, 2), datetime(2017, 1, 2), True),
        (datetime(2017, 10, 1), datetime(2017, 10, 10), False),
        (datetime(2017, 1, 1), None, False),
        (None, datetime(2017, 1, 1), False),
        (None, None, True),
    ]

    # Create DataFrame with date objects
    date_df = spark_session.createDataFrame(date_data, date_schema)

    # Compare date columns
    actual_out = date_df.withColumn(
        "actual",
        columns_equal(
            date_df, "a", "b", rel_tol=0.2, ignore_spaces=True, ignore_case=True
        ),
    ).toPandas()["actual"]
    expect_out = date_df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)

    # Test reverse comparison
    actual_out_rev = date_df.withColumn(
        "actual",
        columns_equal(
            date_df, "b", "a", rel_tol=0.2, ignore_spaces=True, ignore_case=True
        ),
    ).toPandas()["actual"]
    assert_series_equal(expect_out, actual_out_rev, check_names=False)


def test_date_columns_unequal(spark_session):
    """I want datetime fields to match with dates stored as strings"""
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", StringType(), True),
            StructField("a_dt", DateType(), True),
            StructField("b_dt", DateType(), True),
        ]
    )

    data = [
        ("2017-01-01", "2017-01-02", datetime(2017, 1, 1), datetime(2017, 1, 2)),
        ("2017-01-01", None, datetime(2017, 1, 1), None),
    ]

    df = spark_session.createDataFrame(data, schema)

    # Test string vs date equality both ways
    assert (
        df.withColumn("actual", columns_equal(df, "a", "a_dt"))
        .toPandas()["actual"]
        .all()
    )
    assert (
        df.withColumn("actual", columns_equal(df, "b", "b_dt"))
        .toPandas()["actual"]
        .all()
    )
    assert (
        df.withColumn("actual", columns_equal(df, "a_dt", "a"))
        .toPandas()["actual"]
        .all()
    )
    assert (
        df.withColumn("actual", columns_equal(df, "b_dt", "b"))
        .toPandas()["actual"]
        .all()
    )

    # Test mismatched fields
    assert (
        not df.withColumn("actual", columns_equal(df, "b_dt", "a"))
        .toPandas()["actual"]
        .any()
    )
    assert (
        not df.withColumn("actual", columns_equal(df, "a_dt", "b"))
        .toPandas()["actual"]
        .any()
    )
    assert (
        not df.withColumn("actual", columns_equal(df, "a", "b_dt"))
        .toPandas()["actual"]
        .any()
    )
    assert (
        not df.withColumn("actual", columns_equal(df, "b", "a_dt"))
        .toPandas()["actual"]
        .any()
    )


def test_bad_date_columns(spark_session):
    """If strings can't be coerced into dates then it should be false for the
    whole column.
    """
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", StringType(), True),
            StructField("a_dt", DateType(), True),
        ]
    )

    data = [
        ("2017-01-01", "2017-01-01", datetime(2017, 1, 1)),
        ("2017-01-01", "217-01-01", datetime(2017, 1, 1)),  # malformed date in b column
    ]

    df = spark_session.createDataFrame(data, schema)

    assert (
        not df.withColumn("actual", columns_equal(df, "a_dt", "b"))
        .toPandas()["actual"]
        .all()
    )
    assert (
        df.withColumn("actual", columns_equal(df, "a_dt", "b"))
        .toPandas()["actual"]
        .any()
    )


def test_rounded_date_columns(spark_session):
    """If strings can't be coerced into dates then it should be false for the
    whole column.
    """
    schema = StructType(
        [
            StructField("a", StringType(), True),
            StructField("b", StringType(), True),
            StructField("exp", BooleanType(), True),
            StructField("a_dt", DateType(), True),
        ]
    )

    data = [
        ("2017-01-01", "2017-01-01 00:00:00.000000", True, datetime(2017, 1, 1)),
        (
            "2017-01-01",
            "2017-01-01 00:01:00.123456",
            True,
            datetime(2017, 1, 1),
        ),  # rounded to the day
        ("2017-01-01", "2017-01-02 00:00:01.000000", False, datetime(2017, 1, 1)),
        ("2017-01-01", "2017-01-01 00:00:00", True, datetime(2017, 1, 1)),
    ]

    df = spark_session.createDataFrame(data, schema)
    actual = df.withColumn("actual", columns_equal(df, "a_dt", "b")).toPandas()[
        "actual"
    ]
    expected = df.select("exp").toPandas()["exp"]
    assert_series_equal(actual, expected, check_names=False)


def test_decimal_float_columns_equal(spark_session):
    data = [
        {"a": Decimal("1"), "b": 1, "expected": True},
        {"a": Decimal("1.3"), "b": 1.3, "expected": True},
        {"a": Decimal("1.000003"), "b": 1.000003, "expected": True},
        {"a": Decimal("1.000000004"), "b": 1.000000003, "expected": False},
        {"a": Decimal("1.3"), "b": 1.2, "expected": False},
        {"a": np.nan, "b": np.nan, "expected": True},
        {"a": np.nan, "b": 1, "expected": False},
        {"a": Decimal("1"), "b": np.nan, "expected": False},
    ]
    pdf = pd.DataFrame(data)
    df = spark_session.createDataFrame(pdf)
    actual_out = df.withColumn("actual", columns_equal(df, "a", "b")).toPandas()[
        "actual"
    ]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_float_columns_equal_rel(spark_session):
    data = [
        {"a": Decimal("1"), "b": 1, "expected": True},
        {"a": Decimal("1.3"), "b": 1.3, "expected": True},
        {"a": Decimal("1.000003"), "b": 1.000003, "expected": True},
        {"a": Decimal("1.000000004"), "b": 1.000000003, "expected": True},
        {"a": Decimal("1.3"), "b": 1.2, "expected": False},
        {"a": np.nan, "b": np.nan, "expected": True},
        {"a": np.nan, "b": 1, "expected": False},
        {"a": Decimal("1"), "b": np.nan, "expected": False},
    ]
    pdf = pd.DataFrame(data)
    df = spark_session.createDataFrame(pdf)
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", abs_tol=0.001)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_columns_equal(spark_session):
    data = [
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
    pdf = pd.DataFrame(data)
    df = spark_session.createDataFrame(pdf)
    actual_out = df.withColumn("actual", columns_equal(df, "a", "b")).toPandas()[
        "actual"
    ]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_decimal_columns_equal_rel(spark_session):
    data = [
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
    pdf = pd.DataFrame(data)
    df = spark_session.createDataFrame(pdf)
    actual_out = df.withColumn(
        "actual", columns_equal(df, "a", "b", abs_tol=0.001)
    ).toPandas()["actual"]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_infinity_and_beyond(spark_session):
    # https://spark.apache.org/docs/latest/sql-ref-datatypes.html#positivenegative-infinity-semantics
    # Positive/negative infinity multiplied by 0 returns NaN.
    # Positive infinity sorts lower than NaN and higher than any other values.
    # Negative infinity sorts lower than any other values.
    data = [
        {"a": np.inf, "b": np.inf, "expected": True},
        {"a": -np.inf, "b": -np.inf, "expected": True},
        {"a": -np.inf, "b": np.inf, "expected": True},
        {"a": np.inf, "b": -np.inf, "expected": True},
        {"a": 1, "b": 1, "expected": True},
        {"a": 1, "b": 0, "expected": False},
    ]
    pdf = pd.DataFrame(data)
    df = spark_session.createDataFrame(pdf)
    actual_out = df.withColumn("actual", columns_equal(df, "a", "b")).toPandas()[
        "actual"
    ]
    expect_out = df.select("expected").toPandas()["expected"]
    assert_series_equal(expect_out, actual_out, check_names=False)


def test_compare_df_setter_bad(spark_session):
    pdf = pd.DataFrame([{"a": 1, "c": 2}, {"a": 2, "c": 2}])
    df = spark_session.createDataFrame(pdf)
    with raises(TypeError, match=r"df1 must be a pyspark.sql.DataFrame"):
        SparkSQLCompare(spark_session, "a", "a", ["a"])
    with raises(ValueError, match=r"df1 must have all columns from join_columns"):
        SparkSQLCompare(spark_session, df, df.select("*"), ["b"])
    pdf = pd.DataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df_dupe = spark_session.createDataFrame(pdf)
    assert (
        SparkSQLCompare(spark_session, df_dupe, df_dupe.select("*"), ["a", "b"])
        .df1.toPandas()
        .equals(pdf)
    )


def test_compare_df_setter_good(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = spark_session.createDataFrame([{"A": 1, "B": 2}, {"A": 2, "B": 3}])
    compare = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert compare.df1.toPandas().equals(df1.toPandas())
    assert not compare.df2.toPandas().equals(df2.toPandas())
    assert compare.join_columns == ["a"]
    compare = SparkSQLCompare(spark_session, df1, df2, ["A", "b"])
    assert compare.df1.toPandas().equals(df1.toPandas())
    assert not compare.df2.toPandas().equals(df2.toPandas())
    assert compare.join_columns == ["a", "b"]


def test_compare_df_setter_different_cases(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = spark_session.createDataFrame([{"A": 1, "b": 2}, {"A": 2, "b": 3}])
    compare = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert compare.df1.toPandas().equals(df1.toPandas())
    assert not compare.df2.toPandas().equals(df2.toPandas())


def test_columns_overlap(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    compare = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert compare.df1_unq_columns() == set()
    assert compare.df2_unq_columns() == set()
    assert compare.intersect_columns() == {"a", "b"}


def test_columns_no_overlap(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "d": "oh"}, {"a": 2, "b": 3, "d": "ya"}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert compare.df1_unq_columns() == {"c"}
    assert compare.df2_unq_columns() == {"d"}
    assert compare.intersect_columns() == {"a", "b"}


def test_columns_maintain_order_through_set_operations(spark_session):
    pdf1 = pd.DataFrame(
        {
            "join": ["A", "B"],
            "f": [0, 0],
            "g": [1, 2],
            "b": [2, 2],
            "h": [3, 3],
            "a": [4, 4],
            "c": [-2, -3],
        }
    )
    pdf2 = pd.DataFrame(
        {
            "join": ["A", "B"],
            "e": [0, 1],
            "h": [1, 2],
            "b": [2, 3],
            "a": [-1, -1],
            "g": [4, 4],
            "d": [-3, -2],
        }
    )
    df1 = spark_session.createDataFrame(pdf1)
    df2 = spark_session.createDataFrame(pdf2)
    compare = SparkSQLCompare(spark_session, df1, df2, ["join"])
    assert list(compare.df1_unq_columns()) == ["f", "c"]
    assert list(compare.df2_unq_columns()) == ["e", "d"]
    assert list(compare.intersect_columns()) == ["join", "g", "b", "h", "a"]


def test_10k_rows(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["b", "c"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["a", "b", "c"]
    pdf2 = pdf.copy()
    pdf2["b"] = pdf2["b"] + 0.1
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    compare_tol = SparkSQLCompare(spark_session, df1, df2, ["a"], abs_tol=0.2)
    assert compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert compare_tol.intersect_rows_match()

    compare_no_tol = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert not compare_no_tol.matches()
    assert compare_no_tol.df1_unq_rows.count() == 0
    assert compare_no_tol.df2_unq_rows.count() == 0
    assert compare_no_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_no_tol.all_columns_match()
    assert compare_no_tol.all_rows_overlap()
    assert not compare_no_tol.intersect_rows_match()


def test_subset(spark_session, caplog):
    caplog.set_level(logging.DEBUG)
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}]
    )
    df2 = spark_session.createDataFrame([{"a": 1, "c": "hi"}])
    comp = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert comp.subset()


def test_not_subset(spark_session, caplog):
    caplog.set_level(logging.INFO)
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "yo"}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "c": "hi"}, {"a": 2, "b": 2, "c": "great"}]
    )
    comp = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert not comp.subset()
    assert "c: 1 / 2 (50.00%) match" in caplog.text


def test_large_subset(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["b", "c"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["a", "b", "c"]
    pdf2 = pdf[["a", "b"]].head(50).copy()
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    comp = SparkSQLCompare(spark_session, df1, df2, ["a"])
    assert not comp.matches()
    assert comp.subset()


def test_string_joiner(spark_session):
    df1 = spark_session.createDataFrame([{"ab": 1, "bc": 2}, {"ab": 2, "bc": 2}])
    df2 = spark_session.createDataFrame([{"ab": 1, "bc": 2}, {"ab": 2, "bc": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, "ab")
    assert compare.matches()


def test_decimal_with_joins(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": Decimal("1"), "b": 2}, {"a": Decimal("2"), "b": 2}]
    )
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, "a")
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_decimal_with_nulls(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": Decimal("2")}, {"a": 2, "b": Decimal("2")}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": 2}, {"a": 2, "b": 2}, {"a": 3, "b": 2}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, "a")
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_strings_with_joins(spark_session):
    df1 = spark_session.createDataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = spark_session.createDataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, "a")
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_temp_column_name(spark_session):
    df1 = spark_session.createDataFrame([{"a": "hi", "b": 2}, {"a": "bye", "b": 2}])
    df2 = spark_session.createDataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_0"


def test_temp_column_name_one_has(spark_session):
    df1 = spark_session.createDataFrame(
        [{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": "hi", "b": 2}, {"a": "bye", "b": 2}, {"a": "back fo mo", "b": 3}]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_1"


def test_temp_column_name_both_have_temp_1(spark_session):
    df1 = spark_session.createDataFrame(
        [{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}]
    )
    df2 = spark_session.createDataFrame(
        [
            {"_temp_0": "hi", "b": 2},
            {"_temp_0": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_1"


def test_temp_column_name_both_have_temp_2(spark_session):
    df1 = spark_session.createDataFrame(
        [{"_temp_0": "hi", "b": 2}, {"_temp_0": "bye", "b": 2}]
    )
    df2 = spark_session.createDataFrame(
        [
            {"_temp_0": "hi", "b": 2},
            {"_temp_1": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_2"


def test_temp_column_name_one_already(spark_session):
    df1 = spark_session.createDataFrame(
        [{"_temp_1": "hi", "b": 2}, {"_temp_1": "bye", "b": 2}]
    )
    df2 = spark_session.createDataFrame(
        [
            {"_temp_1": "hi", "b": 2},
            {"_temp_1": "bye", "b": 2},
            {"a": "back fo mo", "b": 3},
        ]
    )
    actual = temp_column_name(df1, df2)
    assert actual == "_temp_0"


# Duplicate testing!


def test_simple_dupes_one_field(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_dupes_join_column_named_count(spark_session):
    """Join key named ``count`` must not collide with the dupe-check aggregate."""
    df1 = spark_session.createDataFrame([{"count": 1, "b": 2}, {"count": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"count": 1, "b": 2}, {"count": 1, "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["count"])
    assert compare._any_dupes
    assert compare.matches()
    compare.report()


def test_simple_dupes_two_fields(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2, "c": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a", "b"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_two_vals_1(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_two_vals_2(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    assert not compare.matches()
    assert compare.df1_unq_rows.count() == 1
    assert compare.df2_unq_rows.count() == 1
    assert compare.intersect_rows.count() == 1
    # Just render the report to make sure it renders.
    compare.report()


def test_simple_dupes_one_field_three_to_two_vals(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2}, {"a": 1, "b": 0}, {"a": 1, "b": 0}]
    )
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    assert not compare.matches()
    assert compare.df1_unq_rows.count() == 1
    assert compare.df2_unq_rows.count() == 0
    assert compare.intersect_rows.count() == 2
    # Just render the report to make sure it renders.
    compare.report()
    assert "(First 1 Columns)" in compare.report(column_count=1)
    assert "(First 2 Columns)" in compare.report(column_count=2)


def test_dupes_from_real_data(spark_session):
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
    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data), sep=","))
    df2 = df1.select("*")
    compare_acct = SparkSQLCompare(spark_session, df1, df2, join_columns=["acct_id"])
    assert compare_acct.matches()
    compare_unq = SparkSQLCompare(
        spark_session,
        df1,
        df2,
        join_columns=["acct_id", "acct_sfx_num", "trxn_post_dt", "trxn_post_seq_num"],
    )
    assert compare_unq.matches()
    # Just render the report to make sure it renders.
    compare_acct.report()
    compare_unq.report()


def test_strings_with_joins_with_ignore_spaces(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": "hi", "b": " A"}, {"a": "bye", "b": "A"}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": "hi", "b": "A"}, {"a": "bye", "b": "A "}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_strings_with_joins_with_ignore_case(spark_session):
    df1 = spark_session.createDataFrame([{"a": "hi", "b": "a"}, {"a": "bye", "b": "A"}])
    df2 = spark_session.createDataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "a"}])
    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_decimal_with_joins_with_ignore_spaces(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": " A"}, {"a": 2, "b": "A"}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A "}])
    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_decimal_with_joins_with_ignore_case(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": "a"}, {"a": 2, "b": "A"}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "a"}])
    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_case=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert not compare.intersect_rows_match()

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_joins_with_ignore_spaces(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": " A"}, {"a": 2, "b": "A"}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A "}])

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_joins_with_ignore_case(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": "a"}, {"a": 2, "b": "A"}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "a"}])

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_case=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()


def test_full_join_counts_all_matches(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, ["a", "b"], ignore_spaces=False)
    assert compare.count_matching_rows() == 2


def test_strings_with_ignore_spaces_and_join_columns(spark_session):
    df1 = spark_session.createDataFrame([{"a": "hi", "b": "A"}, {"a": "bye", "b": "A"}])
    df2 = spark_session.createDataFrame(
        [{"a": " hi ", "b": "A"}, {"a": " bye ", "b": "A"}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.count_matching_rows() == 0

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2


def test_integers_with_ignore_spaces_and_join_columns(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A"}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": "A"}, {"a": 2, "b": "A"}])
    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=False)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2

    compare = SparkSQLCompare(spark_session, df1, df2, "a", ignore_spaces=True)
    assert compare.matches()
    assert compare.all_columns_match()
    assert compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 2


def test_sample_mismatch(spark_session):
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

    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data1), sep=","))
    df2 = spark_session.createDataFrame(pd.read_csv(StringIO(data2), sep=","))

    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    output = compare.sample_mismatch(column="name", sample_count=1).toPandas()
    assert output.shape[0] == 1
    assert (output.name_df1 != output.name_df2).all()

    output = compare.sample_mismatch(column="name", sample_count=2).toPandas()
    assert output.shape[0] == 2
    assert (output.name_df1 != output.name_df2).all()

    output = compare.sample_mismatch(column="name", sample_count=3).toPandas()
    assert output.shape[0] == 2
    assert (output.name_df1 != output.name_df2).all()


def test_all_mismatch_not_ignore_matching_cols_no_cols_matching(spark_session):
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
    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data1), sep=","))
    df2 = spark_session.createDataFrame(pd.read_csv(StringIO(data2), sep=","))
    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    output = compare.all_mismatch().toPandas()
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


def test_all_mismatch_not_ignore_matching_cols_some_cols_matching(spark_session):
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
    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data1), sep=","))
    df2 = spark_session.createDataFrame(pd.read_csv(StringIO(data2), sep=","))
    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    output = compare.all_mismatch().toPandas()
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


def test_all_mismatch_ignore_matching_cols_some_cols_matching_diff_rows(spark_session):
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
    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data1), sep=","))
    df2 = spark_session.createDataFrame(pd.read_csv(StringIO(data2), sep=","))
    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    output = compare.all_mismatch(ignore_matching_cols=True).toPandas()

    assert output.shape[0] == 4
    assert output.shape[1] == 5

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0

    assert not ("name_df1" in output and "name_df2" in output)
    assert not ("dollar_amt_df1" in output and "dollar_amt_df1" in output)


def test_all_mismatch_ignore_matching_cols_empty_intersection(spark_session):
    # No join keys in common, so intersect_rows carries the _match columns but
    # no rows. SUM over zero rows is NULL, which used to raise a TypeError when
    # the counts were compared against 0.
    df1 = spark_session.createDataFrame([(1, "a"), (2, "b")], ["acct_id", "name"])
    df2 = spark_session.createDataFrame([(3, "a"), (4, "b")], ["acct_id", "name"])
    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    assert compare.intersect_rows.count() == 0
    # Falls back to the unique rows, as it does with ignore_matching_cols=False.
    assert compare.all_mismatch(ignore_matching_cols=True).count() == 4


def test_compare_registers_no_temp_views(spark_session):
    # The merge used to register a temp view per dataframe per comparison and
    # never drop them, so a long-lived session accumulated them without bound.
    before = {t.name for t in spark_session.catalog.listTables()}

    df1 = spark_session.createDataFrame([(1, "a"), (2, "b")], ["acct_id", "name"])
    df2 = spark_session.createDataFrame([(1, "a"), (2, "z")], ["acct_id", "name"])
    for _ in range(3):
        compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")
        assert not compare.matches()

    after = {t.name for t in spark_session.catalog.listTables()}
    assert after == before


def test_all_mismatch_ignore_matching_cols_some_cols_matching(spark_session):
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
    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data1), sep=","))
    df2 = spark_session.createDataFrame(pd.read_csv(StringIO(data2), sep=","))
    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    output = compare.all_mismatch(ignore_matching_cols=True).toPandas()

    assert output.shape[0] == 4
    assert output.shape[1] == 5

    assert (output.float_fld_df1 != output.float_fld_df2).values.sum() == 3
    assert (~(output.float_fld_df1 != output.float_fld_df2)).values.sum() == 1

    assert (output.date_fld_df1 != output.date_fld_df2).values.sum() == 4
    assert (~(output.date_fld_df1 != output.date_fld_df2)).values.sum() == 0

    assert not ("name_df1" in output and "name_df2" in output)
    assert not ("dollar_amt_df1" in output and "dollar_amt_df1" in output)


def test_all_mismatch_ignore_matching_cols_no_cols_matching(spark_session):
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
    df1 = spark_session.createDataFrame(pd.read_csv(StringIO(data1), sep=","))
    df2 = spark_session.createDataFrame(pd.read_csv(StringIO(data2), sep=","))
    compare = SparkSQLCompare(spark_session, df1, df2, "acct_id")

    output = compare.all_mismatch().toPandas()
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


@pytest.mark.parametrize(
    "column,expected",
    [
        ("base", 0),
        ("floats", 0.2),
        ("decimals", 0.1),
        ("null_floats", 0.1),
        ("strings", 0.1),
        ("mixed_strings", 1),
        ("infinity", np.inf),
    ],
)
def test_calculate_max_diff(spark_session, column, expected):
    pdf = pd.DataFrame(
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
    MAX_DIFF_DF = spark_session.createDataFrame(pdf)
    assert np.isclose(calculate_max_diff(MAX_DIFF_DF, "base", column), expected)


def test_calculate_max_diff_with_non_numeric_strings(spark_session):
    """Non-castable strings must not raise in ANSI mode; castable rows are used."""
    pdf = pd.DataFrame(
        {
            "a": ["1", "2", "some string", "4"],
            "b": ["1", "1", "other string", "3"],
        }
    )
    df = spark_session.createDataFrame(pdf)
    result = calculate_max_diff(df, "a", "b")
    assert isinstance(result, float)
    assert np.isclose(result, 1.0)


def test_calculate_max_diff_with_integer_columns(spark_session):
    """Large integer columns must produce a correct float result without overflow."""
    from pyspark.sql.types import LongType, StructField, StructType

    schema = StructType([StructField("a", LongType()), StructField("b", LongType())])
    # Use values within double's exact integer range (< 2**53) so subtraction is exact.
    big = 2**40
    df = spark_session.createDataFrame(
        [(big, big), (big, big - 10), (big, big + 5)], schema
    )
    result = calculate_max_diff(df, "a", "b")
    assert isinstance(result, float)
    assert np.isclose(result, 10.0)


def test_dupes_with_nulls_strings(spark_session):
    pdf1 = pd.DataFrame(
        {
            "fld_1": [1, 2, 2, 3, 3, 4, 5, 5],
            "fld_2": ["A", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            "fld_3": [1, 2, 2, 3, 3, 4, 5, 5],
        }
    )
    pdf2 = pd.DataFrame(
        {
            "fld_1": [1, 2, 3, 4, 5],
            "fld_2": ["A", np.nan, np.nan, np.nan, np.nan],
            "fld_3": [1, 2, 3, 4, 5],
        }
    )
    df1 = spark_session.createDataFrame(pdf1)
    df2 = spark_session.createDataFrame(pdf2)
    comp = SparkSQLCompare(spark_session, df1, df2, join_columns=["fld_1", "fld_2"])
    assert comp.subset()


def test_dupes_with_nulls_ints(spark_session):
    pdf1 = pd.DataFrame(
        {
            "fld_1": [1, 2, 2, 3, 3, 4, 5, 5],
            "fld_2": [1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            "fld_3": [1, 2, 2, 3, 3, 4, 5, 5],
        }
    )
    pdf2 = pd.DataFrame(
        {
            "fld_1": [1, 2, 3, 4, 5],
            "fld_2": [1, np.nan, np.nan, np.nan, np.nan],
            "fld_3": [1, 2, 3, 4, 5],
        }
    )
    df1 = spark_session.createDataFrame(pdf1)
    df2 = spark_session.createDataFrame(pdf2)
    comp = SparkSQLCompare(spark_session, df1, df2, join_columns=["fld_1", "fld_2"])
    assert comp.subset()


def test_generate_id_within_group(spark_session):
    matrix = [
        (
            pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "__index": [1, 2, 3]}),
            pd.Series([0, 0, 0]),
        ),
        (
            pd.DataFrame(
                {
                    "a": ["a", "a", "DATACOMPY_NULL"],
                    "b": [1, 1, 2],
                    "__index": [1, 2, 3],
                }
            ),
            pd.Series([0, 1, 0]),
        ),
        (
            pd.DataFrame({"a": [-999, 2, 3], "b": [1, 2, 3], "__index": [1, 2, 3]}),
            pd.Series([0, 0, 0]),
        ),
        (
            pd.DataFrame(
                {"a": [1, np.nan, np.nan], "b": [1, 2, 2], "__index": [1, 2, 3]}
            ),
            pd.Series([0, 0, 1]),
        ),
        (
            pd.DataFrame(
                {"a": ["1", np.nan, np.nan], "b": ["1", "2", "2"], "__index": [1, 2, 3]}
            ),
            pd.Series([0, 0, 1]),
        ),
        (
            pd.DataFrame(
                {
                    "a": [datetime(2018, 1, 1), np.nan, np.nan],
                    "b": ["1", "2", "2"],
                    "__index": [1, 2, 3],
                }
            ),
            pd.Series([0, 0, 1]),
        ),
    ]
    for i in matrix:
        dataframe = i[0]
        expected = i[1]
        actual = (
            _generate_id_within_group(
                spark_session.createDataFrame(dataframe), ["a", "b"], "_temp_0"
            )
            .orderBy("__index")
            .select("_temp_0")
            .toPandas()
        )
        assert (actual["_temp_0"] == expected).all()


def test_generate_id_within_group_single_join(spark_session):
    dataframe = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "__index": 1}, {"a": 1, "b": 2, "__index": 2}]
    )
    expected = pd.Series([0, 1])
    actual = (
        _generate_id_within_group(dataframe, ["a"], "_temp_0")
        .orderBy("__index")
        .select("_temp_0")
    ).toPandas()
    assert (actual["_temp_0"] == expected).all()


def test_lower(spark_session):
    """This function tests the toggle to use lower case for column names or not"""
    # should match
    df1 = spark_session.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]}))
    df2 = spark_session.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "B": [0, 1, 2]}))
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    assert compare.matches()
    # should not match
    df1 = spark_session.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]}))
    df2 = spark_session.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "B": [0, 1, 2]}))
    compare = SparkSQLCompare(
        spark_session, df1, df2, join_columns=["a"], cast_column_names_lower=False
    )
    assert not compare.matches()

    # test join column
    # should match
    df1 = spark_session.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]}))
    df2 = spark_session.createDataFrame(pd.DataFrame({"A": [1, 2, 3], "B": [0, 1, 2]}))
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    assert compare.matches()
    # should fail because "a" is not found in df2
    df1 = spark_session.createDataFrame(pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 2]}))
    df2 = spark_session.createDataFrame(pd.DataFrame({"A": [1, 2, 3], "B": [0, 1, 2]}))
    expected_message = "df2 must have all columns from join_columns"
    with raises(ValueError, match=expected_message):
        compare = SparkSQLCompare(
            spark_session, df1, df2, join_columns=["a"], cast_column_names_lower=False
        )


def test_integer_column_names(spark_session):
    """This function tests that integer column names would also work"""
    df1 = spark_session.createDataFrame(pd.DataFrame({1: [1, 2, 3], 2: [0, 1, 2]}))
    df2 = spark_session.createDataFrame(pd.DataFrame({1: [1, 2, 3], 2: [0, 1, 2]}))
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=[1])
    assert compare.matches()


@mock.patch("datacompy.report.render")
@mock.patch("datacompy.base.save_html_report")
def test_save_html(mock_save_html, mock_render, spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])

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


def test_unicode_columns(spark_session):
    df1 = spark_session.createDataFrame(
        [
            {"a": 1, "例": 2, "予測対象日": "test"},
            {"a": 1, "例": 3, "予測対象日": "test"},
        ]
    )
    df2 = spark_session.createDataFrame(
        [
            {"a": 1, "例": 2, "予測対象日": "test"},
            {"a": 1, "例": 3, "予測対象日": "test"},
        ]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["例"])
    assert compare.matches()
    # Just render the report to make sure it renders.
    compare.report()


def test_full_join_counts_no_matches(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 4}, {"a": 1, "b": 5}])
    compare = SparkSQLCompare(spark_session, df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 0
    assert_frame_equal(
        compare.sample_mismatch(column="a")
        .toPandas()
        .sort_values("a")
        .reset_index(drop=True),
        pd.DataFrame([{"a": 1}, {"a": 1}, {"a": 1}, {"a": 1}]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b")
        .toPandas()
        .sort_values("b")
        .reset_index(drop=True),
        pd.DataFrame([{"b": 2}, {"b": 3}, {"b": 4}, {"b": 5}]),
        check_like=False,
    )
    assert_frame_equal(
        compare.all_mismatch()
        .toPandas()
        .sort_values(["a", "b"])
        .reset_index(drop=True),
        pd.DataFrame(
            [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 1, "b": 4}, {"a": 1, "b": 5}]
        ),
    )


def test_full_join_counts_some_matches(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 5}])
    compare = SparkSQLCompare(spark_session, df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 1
    assert_frame_equal(
        compare.sample_mismatch(column="a")
        .toPandas()
        .sort_values("a")
        .reset_index(drop=True),
        pd.DataFrame([{"a": 1}, {"a": 1}]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b")
        .toPandas()
        .sort_values("b")
        .reset_index(drop=True),
        pd.DataFrame([{"b": 3}, {"b": 5}]),
    )
    assert_frame_equal(
        compare.all_mismatch()
        .toPandas()
        .sort_values(["a", "b"])
        .reset_index(drop=True),
        pd.DataFrame(
            [
                {"a": 1, "b": 3},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_non_full_join_counts_no_matches(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "c": 4}, {"a": 1, "b": 3, "c": 4}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": 4, "d": 5}, {"a": 1, "b": 5, "d": 5}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert not compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 0
    assert_frame_equal(
        compare.sample_mismatch(column="a")
        .toPandas()
        .sort_values("a")
        .reset_index(drop=True),
        pd.DataFrame([{"a": 1}, {"a": 1}, {"a": 1}, {"a": 1}]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b")
        .toPandas()
        .sort_values("b")
        .reset_index(drop=True),
        pd.DataFrame([{"b": 2}, {"b": 3}, {"b": 4}, {"b": 5}]),
    )
    assert_frame_equal(
        compare.all_mismatch()
        .toPandas()
        .sort_values(["a", "b"])
        .reset_index(drop=True),
        pd.DataFrame(
            [
                {"a": 1, "b": 2},
                {"a": 1, "b": 3},
                {"a": 1, "b": 4},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_non_full_join_counts_some_matches(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "c": 4}, {"a": 1, "b": 3, "c": 4}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "d": 5}, {"a": 1, "b": 5, "d": 5}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, ["a", "b"], ignore_spaces=False)
    assert not compare.matches()
    assert not compare.all_columns_match()
    assert not compare.all_rows_overlap()
    assert compare.intersect_rows_match()
    assert compare.count_matching_rows() == 1
    assert_frame_equal(
        compare.sample_mismatch(column="a")
        .toPandas()
        .sort_values("a")
        .reset_index(drop=True),
        pd.DataFrame([{"a": 1}, {"a": 1}]),
    )
    assert_frame_equal(
        compare.sample_mismatch(column="b")
        .toPandas()
        .sort_values("b")
        .reset_index(drop=True),
        pd.DataFrame([{"b": 3}, {"b": 5}]),
    )
    assert_frame_equal(
        compare.all_mismatch()
        .toPandas()
        .sort_values(["a", "b"])
        .reset_index(drop=True),
        pd.DataFrame(
            [
                {"a": 1, "b": 3},
                {"a": 1, "b": 5},
            ]
        ),
    )


def test_columns_equal_arrays(spark_session):
    data = [
        (
            "1",
            [1],
            [1],
            [2],
            [1],
            [None],
            [None],
            [1],
            [1],
        ),
        (
            "2",
            [2],
            [2],
            [3],
            [2],
            [None],
            [None],
            [
                1,
                2,
            ],
            [
                1,
                2,
            ],
        ),
        (
            "3",
            [3],
            [3],
            [4],
            [3],
            [None],
            [None],
            [1, 2, 3],
            [1, 2, 3],
        ),
        (
            "4",
            [4],
            [4],
            [5],
            [4],
            [None],
            [None],
            [1, 2, 3, 4],
            [4, 3, 2, 1],
        ),
        (
            "5",
            [5],
            [5],
            [6],
            [9],
            [None],
            [None],
            [1, 2, 3, 4, 5],
            [5, 4, 3, 2],
        ),
    ]
    schema = StructType(
        [
            StructField("name", StringType(), True),
            StructField("a", ArrayType(IntegerType()), True),
            StructField("b", ArrayType(IntegerType()), True),
            StructField("c", ArrayType(IntegerType()), True),
            StructField("d", ArrayType(IntegerType()), True),
            StructField("e", ArrayType(IntegerType()), True),
            StructField("f", ArrayType(IntegerType()), True),
            StructField("g", ArrayType(IntegerType()), True),
            StructField("h", ArrayType(IntegerType()), True),
        ]
    )
    df = spark_session.createDataFrame(data, schema)

    # all equal
    all_equal = df.withColumn("all_equal", columns_equal(df, "a", "b"))
    assert all_equal.toPandas()["all_equal"].all()

    # all mismatch
    all_mismatch = df.withColumn("all_mismatch", columns_equal(df, "a", "c"))
    assert not all_mismatch.toPandas()["all_mismatch"].all()

    # some equal
    some_equal = df.withColumn("some_equal", columns_equal(df, "a", "d"))
    assert (
        some_equal.toPandas()["some_equal"]
        == pd.Series([True, True, True, True, False])
    ).all()

    # null all
    null_all = df.withColumn("null_all", columns_equal(df, "e", "f"))
    assert null_all.toPandas()["null_all"].all()

    # empty all vs value
    none_value_all = df.withColumn("none_value_all", columns_equal(df, "a", "f"))
    assert not none_value_all.toPandas()["none_value_all"].all()

    # different shape arrays
    diff_shapes = df.withColumn("diff_shapes", columns_equal(df, "g", "h"))
    assert (
        diff_shapes.toPandas()["diff_shapes"]
        == pd.Series([True, True, True, False, False])
    ).all()


def test_columns_equal_without_matching_comparator_is_null_safe(spark_session):
    """Unclaimed pairs fall through to both-null-True rather than all-False."""
    df = spark_session.createDataFrame(
        [(True, date(2020, 1, 1)), (None, None)],
        schema=StructType(
            [
                StructField("flag", BooleanType()),
                StructField("day", DateType()),
            ]
        ),
    )
    result = [
        row[0]
        for row in df.select(columns_equal(df, "flag", "day").alias("match")).collect()
    ]
    assert result == [False, True]


def test_custom_template_usage(spark_session):
    """Test using a custom template with template_path parameter."""
    df1 = spark_session.createDataFrame([("a", 1), ("b", 2)], ["id", "value"])
    df2 = spark_session.createDataFrame([("a", 1), ("b", 3)], ["id", "value"])
    compare = SparkSQLCompare(spark_session, df1, df2, ["id"])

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
        # Should list the column with mismatches (value)
        assert "value" in result
        # Should show False for column value (has mismatches)
        assert "False" in result
    finally:
        # Clean up the temporary file
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_template_without_extension(spark_session):
    """Test that template_path works without .j2 extension."""
    df1 = spark_session.createDataFrame([("a", 1), ("b", 2)], ["id", "value"])
    df2 = spark_session.createDataFrame([("a", 1), ("b", 3)], ["id", "value"])
    compare = SparkSQLCompare(spark_session, df1, df2, ["id"])

    # Create a test template without .j2 extension
    with tempfile.NamedTemporaryFile(delete=False, mode="w") as tmp:
        tmp.write("Test Template")
        template_path = tmp.name

    try:
        result = compare.report(template_path=template_path)
        assert "Test Template" in result
    finally:
        if os.path.exists(template_path):
            os.unlink(template_path)


def test_nonexistent_template(spark_session):
    """Test that a clear error is raised when template file doesn't exist."""
    df1 = spark_session.createDataFrame([("a", 1), ("b", 2)], ["id", "value"])
    df2 = spark_session.createDataFrame([("a", 1), ("b", 3)], ["id", "value"])
    compare = SparkSQLCompare(spark_session, df1, df2, ["id"])

    with pytest.raises(FileNotFoundError) as exc_info:
        compare.report(template_path="nonexistent_template.j2")
    # Check that the error message is helpful
    assert "Template not found" in str(
        exc_info.value
    ) or "nonexistent_template.j2" in str(exc_info.value)


def test_template_context_variables(spark_session):
    """Test that all expected context variables are available in the template."""
    df1 = spark_session.createDataFrame([("a", 1), ("b", 2)], ["id", "value"])
    df2 = spark_session.createDataFrame([("a", 1), ("b", 3)], ["id", "value"])
    compare = SparkSQLCompare(spark_session, df1, df2, ["id"])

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
        # Should list the column with mismatches (value)
        assert "value" in result
    finally:
        if os.path.exists(template_path):
            os.unlink(template_path)


@mock.patch("datacompy.base.save_html_report")
@mock.patch("datacompy.report.render")
def test_html_report_generation(mock_render, mock_save_html, spark_session):
    """Test that HTML reports can be generated and saved to a file."""
    df1 = spark_session.createDataFrame([("a", 1), ("b", 2)], ["id", "value"])
    df2 = spark_session.createDataFrame([("a", 1), ("b", 3)], ["id", "value"])
    compare = SparkSQLCompare(spark_session, df1, df2, ["id"])

    # Mock the render function to return a test string
    mock_render.return_value = "<html><body>Test Report</body></html>"

    # Create a temporary file for the HTML output
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
        html_file = tmp.name

    try:
        # Call report with html_file parameter
        result = compare.report(html_file=html_file)

        # Check that save_html_report was called with the correct arguments
        mock_save_html.assert_called_once_with(
            "<html><body>Test Report</body></html>", html_file
        )
        # Check that the result is the rendered template
        assert result == "<html><body>Test Report</body></html>"
    finally:
        # Clean up the temporary file
        if os.path.exists(html_file):
            os.unlink(html_file)


def test_10k_rows_default_tol(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["B", "C"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["a", "B", "C"]
    pdf2 = pdf.copy()
    pdf2["B"] = pdf2["B"] + 0.1
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    compare_tol = SparkSQLCompare(spark_session, df1, df2, ["A"], abs_tol=0.2)
    assert compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {
        "a",
        "b",
        "c",
    }  # cast_column_names_lower is True by default
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert compare_tol.intersect_rows_match()

    compare_no_tol = SparkSQLCompare(spark_session, df1, df2, ["A"])
    assert not compare_no_tol.matches()
    assert compare_no_tol.df1_unq_rows.count() == 0
    assert compare_no_tol.df2_unq_rows.count() == 0
    assert compare_no_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_no_tol.all_columns_match()
    assert compare_no_tol.all_rows_overlap()
    assert not compare_no_tol.intersect_rows_match()


def test_10k_rows_abs_tol_per_column(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["B", "C"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["A", "B", "C"]
    pdf2 = pdf.copy()
    pdf2["B"] = pdf2["B"] + 0.1
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    compare_tol = SparkSQLCompare(spark_session, df1, df2, ["A"], abs_tol={"b": 0.2})
    assert compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {
        "a",
        "b",
        "c",
    }  # cast_column_names_lower is True by default
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert compare_tol.intersect_rows_match()

    compare_tol = SparkSQLCompare(
        spark_session,
        df1,
        df2,
        ["A"],
        abs_tol={"b": 0.2},
        cast_column_names_lower=False,  # b != B
    )
    assert not compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {
        "A",
        "B",
        "C",
    }  # cast_column_names_lower is False
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert not compare_tol.intersect_rows_match()


def test_10k_rows_abs_tol_per_column_default(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["B", "C"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["A", "B", "C"]
    pdf2 = pdf.copy()
    pdf2["B"] = pdf2["B"] + 0.1
    pdf2["C"] = pdf2["C"] + 0.3
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    compare_tol = SparkSQLCompare(
        spark_session, df1, df2, ["A"], abs_tol={"c": 0.0, "default": 0.2}
    )
    assert not compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {
        "a",
        "b",
        "c",
    }  # cast_column_names_lower is True by default
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert not compare_tol.intersect_rows_match()


def test_10k_rows_rel_tol_per_column(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["B", "C"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["A", "B", "C"]
    pdf2 = pdf.copy()
    pdf2["B"] = pdf2["B"] + 0.1
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    compare_tol = SparkSQLCompare(spark_session, df1, df2, ["A"], rel_tol={"B": 1.0})
    assert compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert compare_tol.intersect_rows_match()


def test_10k_rows_rel_tol_per_column_default(spark_session):
    rng = np.random.default_rng()
    pdf = pd.DataFrame(rng.integers(0, 100, size=(10000, 2)), columns=["B", "C"])
    pdf.reset_index(inplace=True)
    pdf.columns = ["A", "B", "C"]
    pdf2 = pdf.copy()
    pdf2["B"] = pdf2["B"] + 0.1
    pdf2["C"] = pdf2["C"] + 0.1
    df1 = spark_session.createDataFrame(pdf)
    df2 = spark_session.createDataFrame(pdf2)
    compare_tol = SparkSQLCompare(
        spark_session, df1, df2, ["A"], rel_tol={"c": 0.0, "default": 1}
    )
    assert not compare_tol.matches()
    assert compare_tol.df1_unq_rows.count() == 0
    assert compare_tol.df2_unq_rows.count() == 0
    assert compare_tol.intersect_columns() == {"a", "b", "c"}
    assert compare_tol.all_columns_match()
    assert compare_tol.all_rows_overlap()
    assert not compare_tol.intersect_rows_match()


def test_custom_comparator_spark(spark_session):
    """Test that a custom comparator can be passed and used with Snowflake."""

    class StringLengthComparator(BaseComparator):
        """A custom comparator that matches strings based on length."""

        def compare(self, dataframe, col1, col2):
            base_dtype, compare_dtype = get_spark_column_dtypes(dataframe, col1, col2)
            base_string_type = any(
                base_dtype.startswith(t) for t in PYSPARK_STRING_TYPE
            )
            compare_string_type = any(
                compare_dtype.startswith(t) for t in PYSPARK_STRING_TYPE
            )
            if base_string_type and compare_string_type:
                return when(
                    length(col(col1)) == length(col(col2)), lit(True)
                ).otherwise(lit(False))
            return None

    df1 = spark_session.createDataFrame([(1, "apple")], ["id", "value"])
    df2 = spark_session.createDataFrame([(1, "grape")], ["id", "value"])

    # With custom comparator, it should match because 'apple' and 'grape' have the same length
    compare_custom = SparkSQLCompare(
        spark_session,
        df1,
        df2,
        join_columns=["id"],
        custom_comparators=[StringLengthComparator()],
    )
    assert compare_custom.matches()

    # Without custom comparator, it should not match
    compare_default = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    assert not compare_default.matches()

    # Test case where custom comparator does not apply (returns None)
    # and default comparison should be used.
    df3 = spark_session.createDataFrame([(1, 10)], ["id", "value"])
    df4 = spark_session.createDataFrame([(1, 20)], ["id", "value"])

    # With custom comparator, but it won't apply to integer 'value' column
    # so default comparison for integers should kick in, resulting in a mismatch.
    compare_custom_fallback = SparkSQLCompare(
        spark_session,
        df3,
        df4,
        join_columns=["id"],
        custom_comparators=[StringLengthComparator()],
    )
    assert not compare_custom_fallback.matches()

    # Test case where custom comparator does not apply (returns None)
    # and default comparison should be used.
    df5 = spark_session.createDataFrame([(1, 10)], ["id", "value"])
    df6 = spark_session.createDataFrame([(1, 10)], ["id", "value"])

    # With custom comparator, but it won't apply to integer 'value' column
    # so default comparison for integers should kick in, resulting in a match.
    compare_custom_fallback = SparkSQLCompare(
        spark_session,
        df5,
        df6,
        join_columns=["id"],
        custom_comparators=[StringLengthComparator()],
    )
    assert compare_custom_fallback.matches()

    # Ensure the StringLengthComparator is actually used for string columns
    df7 = spark_session.createDataFrame([(1, "test")], ["id", "value"])
    df8 = spark_session.createDataFrame([(1, "abcd")], ["id", "value"])

    compare_string_custom = SparkSQLCompare(
        spark_session,
        df7,
        df8,
        join_columns=["id"],
        custom_comparators=[StringLengthComparator()],
    )
    assert compare_string_custom.matches()

    compare_string_default = SparkSQLCompare(
        spark_session, df7, df8, join_columns=["id"]
    )
    assert not compare_string_default.matches()

    # StringLengthComparator mismatch case
    df9 = spark_session.createDataFrame([(1, "test")], ["id", "value"])
    df10 = spark_session.createDataFrame([(1, "abcde")], ["id", "value"])

    compare_string_custom_mismatch = SparkSQLCompare(
        spark_session,
        df9,
        df10,
        join_columns=["id"],
        custom_comparators=[StringLengthComparator()],
    )
    assert not compare_string_custom_mismatch.matches()


def test_array_comparator_spark(spark_session):
    schema = StructType(
        [
            StructField("id", IntegerType(), True),
            StructField("array_col", ArrayType(IntegerType()), True),
        ]
    )
    data1 = [
        (1, [1, 2, 3]),
        (2, [4, 5, 6]),
        (3, [7, 8, 9]),
        (5, [1, 2, 3]),
        (6, [1, 2]),
        (7, None),
        (8, [1, None]),
    ]
    df1 = spark_session.createDataFrame(data1, schema)
    data2 = [
        (1, [1, 2, 3]),
        (2, [4, 5, 7]),
        (4, [10, 11, 12]),
        (5, [3, 2, 1]),
        (6, [1, 2, 3]),
        (7, None),
        (8, [1, None]),
    ]
    df2 = spark_session.createDataFrame(data2, schema)
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    assert not compare.matches()
    assert compare.df1_unq_rows.count() == 1
    assert compare.df1_unq_rows.toPandas()["id"].iloc[0] == 3
    assert compare.df2_unq_rows.count() == 1
    assert compare.df2_unq_rows.toPandas()["id"].iloc[0] == 4
    assert compare.intersect_rows.count() == 6
    assert not compare.intersect_rows_match()
    assert compare.count_matching_rows() == 3
    mismatch_df = (
        compare.all_mismatch().toPandas().sort_values("id").reset_index(drop=True)
    )
    assert len(mismatch_df) == 3
    assert mismatch_df["id"].iloc[0] == 2
    assert (mismatch_df["array_col_df1"].iloc[0] == [4, 5, 6]).all()
    assert (mismatch_df["array_col_df2"].iloc[0] == [4, 5, 7]).all()
    assert mismatch_df["id"].iloc[1] == 5
    assert (mismatch_df["array_col_df1"].iloc[1] == [1, 2, 3]).all()
    assert (mismatch_df["array_col_df2"].iloc[1] == [3, 2, 1]).all()
    assert mismatch_df["id"].iloc[2] == 6
    assert (mismatch_df["array_col_df1"].iloc[2] == [1, 2]).all()
    assert (mismatch_df["array_col_df2"].iloc[2] == [1, 2, 3]).all()


def test_cache_intermediates_enabled(spark_session, caplog):
    """Test that caching is enabled by default."""
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])

    caplog.set_level(logging.DEBUG)
    compare = SparkSQLCompare(
        spark_session, df1, df2, join_columns=["a"], cache_intermediates=True
    )

    # The comparison should still work correctly
    assert not compare.matches()

    # Verify the log message
    assert compare.cache_intermediates is True
    assert "Caching intersect_rows dataframe" in caplog.text


def test_cache_intermediates_disabled(spark_session, caplog):
    """Test that caching can be disabled for Databricks Serverless environments."""
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 3}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 4}])

    caplog.set_level(logging.DEBUG)
    compare = SparkSQLCompare(
        spark_session, df1, df2, join_columns=["a"], cache_intermediates=False
    )

    # The comparison should still work correctly without caching
    assert not compare.matches()

    # Verify the log message
    assert compare.cache_intermediates is False
    assert "Caching disabled - skipping cache() on intersect_rows" in caplog.text


def test_cache_intermediates_default_is_true(spark_session, caplog):
    """Test that cache_intermediates defaults to True for backward compatibility."""
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}])

    caplog.set_level(logging.DEBUG)
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])

    # The comparison should work as expected
    assert compare.matches()

    # Verify the log message
    assert compare.cache_intermediates is True
    assert "Caching intersect_rows dataframe" in caplog.text


def test_columns_with_mismatches_single_column(spark_session):
    """Test columns_with_mismatches with a single mismatched column."""
    df1 = spark_session.createDataFrame(
        [(1, "Alice", 25), (2, "Bob", 30), (3, "Charlie", 35)], ["id", "name", "age"]
    )
    df2 = spark_session.createDataFrame(
        [
            (1, "Alice", 25),
            (2, "Bob", 31),  # age differs for id=2
            (3, "Charlie", 35),
        ],
        ["id", "name", "age"],
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == ["age"]


def test_columns_with_mismatches_multiple_columns(spark_session):
    """Test columns_with_mismatches with multiple mismatched columns."""
    df1 = spark_session.createDataFrame(
        [(1, "Alice", 25, "NYC"), (2, "Bob", 30, "LA"), (3, "Charlie", 35, "Chicago")],
        ["id", "name", "age", "city"],
    )
    df2 = spark_session.createDataFrame(
        [
            (1, "Alice", 25, "NYC"),
            (2, "Bob", 31, "LA"),  # age differs for id=2
            (3, "Charlie", 35, "Boston"),  # city differs for id=3
        ],
        ["id", "name", "age", "city"],
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert sorted(result) == ["age", "city"]


def test_columns_with_mismatches_no_mismatches(spark_session):
    """Test columns_with_mismatches when all columns match."""
    df1 = spark_session.createDataFrame(
        [(1, "Alice", 25), (2, "Bob", 30), (3, "Charlie", 35)], ["id", "name", "age"]
    )
    df2 = spark_session.createDataFrame(
        [(1, "Alice", 25), (2, "Bob", 30), (3, "Charlie", 35)], ["id", "name", "age"]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == []


def test_columns_with_mismatches_excludes_join_columns(spark_session):
    """Test that join columns are excluded from the result."""
    df1 = spark_session.createDataFrame([(1, "a"), (2, "b"), (3, "c")], ["id", "value"])
    df2 = spark_session.createDataFrame(
        [
            (1, "a"),
            (2, "b"),
            (4, "d"),  # id=3 missing, id=4 added
        ],
        ["id", "value"],
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    # 'id' should not be in the result even though there are row mismatches
    assert "id" not in result
    # Result should be empty because 'value' matches for the intersecting rows
    assert result == []


def test_columns_with_mismatches_with_nulls(spark_session):
    """Test columns_with_mismatches with null values."""
    df1 = spark_session.createDataFrame(
        [(1, "a"), (2, None), (3, "c")], ["id", "value"]
    )
    df2 = spark_session.createDataFrame(
        [
            (1, "a"),
            (2, "b"),  # null differs to 'b' for id=2
            (3, "c"),
        ],
        ["id", "value"],
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id"])
    result = compare.columns_with_mismatches()
    assert result == ["value"]


def test_columns_with_mismatches_multiple_join_columns(spark_session):
    """Test columns_with_mismatches with multiple join columns."""
    df1 = spark_session.createDataFrame(
        [(1, "a", 10, 100), (1, "b", 20, 200), (2, "a", 30, 300), (2, "b", 40, 400)],
        ["id1", "id2", "value1", "value2"],
    )
    df2 = spark_session.createDataFrame(
        [
            (1, "a", 10, 100),
            (1, "b", 25, 200),  # value1 differs for (1, 'b')
            (2, "a", 30, 305),  # value2 differs for (2, 'a')
            (2, "b", 40, 400),
        ],
        ["id1", "id2", "value1", "value2"],
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["id1", "id2"])
    result = compare.columns_with_mismatches()
    assert "id1" not in result
    assert "id2" not in result
    assert sorted(result) == ["value1", "value2"]


def test_sensitive_columns_hide(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == "*******"
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == "*******"
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == "*******"
    assert intersect_rows.loc[0, "b_df2"] == "*******"
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_hide(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])

    with pytest.raises(
        ValueError,
        match=re.escape(
            "sensitive columns are already hidden, call reveal_sensitive_columns() first"
        ),
    ):
        compare.hide_sensitive_columns(["c"])


def test_sensitive_columns_hide_reveal(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])
    compare.reveal_sensitive_columns()

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == 0
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == 0
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == 2
    assert intersect_rows.loc[0, "b_df2"] == 2
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_hide(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b"])
    compare.reveal_sensitive_columns()
    compare.hide_sensitive_columns(["b"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == "*******"
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == "*******"
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == "*******"
    assert intersect_rows.loc[0, "b_df2"] == "*******"
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_cast_lower(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["B"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == "*******"
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == "*******"
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == "*******"
    assert intersect_rows.loc[0, "b_df2"] == "*******"
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_join_columns(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["a"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    sample_mismatch = compare.sample_mismatch("a").toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "a"] == 1
    assert compare.df1.toPandas().loc[1, "a"] == 1
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == "*******"
    assert len(sample_mismatch) == 2
    assert sample_mismatch.loc[0, "a"] == "*******"
    assert sample_mismatch.loc[1, "a"] == "*******"
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_join_columns(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["a"])
    compare.reveal_sensitive_columns()

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    sample_mismatch = compare.sample_mismatch("a").toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "a"] == 1
    assert compare.df1.toPandas().loc[1, "a"] == 1
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert len(sample_mismatch) == 2
    assert sample_mismatch.sort_values("a").reset_index(drop=True).loc[0, "a"] == 1
    assert sample_mismatch.sort_values("a").reset_index(drop=True).loc[1, "a"] == 2
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_missing(spark_session):
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": "bruh", "c": 3}, {"a": 3, "b": "67", "c": 6}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": "hello", "d": 4}, {"a": 2, "b": "yo", "d": 7}]
    )
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b", "c"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == "bruh"
    assert compare.df1.toPandas().loc[1, "b"] == "67"
    assert compare.df1.toPandas().loc[0, "c"] == 3
    assert compare.df1.toPandas().loc[1, "c"] == 6
    assert compare.df2.toPandas().loc[0, "d"] == 4
    assert compare.df2.toPandas().loc[1, "d"] == 7
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 3
    assert df1_unq_rows.loc[0, "b"] == "*******"
    assert df1_unq_rows.loc[0, "c"] == "*******"
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == "*******"
    assert df2_unq_rows.loc[0, "d"] == 7
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "b_df1"] == "*******"
    assert intersect_rows.loc[0, "b_df2"] == "*******"
    assert intersect_rows.loc[0, "c_df1"] == "*******"
    assert not intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_unused(spark_session, caplog):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    with caplog.at_level(logging.WARNING):
        compare.hide_sensitive_columns(["c"])
        assert (
            "sensitive columns not found in either df1 or df2 will be ignored: ['c']"
            in caplog.text
        )

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == 0
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == 0
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == 2
    assert intersect_rows.loc[0, "b_df2"] == 2
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_reveal_empty(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns([])
    compare.reveal_sensitive_columns()

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == 0
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == 0
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == 2
    assert intersect_rows.loc[0, "b_df2"] == 2
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_hide_empty(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 1, "b": 0}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}, {"a": 2, "b": 0}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns([])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert compare.df1.toPandas().loc[0, "b"] == 2
    assert compare.df1.toPandas().loc[1, "b"] == 0
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "a"] == 1
    assert df1_unq_rows.loc[0, "b"] == 0
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "a"] == 2
    assert df2_unq_rows.loc[0, "b"] == 0
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "a_df1"] == 1
    assert intersect_rows.loc[0, "b_df1"] == 2
    assert intersect_rows.loc[0, "b_df2"] == 2
    assert intersect_rows.loc[0, "b_match"]
    # Just render the report to make sure it renders.
    compare.report()


def test_sensitive_columns_setter(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}])
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])

    # Valid setter call
    compare._set_and_validate_sensitive_columns(["b"])
    assert compare.sensitive_columns == ["b"]

    # Invalid setter call - not a list of strings
    with pytest.raises(TypeError, match="sensitive_columns must be a list of strings"):
        compare._set_and_validate_sensitive_columns([1, 2, 3])


def test_sensitive_columns_duplicates(spark_session):
    df1 = spark_session.createDataFrame([{"a": 1, "b": 2}])
    df2 = spark_session.createDataFrame([{"a": 1, "b": 2}])

    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    # Duplicate columns should raise ValueError during hide_sensitive_columns()
    with pytest.raises(ValueError, match=r"duplicate columns: {'b'}"):
        compare.hide_sensitive_columns(["b", "b"])


def test_sensitive_columns_numeric_types(spark_session):
    """Verify that hiding works for different numeric types without LossySetitemError."""
    df1 = spark_session.createDataFrame(
        [
            {"a": 1, "b": 10, "c": 1.1},
            {"a": 2, "b": 20, "c": 2.2},
        ]
    )
    df2 = spark_session.createDataFrame(
        [
            {"a": 1, "b": 10, "c": 1.1},
            {"a": 2, "b": 20, "c": 2.2},
        ]
    )

    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"])
    compare.hide_sensitive_columns(["b", "c"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert not isinstance(compare.df1.toPandas()["b"].loc[0], str)
    assert not isinstance(compare.df1.toPandas()["c"].loc[0], str)
    assert len(df1_unq_rows) == 0
    assert intersect_rows.loc[0, "b_df1"] == "*******"
    assert intersect_rows.loc[0, "b_df2"] == "*******"
    assert intersect_rows.loc[0, "c_df1"] == "*******"
    assert intersect_rows.loc[0, "c_df2"] == "*******"


def test_sensitive_columns_numeric_types_with_tolerance(spark_session):
    """Verify that hiding works for different numeric types with tolerance."""
    df1 = spark_session.createDataFrame(
        [
            {"a": 1, "b": 10, "c": 1.1},
            {"a": 2, "b": 20, "c": 2.1},
        ]
    )
    df2 = spark_session.createDataFrame(
        [
            {"a": 1, "b": 10, "c": 1.2},
            {"a": 3, "b": 21, "c": 2.1},
        ]
    )

    compare = SparkSQLCompare(spark_session, df1, df2, join_columns=["a"], abs_tol=0.1)
    compare.hide_sensitive_columns(["b", "c"])

    df1_unq_rows = compare.df1_unq_rows.toPandas().reset_index(drop=True)
    df2_unq_rows = compare.df2_unq_rows.toPandas().reset_index(drop=True)
    intersect_rows = compare.intersect_rows.toPandas().reset_index(drop=True)

    assert not isinstance(compare.df1.toPandas()["b"].loc[0], str)
    assert not isinstance(compare.df1.toPandas()["c"].loc[0], str)
    assert len(df1_unq_rows) == 1
    assert df1_unq_rows.loc[0, "b"] == "*******"
    assert df1_unq_rows.loc[0, "c"] == "*******"
    assert len(df2_unq_rows) == 1
    assert df2_unq_rows.loc[0, "b"] == "*******"
    assert df2_unq_rows.loc[0, "c"] == "*******"
    assert len(intersect_rows) == 1
    assert intersect_rows.loc[0, "b_df1"] == "*******"
    assert intersect_rows.loc[0, "b_df2"] == "*******"
    assert intersect_rows.loc[0, "b_match"]
    assert intersect_rows.loc[0, "c_df1"] == "*******"
    assert intersect_rows.loc[0, "c_df2"] == "*******"
    assert intersect_rows.loc[0, "c_match"]


def test_forbid_case_sensitive_columns(spark_session):
    """Test error case for case sensitive columns in dataframes."""
    df1 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "B": 1}, {"a": 3, "b": 1, "B": 0}]
    )
    df2 = spark_session.createDataFrame(
        [{"a": 1, "b": 2, "B": 2}, {"a": 2, "b": 0, "B": 0}]
    )

    with pytest.raises(
        ValueError,
        match=r"df1 has columns that differ only by case: \{(?:'b', 'B'|'B', 'b')\}. "
        "Spark strongly discourages use of case sensitive column names. "
        "Rename columns to be unique regardless of case. "
        "See: https://spark.apache.org/docs/latest/api/python/tutorial/"
        "pandas_on_spark/best_practices.html#do-not-use-duplicated-column-names",
    ):
        SparkSQLCompare(
            spark_session,
            df1,
            df2,
            join_columns=["a"],
            cast_column_names_lower=False,
        )


def test_unq_rows_clean_columns_regression_288(spark_session):
    """Regression test for #288: df1_unq_rows and df2_unq_rows should have the
    original column names without _df1/_df2 suffixes and without leaking the
    internal _merge_left/_merge_right indicator columns.
    """
    pdf1 = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "a": [2, 3, 2, 3, 2],
            "b": ["a", "b", "c", "d", ""],
        }
    )
    pdf2 = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "a": [2, 3, 2, 3, 2, np.nan],
            "b": ["a", "b", "c", "d", "", None],
        }
    )
    df1 = spark_session.createDataFrame(pdf1)
    df2 = spark_session.createDataFrame(pdf2)
    compare = SparkSQLCompare(spark_session, df1, df2, join_columns="id")

    # df2 has an extra row (id=6) only in df2
    assert compare.df2_unq_rows.count() == 1
    # Columns should match df2's original schema, no _df2 suffixes, no _merge_right leak
    assert set(compare.df2_unq_rows.columns) == set(df2.columns)
    assert "_merge_right" not in compare.df2_unq_rows.columns
    assert "_merge_left" not in compare.df2_unq_rows.columns

    # df1_unq_rows is empty here but should still have a clean schema
    assert compare.df1_unq_rows.count() == 0
    assert set(compare.df1_unq_rows.columns) == set(df1.columns)
    assert "_merge_right" not in compare.df1_unq_rows.columns
    assert "_merge_left" not in compare.df1_unq_rows.columns


def _wide_frames(spark_session, num_cols, num_rows=20):
    rng = np.random.default_rng(0)
    data1 = {"id": np.arange(num_rows)}
    data2 = {"id": np.arange(num_rows)}
    for i in range(num_cols):
        values = rng.random(num_rows)
        data1[f"c{i}"] = values
        data2[f"c{i}"] = values + (rng.random(num_rows) > 0.5) * 0.1
    return (
        spark_session.createDataFrame(pd.DataFrame(data1)),
        spark_session.createDataFrame(pd.DataFrame(data2)),
    )


def _count_jobs(spark_session, func):
    if is_spark_connect_object(spark_session):
        pytest.skip("Spark Connect sessions have no SparkContext status tracker")
    tracker = spark_session.sparkContext.statusTracker()
    group = f"datacompy-job-count-{uuid.uuid4()}"
    spark_session.sparkContext.setJobGroup(group, group)
    try:
        func()
    finally:
        spark_session.sparkContext.setLocalProperty("spark.jobGroup.id", None)
    return len(tracker.getJobIdsForGroup(group))


def test_intersect_compare_job_count_does_not_grow_with_columns(spark_session):
    """Column statistics are gathered in one aggregation, not per column."""
    small1, small2 = _wide_frames(spark_session, 2)
    wide1, wide2 = _wide_frames(spark_session, 30)

    small_jobs = _count_jobs(
        spark_session, lambda: SparkSQLCompare(spark_session, small1, small2, "id")
    )
    wide_jobs = _count_jobs(
        spark_session, lambda: SparkSQLCompare(spark_session, wide1, wide2, "id")
    )
    assert small_jobs > 0
    assert wide_jobs == small_jobs


def test_intersect_compare_stats_match_per_column_helpers(spark_session):
    """The batched column statistics agree with the standalone helpers."""
    schema = StructType(
        [
            StructField("id", IntegerType()),
            StructField("ints", IntegerType()),
            StructField("floats", DoubleType()),
            StructField("strs", StringType()),
            StructField("flags", BooleanType()),
            StructField("dates", DateType()),
            StructField("arrs", ArrayType(IntegerType())),
        ]
    )
    df1 = spark_session.createDataFrame(
        [
            (1, 1, 1.5, "a", True, datetime(2024, 1, 1).date(), [1, 2]),
            (2, None, 2.0, "b", None, None, [3]),
            (3, 5, None, None, False, datetime(2024, 1, 3).date(), None),
            (4, 7, None, "d", True, datetime(2024, 1, 4).date(), [4]),
            (5, 9, float("nan"), "e", True, datetime(2024, 1, 5).date(), []),
        ],
        schema,
    )
    df2 = spark_session.createDataFrame(
        [
            (1, 1, 1.25, "a", True, datetime(2024, 1, 1).date(), [1, 2]),
            (2, 4, 2.0, "B", True, datetime(2024, 1, 2).date(), [3]),
            (3, None, 3.0, "c", False, None, [9]),
            (4, 10, 4.0, None, None, datetime(2024, 1, 4).date(), [4]),
            (6, 0, 0.0, "f", False, None, None),
        ],
        schema,
    )

    compare = SparkSQLCompare(spark_session, df1, df2, "id", abs_tol=0.3)
    intersect = compare.intersect_rows
    stats = {s["column"]: s for s in compare.column_stats}

    assert stats["id"]["match_cnt"] == 4
    for column in ["ints", "floats", "strs", "flags", "dates", "arrs"]:
        col_1, col_2 = f"{column}_df1", f"{column}_df2"
        expected_match = intersect.filter(col(f"{column}_match") == True).count()  # noqa: E712
        assert stats[column]["match_cnt"] == expected_match, column
        assert stats[column]["unequal_cnt"] == 4 - expected_match, column
        assert stats[column]["max_diff"] == calculate_max_diff(
            intersect, col_1, col_2
        ), column
        assert stats[column]["null_diff"] == calculate_null_diff(
            intersect, col_1, col_2
        ), column

    assert np.isclose(stats["ints"]["max_diff"], 3)
    assert stats["ints"]["null_diff"] == 2
    assert np.isclose(stats["floats"]["max_diff"], 0.25)
    assert stats["floats"]["null_diff"] == 2
    assert stats["strs"]["null_diff"] == 2
    assert stats["arrs"]["max_diff"] == 0
    assert stats["arrs"]["null_diff"] == 1
    assert stats["dates"]["max_diff"] == 0
    assert stats["dates"]["null_diff"] == 2


def test_compare_date_columns(spark_session):
    """DATE columns compare without casting them to double (rejected by Spark 4)."""
    schema = StructType(
        [StructField("id", IntegerType()), StructField("d", DateType())]
    )
    df1 = spark_session.createDataFrame(
        [(1, datetime(2024, 1, 1).date()), (2, datetime(2024, 1, 2).date())], schema
    )
    df2 = spark_session.createDataFrame(
        [(1, datetime(2024, 1, 1).date()), (2, datetime(2024, 1, 9).date())], schema
    )
    compare = SparkSQLCompare(spark_session, df1, df2, "id")
    stats = {s["column"]: s for s in compare.column_stats}
    assert stats["d"]["match_cnt"] == 1
    assert stats["d"]["max_diff"] == 0
    assert calculate_max_diff(compare.intersect_rows, "d_df1", "d_df2") == 0
    assert not compare.matches()


def test_intersect_compare_stats_with_no_overlapping_rows(spark_session):
    df1 = spark_session.createDataFrame(pd.DataFrame({"id": [1, 2], "a": [1.0, 2.0]}))
    df2 = spark_session.createDataFrame(pd.DataFrame({"id": [3, 4], "a": [1.0, 2.0]}))
    compare = SparkSQLCompare(spark_session, df1, df2, "id")
    stats = {s["column"]: s for s in compare.column_stats}
    assert stats["a"]["match_cnt"] == 0
    assert stats["a"]["unequal_cnt"] == 0
    assert stats["a"]["max_diff"] == 0
    assert stats["a"]["null_diff"] == 0
    assert stats["id"]["match_cnt"] == 0


def test_calculate_null_diff(spark_session):
    df = spark_session.createDataFrame(
        pd.DataFrame(
            {"a": [1.0, None, 3.0, None, 5.0], "b": [1.0, 2.0, None, None, 5.0]}
        )
    )
    assert calculate_null_diff(df, "a", "b") == 2
    assert calculate_null_diff(df.limit(0), "a", "b") == 0


@pytest.mark.parametrize("column", ["arr", "m", "st", "bin", "iv", "ntz", "d"])
def test_calculate_max_diff_uncastable_types(spark_session, column):
    """Types TRY_CAST cannot turn into a double default to 0, alone or mixed."""
    df = spark_session.sql(
        "SELECT array(1, 2) AS arr, map('a', 1) AS m, named_struct('a', 1) AS st, "
        "CAST('ab' AS BINARY) AS bin, INTERVAL 1 DAY AS iv, "
        "TIMESTAMP_NTZ'2024-01-01 00:00:00' AS ntz, DATE'2024-01-01' AS d, "
        "1.5D AS dbl, 2 AS i"
    )
    assert calculate_max_diff(df, column, column) == 0
    assert calculate_max_diff(df, column, "i") == 0
    assert calculate_max_diff(df, "dbl", column) == 0
    assert np.isclose(calculate_max_diff(df, "dbl", "i"), 0.5)


def test_symmetric_tolerance(spark_session):
    df1 = spark_session.createDataFrame([(1, 100.0), (2, 1.0)], ["id", "value"])
    df2 = spark_session.createDataFrame([(1, 101.005), (2, 1.0)], ["id", "value"])

    # By default the relative tolerance is scaled by df2's values, so swapping
    # the dataframes changes the result.
    assert SparkSQLCompare(spark_session, df1, df2, ["id"], rel_tol=0.01).matches()
    assert not SparkSQLCompare(spark_session, df2, df1, ["id"], rel_tol=0.01).matches()

    for left, right in [(df1, df2), (df2, df1)]:
        compare = SparkSQLCompare(
            spark_session, left, right, ["id"], rel_tol=0.01, symmetric_tolerance=True
        )
        assert compare.matches()
