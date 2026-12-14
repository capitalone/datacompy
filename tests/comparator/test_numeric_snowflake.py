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

import pytest

pytest.importorskip("snowflake.snowpark")

import snowflake.snowpark as sf
from datacompy.comparator.numeric import SnowflakeNumericComparator

pytestmark = pytest.mark.snowflake

# tests for SnowflakeNumericComparator


def test_snowflake_numeric_comparator_exact_match(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame(
        [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)], ["col1", "col2"]
    )
    result = df.withColumn(
        "col_match", comparator.compare(dataframe=df, col1="col1", col2="col2")
    )
    assert result.select(["col_match"]).collect() == [
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
    ]


def test_snowflake_numeric_comparator_approximate_match(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame(
        [(1.0, 1.001), (2.0, 2.002), (3.0, 3.003)], ["col1", "col2"]
    )
    result = df.withColumn(
        "col_match",
        comparator.compare(
            dataframe=df,
            col1="col1",
            col2="col2",
            rtol=1e-3,
            atol=1e-3,
        ),
    )
    assert result.select(["col_match"]).collect() == [
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
    ]


def test_snowflake_numeric_comparator_type_casting(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame(
        [(1, 1.0), (2, 2.0), (3, 3.0)], ["col1", "col2"]
    )
    result = df.withColumn(
        "col_match", comparator.compare(dataframe=df, col1="col1", col2="col2")
    )
    assert result.select(["col_match"]).collect() == [
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
    ]


def test_snowflake_numeric_comparator_nan_handling(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame(
        [(1.0, 1.0), (float("nan"), float("nan")), (3.0, 3.0)], ["col1", "col2"]
    )
    result = df.withColumn(
        "col_match", comparator.compare(dataframe=df, col1="col1", col2="col2")
    )
    assert result.select(["col_match"]).collect() == [
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=True),
    ]


def test_snowflake_numeric_comparator_mismatch(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame(
        [(1.0, 1.0), (2.0, 2.5), (3.0, 3.0)], ["col1", "col2"]
    )
    result = df.withColumn(
        "col_match", comparator.compare(dataframe=df, col1="col1", col2="col2")
    )
    assert result.select(["col_match"]).collect() == [
        sf.Row(COL_MATCH=True),
        sf.Row(COL_MATCH=False),
        sf.Row(COL_MATCH=True),
    ]


def test_snowflake_numeric_comparator_error_handling(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame(
        [("a", "x"), ("b", "y"), ("c", "z")], ["col1", "col2"]
    )  # Invalid type for numeric comparison
    result = comparator.compare(dataframe=df, col1="col1", col2="col2")
    assert result is None


def test_snowflake_numeric_comparator_tolerance_order(snowflake_session):
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame([(100.0, 101.005)], ["col1", "col2"])

    def matches(col1, col2, symmetric):
        result = df.withColumn(
            "col_match",
            comparator.compare(
                dataframe=df,
                col1=col1,
                col2=col2,
                rtol=0.01,
                atol=0,
                symmetric=symmetric,
            ),
        )
        return result.select(["col_match"]).collect()[0]["COL_MATCH"]

    # np.isclose semantics depend on the order of the columns
    assert matches("col1", "col2", symmetric=False)
    assert not matches("col2", "col1", symmetric=False)
    # math.isclose semantics do not
    assert matches("col1", "col2", symmetric=True)
    assert matches("col2", "col1", symmetric=True)


def test_snowflake_numeric_comparator_symmetric_is_stricter(snowflake_session):
    # the symmetric rule takes the larger tolerance instead of adding them, so
    # with both set it can reject a pair the default accepts
    comparator = SnowflakeNumericComparator()
    df = snowflake_session.createDataFrame([(1.0, 1.015)], ["col1", "col2"])

    def matches(symmetric):
        result = df.withColumn(
            "col_match",
            comparator.compare(
                dataframe=df,
                col1="col1",
                col2="col2",
                rtol=0.01,
                atol=0.01,
                symmetric=symmetric,
            ),
        )
        return result.select(["col_match"]).collect()[0]["COL_MATCH"]

    assert matches(symmetric=False)
    assert not matches(symmetric=True)


@pytest.mark.parametrize("tolerance", [0.0, 0.01])
def test_snowflake_numeric_comparator_symmetric_infinity(snowflake_session, tolerance):
    # an inf or NaN tolerance must not let inf or NaN match any value
    comparator = SnowflakeNumericComparator()
    inf = float("inf")
    nan = float("nan")
    df = snowflake_session.createDataFrame(
        [
            (1, inf, 5.0),
            (2, inf, -inf),
            (3, 5.0, inf),
            (4, nan, 5.0),
            (5, 5.0, nan),
            (6, inf, inf),
            (7, 1.0, 1.0),
        ],
        ["id", "col1", "col2"],
    )
    result = df.withColumn(
        "col_match",
        comparator.compare(
            dataframe=df,
            col1="col1",
            col2="col2",
            rtol=tolerance,
            atol=tolerance,
            symmetric=True,
        ),
    )
    collected = result.sort("id").select(["col_match"]).collect()
    assert [row["COL_MATCH"] for row in collected] == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
