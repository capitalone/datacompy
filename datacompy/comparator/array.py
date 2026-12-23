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

"""Array Like Comparator Class."""

import logging
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from datacompy.comparator.base import BaseComparator

LOG = logging.getLogger(__name__)

POLARS_ARRAY_TYPE = ["List", "Array"]

try:
    import pyspark as ps

    from datacompy.comparator.utility import (
        get_spark_column_dtypes,
        get_spark_functions,
    )
except ImportError:
    ps = None

try:
    import snowflake.snowpark as sp
    import snowflake.snowpark.functions as spf
    import snowflake.snowpark.types as spt

    from datacompy.comparator.utility import get_snowflake_column_dtypes

except ImportError:
    sp = None
    spf = None
    spt = None


class PandasArrayLikeComparator(BaseComparator):
    """Comparator for array-like columns in Pandas."""

    def compare(self, col1: pd.Series, col2: pd.Series) -> pd.Series | None:
        """
        Compare two array like columns for equality.

        Parameters
        ----------
        col1 : pd.Series
            The first Pandas Series to compare.
        col2 : pd.Series
            The second Pandas Series to compare.

        Returns
        -------
        pd.Series
            A Pandas Series of booleans indicating whether the values in `col1` and `col2`
            are equal. Two nulls are equal.
        None
            if the columns are not comparable.
        """
        if col1.shape != col2.shape:
            return None

        if (
            pd.api.types.infer_dtype(col1).startswith("mixed")
            or pd.api.types.infer_dtype(col2).startswith("mixed")
        ) and (
            all(_is_array_or_null(item) for item in col1)
            and all(_is_array_or_null(item) for item in col2)
        ):
            temp_df = pd.DataFrame({"col1": col1, "col2": col2})
            equal = [
                _array_equal(left, right)
                for left, right in zip(temp_df["col1"], temp_df["col2"], strict=True)
            ]
            return pd.Series(equal, index=temp_df.index, dtype=bool)
        else:
            return None


def _is_null(item: Any) -> bool:
    """Check for a missing value, as opposed to an array like that holds some."""
    return pd.api.types.is_scalar(item) and bool(pd.isna(item))


def _is_array_or_null(item: Any) -> bool:
    """Check that a value is array like, or missing."""
    return isinstance(item, list | np.ndarray) or _is_null(item)


def _array_equal(left: Any, right: Any) -> bool:
    """Compare two array like values, treating NaN as equal where supported.

    Two nulls are equal, and a null never equals an array like value.
    """
    if _is_null(left) or _is_null(right):
        return _is_null(left) and _is_null(right)
    try:
        return bool(np.array_equal(left, right, equal_nan=True))
    except TypeError:
        # equal_nan needs isnan, which is not defined for strings or objects.
        return bool(np.array_equal(left, right))


class PolarsArrayLikeComparator(BaseComparator):
    """Comparator for array-like columns in Polars."""

    def compare(
        self,
        col1: pl.Expr,
        col2: pl.Expr,
        dtype1: pl.DataType,
        dtype2: pl.DataType,
    ) -> pl.Expr | None:
        """
        Compare two array like columns for equality.

        Parameters
        ----------
        col1 : pl.Expr
            The first Polars column to compare.
        col2 : pl.Expr
            The second Polars column to compare.
        dtype1 : pl.DataType
            The data type of the first column.
        dtype2 : pl.DataType
            The data type of the second column.

        Returns
        -------
        pl.Expr
            A Polars column of booleans indicating whether the values in `col1` and `col2`
            are equal.
        None
            if the columns are not comparable.
        """
        if (
            str(dtype1.base_type()) in POLARS_ARRAY_TYPE
            and str(dtype2.base_type()) in POLARS_ARRAY_TYPE
        ):
            # For Polars list comparison, we can use the eq_missing operator
            # which handles null values correctly
            return col1.eq_missing(col2)
        else:
            return None


class SparkArrayLikeComparator(BaseComparator):
    """Comparator for array-like columns in PySpark."""

    def compare(
        self, dataframe: "ps.sql.DataFrame", col1: str, col2: str
    ) -> "ps.sql.Column | None":
        """
        Compare two array like columns for equality.

        Parameters
        ----------
        dataframe: pyspark.sql.DataFrame
            DataFrame to do comparison on
        col_1 : str
            The first column to look at
        col_2 : str
            The second column

        Returns
        -------
        pyspark.sql.Column
            A PySpark Column containing boolean values indicating whether the values in
            `col_1` and `col_2` are equal.
        None
            if the columns are not comparable.
        """
        psf = get_spark_functions(dataframe)
        base_dtype, compare_dtype = get_spark_column_dtypes(dataframe, col1, col2)
        if base_dtype.startswith("array") and compare_dtype.startswith("array"):
            when_clause = psf.col(col1).eqNullSafe(psf.col(col2))
            return psf.when(when_clause, psf.lit(True)).otherwise(psf.lit(False))
        else:
            return None


class SnowflakeArrayLikeComparator(BaseComparator):
    """Comparator for array-like columns in Snowflake."""

    def compare(
        self, dataframe: "sp.DataFrame", col1: str, col2: str, col_match: str
    ) -> "sp.DataFrame | None":
        """
        Compare two array like columns for equality.

        Parameters
        ----------
        dataframe: snowflake.snowpark.DataFrame
            DataFrame to do comparison on
        col1 : str
            The first column to look at
        col2 : str
            The second column
        col_match : str
            The matching column denoting if the compare was a match or not

        Returns
        -------
        snowflake.snowpark.DataFrame
            A PySpark DataFrame with an additional column (`col_match`) containing
            boolean values indicating whether the values in `col1` and `col2` are
            equal.
        None
            if the columns are not comparable.
        """
        base_dtype, compare_dtype = get_snowflake_column_dtypes(dataframe, col1, col2)
        if base_dtype.startswith("array") and compare_dtype.startswith("array"):
            when_clause = spf.col(col1).eqNullSafe(spf.col(col2))
            return dataframe.withColumn(
                col_match,
                spf.when(when_clause, spf.lit(True)).otherwise(spf.lit(False)),
            )
        else:
            return None
