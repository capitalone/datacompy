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

"""Numeric Comparator Class."""

import decimal
import logging
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from datacompy.comparator.base import BaseComparator

NUMERIC_PANDAS_TYPES = [
    "floating",
    "integer",
    "decimal",
]

LOG = logging.getLogger(__name__)


def _symmetric_isclose(col1: Any, col2: Any, rtol: float, atol: float) -> np.ndarray:
    """Compare numeric arrays using the symmetric ``math.isclose`` tolerance rule."""
    left = np.asarray(col1)
    right = np.asarray(col2)
    if left.dtype.kind in "iu" or right.dtype.kind in "iu":
        left = left.astype(np.float64)
        right = right.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        difference = np.abs(left - right)
        tolerance = np.maximum(atol, rtol * np.maximum(np.abs(left), np.abs(right)))
        both_finite_and_close = (
            np.isfinite(left) & np.isfinite(right) & (difference <= tolerance)
        )
        result: np.ndarray = (
            (left == right) | (np.isnan(left) & np.isnan(right)) | both_finite_and_close
        )
    return result


def _isclose(
    col1: Any, col2: Any, rtol: float, atol: float, symmetric: bool = False
) -> np.ndarray:
    """Compare numeric arrays within tolerance.

    By default this follows ``np.isclose``: ``|a - b| <= atol + rtol * |b|``,
    which depends on the order of the arguments. With ``symmetric=True`` it
    follows ``math.isclose``: ``|a - b| <= max(rtol * max(|a|, |b|), atol)``.
    """
    if symmetric:
        return _symmetric_isclose(col1, col2, rtol=rtol, atol=atol)
    result: np.ndarray = np.isclose(col1, col2, rtol=rtol, atol=atol, equal_nan=True)
    return result


def decimal_comparator():
    """Check equality with decimal(X, Y) types.

    Otherwise treated as the string "decimal".
    """

    class DecimalComparator(str):
        def __eq__(self, other):
            return len(other) >= 7 and other[0:7] == "decimal"

    return DecimalComparator("decimal")


# Optional Spark dependencies
try:
    import pyspark as ps

    from datacompy.comparator.utility import (
        get_spark_column_dtypes,
        get_spark_functions,
    )

    NUMERIC_PYSPARK_TYPES = [
        "tinyint",
        "smallint",
        "int",
        "bigint",
        "float",
        "double",
        decimal_comparator(),
    ]
    SPARK_INTEGER_TYPES = {"tinyint", "smallint", "int", "bigint"}
except ImportError:
    ps = None
    NUMERIC_PYSPARK_TYPES = None
    SPARK_INTEGER_TYPES = None

# Optional Snowflake dependencies
try:
    import snowflake.snowpark as sp
    import snowflake.snowpark.functions as spf
    import snowflake.snowpark.types as spt

    from datacompy.comparator.utility import get_snowflake_column_dtypes

    NUMERIC_SNOWFLAKE_TYPES = {
        "tinyint",
        "smallint",
        "int",
        "bigint",
        "double",
        "decimal",
        "float",
    }
except ImportError:
    sp = None
    spf = None
    spt = None
    NUMERIC_SNOWFLAKE_TYPES = None


class PolarsNumericComparator(BaseComparator):
    """Comparator for numeric columns in Polars.

    Parameters
    ----------
    rtol : float
        The relative tolerance to use for comparison.
    atol : float
        The absolute tolerance to use for comparison.
    """

    def compare(
        self,
        col1: pl.Expr,
        col2: pl.Expr,
        dtype1: pl.DataType,
        dtype2: pl.DataType,
        rtol=1e-5,
        atol=1e-8,
        symmetric: bool = False,
    ) -> pl.Expr | None:
        """
        Compare two Polars column for approximate equality within specified tolerances `rtol` and `atol`.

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
        rtol : float, optional
            The relative tolerance to use for comparison. Default is 1e-5.
        atol : float, optional
            The absolute tolerance to use for comparison. Default is 1e-8.
        symmetric : bool, optional
            Use symmetric ``math.isclose`` semantics,
            ``|a - b| <= max(rtol * max(|a|, |b|), atol)``, so the result does not
            depend on the order of the columns. Default is False.

        Returns
        -------
        pl.Expr
            A Polars column of booleans indicating whether the values in `col1` and `col2`
            are approximately equal within the given tolerances.
        None
            if the columns are not comparable.

        Notes
        -----
        - The comparison uses ``np.isclose`` semantics for approximate equality,
          or symmetric ``math.isclose`` semantics when ``symmetric=True``.
        - Numeric values are cast to ``Float64`` before comparing, except integer
          columns with zero tolerances, which use ``eq_missing`` to avoid float
          precision loss above ``2**53``.
        - If either dtype is not numeric, ``None`` is returned.
        """
        if dtype1.is_numeric() and dtype2.is_numeric():
            exact_types = (dtype1.is_integer() and dtype2.is_integer()) or (
                isinstance(dtype1, pl.Decimal) and isinstance(dtype2, pl.Decimal)
            )
            if exact_types and not rtol and not atol:
                # isclose semantics compares as floats, which can't tell integers apart above 2**53
                return col1.eq_missing(col2)

            cast1 = col1.cast(pl.Float64, strict=False).fill_nan(None)
            cast2 = col2.cast(pl.Float64, strict=False).fill_nan(None)

            # Avoid building the tolerance expression for the common exact comparison case.
            exact = cast1.eq_missing(cast2)
            if not rtol and not atol:
                return exact

            if symmetric:
                tolerance = pl.max_horizontal(
                    pl.lit(float(atol)),
                    rtol * pl.max_horizontal(cast1.abs(), cast2.abs()),
                )
            else:
                tolerance = atol + rtol * cast2.abs()

            # Only apply the tolerance to finite values. Exact comparison
            # handles equal infinities, NaNs, and nulls.
            isclose = (
                cast1.is_finite()
                & cast2.is_finite()
                & ((cast1 - cast2).abs() <= tolerance)
            )
            return (exact | isclose).fill_null(False)

        return None


class PandasNumericComparator(BaseComparator):
    """Comparator for numeric columns in Pandas.

    Parameters
    ----------
    rtol : float
        The relative tolerance to use for comparison.
    atol : float
        The absolute tolerance to use for comparison.
    """

    def compare(
        self,
        col1: pd.Series,
        col2: pd.Series,
        rtol=1e-5,
        atol=1e-8,
        symmetric: bool = False,
    ) -> pd.Series | None:
        """
        Compare two Pandas Series for approximate equality within specified tolerances  `rtol` and `atol`.

        Parameters
        ----------
        col1 : pd.Series
            The first Pandas Series to compare.
        col2 : pd.Series
            The second Pandas Series to compare.
        rtol : float, optional
            The relative tolerance to use for comparison. Default is 1e-5.
        atol : float, optional
            The absolute tolerance to use for comparison. Default is 1e-8.
        symmetric : bool, optional
            Use symmetric ``math.isclose`` tolerance semantics,
            ``|a - b| <= max(rtol * max(|a|, |b|), atol)``, instead of the default
            ``np.isclose`` semantics, ``|a - b| <= atol + rtol * |b|``, which
            depend on the order of the columns. Default is False.

        Returns
        -------
        pd.Series
            A Pandas Series of booleans indicating whether the values in `col1` and `col2`
            are approximately equal within the given tolerances.
        None
            if the columns are not comparable.

        Notes
        -----
        - The comparison uses `np.isclose` (or `math.isclose` semantics when
          ``symmetric=True``) to check for approximate equality, except
          when both columns are integer types or both hold decimals with zero
          tolerance, where values are compared exactly because float64 cannot
          distinguish integers above 2**53 or decimals past about 15 significant
          digits.
        - If the series cannot be directly compared due to numeric type mismatches,
          If casting fails, a series of `False` values is returned.
        - If the Series shapes do not match, and neither type is numeric a `None`
          values is returned.
        """
        if col1.shape != col2.shape:
            return None

        inferred1 = pd.api.types.infer_dtype(col1, skipna=True)
        inferred2 = pd.api.types.infer_dtype(col2, skipna=True)
        if inferred1 in NUMERIC_PANDAS_TYPES and inferred2 in NUMERIC_PANDAS_TYPES:
            both_integer = pd.api.types.is_integer_dtype(
                col1.dtype
            ) and pd.api.types.is_integer_dtype(col2.dtype)
            both_decimal = inferred1 == "decimal" and inferred2 == "decimal"
            if (both_integer or both_decimal) and not rtol and not atol:
                # np.isclose compares as floats, which can't tell integers apart above
                # 2**53 or decimals apart past about 15 significant digits
                try:
                    both_null = col1.isna().to_numpy() & col2.isna().to_numpy()
                    equal = pd.array(col1.array == col2.array, dtype="boolean")
                    return pd.Series(
                        equal.fillna(False).to_numpy(dtype=bool) | both_null
                    )
                except decimal.InvalidOperation:
                    # a signaling Decimal("sNaN") can't be compared, so fall back below
                    pass
            try:
                return pd.Series(
                    _isclose(col1, col2, rtol=rtol, atol=atol, symmetric=symmetric)
                )
            except (TypeError, decimal.InvalidOperation):
                # comparing Decimal("NaN") raises InvalidOperation, so fall back to floats
                try:
                    return pd.Series(
                        _isclose(
                            col1.astype(float),
                            col2.astype(float),
                            rtol=rtol,
                            atol=atol,
                            symmetric=symmetric,
                        )
                    )
                except Exception:
                    return pd.Series(False, index=col1.index)
        else:
            return None


class SparkNumericComparator(BaseComparator):
    """Comparator for numeric columns in PySpark.

    Parameters
    ----------
    rtol : float
        The relative tolerance to use for comparison.
    atol : float
        The absolute tolerance to use for comparison.

    """

    def compare(
        self,
        dataframe: "ps.sql.DataFrame",
        col1: str,
        col2: str,
        rtol=1e-5,
        atol=1e-8,
        symmetric: bool = False,
    ) -> "ps.sql.Column | None":
        """
        Compare two columns in a PySpark DataFrame for approximate equality within specified tolerances `rtol` and `atol`.

        Parameters
        ----------
        dataframe : pyspark.sql.DataFrame
            The PySpark DataFrame containing the columns to compare.
        col1 : str
            The name of the first column to compare.
        col2 : str
            The name of the second column to compare.
        rtol : float, optional
            The relative tolerance to use for comparison. Default is 1e-5.
        atol : float, optional
            The absolute tolerance to use for comparison. Default is 1e-8.
        symmetric : bool, optional
            Use symmetric ``math.isclose`` tolerance semantics,
            ``|a - b| <= max(rtol * max(|a|, |b|), atol)``, instead of the default
            ``np.isclose`` semantics, ``|a - b| <= atol + rtol * |b|``, which
            depend on the order of the columns. Default is False.

        Returns
        -------
        pyspark.sql.Column
            A PySpark Column containing boolean values indicating whether the values in
            `col_1` and `col_2` are approximately equal within the given tolerances.
        None
            if the columns are not comparable.

        Notes
        -----
        - The comparison uses PySpark SQL functions to check for approximate equality.
        - Null-safe equality (`eqNullSafe`) is used to handle null values.
        - If either column contains NaN values, they are handled explicitly to avoid
          incorrect comparisons.
        """
        psf = get_spark_functions(dataframe)
        base_dtype, compare_dtype = get_spark_column_dtypes(dataframe, col1, col2)
        base_numeric_type = any(base_dtype.startswith(t) for t in NUMERIC_PYSPARK_TYPES)
        compare_numeric_type = any(
            compare_dtype.startswith(t) for t in NUMERIC_PYSPARK_TYPES
        )
        if (base_numeric_type) and (compare_numeric_type):
            # Cast integer types to double to avoid ANSI-mode overflow on subtraction
            # and to prevent isnan() being called on non-float types.
            col1_expr = (
                psf.col(col1).cast("double")
                if base_dtype in SPARK_INTEGER_TYPES
                else psf.col(col1)
            )
            col2_expr = (
                psf.col(col2).cast("double")
                if compare_dtype in SPARK_INTEGER_TYPES
                else psf.col(col2)
            )
            if symmetric:
                # an inf or NaN tolerance would let inf match any value, so leave the
                # tolerance null when the difference is not finite
                tolerance = psf.when(
                    psf.abs(col1_expr - col2_expr) < psf.lit(float("inf")),
                    psf.greatest(
                        psf.lit(atol),
                        psf.lit(rtol)
                        * psf.greatest(psf.abs(col1_expr), psf.abs(col2_expr)),
                    ),
                )
            else:
                tolerance = psf.lit(atol) + (psf.lit(rtol) * psf.abs(col2_expr))
            col1_can_be_nan = base_dtype in {"float", "double"}
            col2_can_be_nan = compare_dtype in {"float", "double"}
            try:
                nan_col1 = psf.isnan(col1_expr) if col1_can_be_nan else psf.lit(False)
                nan_col2 = psf.isnan(col2_expr) if col2_can_be_nan else psf.lit(False)
                return (
                    psf.when(nan_col1 & nan_col2, psf.lit(True))  # NaN == NaN
                    .when(
                        nan_col1 | nan_col2, psf.lit(False)
                    )  # NaN != real, real != NaN
                    .when(
                        psf.col(col1).eqNullSafe(psf.col(col2)), psf.lit(True)
                    )  # NULL-safe equality
                    .when(
                        psf.abs(col1_expr - col2_expr) <= tolerance,
                        psf.lit(True),  # within tolerance
                    )
                    .otherwise(psf.lit(False))
                )
            except Exception:
                return psf.lit(False)
        else:
            return None


class SnowflakeNumericComparator(BaseComparator):
    """Comparator for numeric columns in Snowflake.

    Parameters
    ----------
    rtol : float
        The relative tolerance to use for comparison.
    atol : float
        The absolute tolerance to use for comparison.

    """

    def compare(
        self,
        dataframe: "sp.DataFrame",
        col1: str,
        col2: str,
        col_match: str,
        rtol=1e-5,
        atol=1e-8,
        symmetric: bool = False,
    ) -> "sp.DataFrame | None":
        """
        Compare two columns in a Snowpark DataFrame for approximate equality within specified tolerances `rtol` and `atol`.

        Parameters
        ----------
        dataframe : snowflake.snowpark.DataFrame
            The Snowpark DataFrame containing the columns to compare.
        col1 : str
            The name of the first column to compare.
        col2 : str
            The name of the second column to compare.
        col_match : str
            The name of the output column that will store the comparison results.
        rtol : float, optional
            The relative tolerance to use for comparison. Default is 1e-5.
        atol : float, optional
            The absolute tolerance to use for comparison. Default is 1e-8.
        symmetric : bool, optional
            Use symmetric ``math.isclose`` tolerance semantics,
            ``|a - b| <= max(rtol * max(|a|, |b|), atol)``, instead of the default
            ``np.isclose`` semantics, ``|a - b| <= atol + rtol * |b|``, which
            depend on the order of the columns. Default is False.

        Returns
        -------
        snowflake.snowpark.DataFrame
            A Snowpark DataFrame with an additional column (`col_match`) containing
            boolean values indicating whether the values in `col1` and `col2` are
            approximately equal within the given tolerances.
        None
            If the type conditions are not met.

        Notes
        -----
        - The comparison uses Snowpark SQL functions to check for approximate equality.
        - Null-safe equality (`eqNullSafe`) is used to handle null values.
        - If either column contains null values, they are handled explicitly to avoid
          incorrect comparisons.
        """
        base_dtype, compare_dtype = get_snowflake_column_dtypes(dataframe, col1, col2)
        base_numeric_type = any(
            base_dtype.startswith(t) for t in NUMERIC_SNOWFLAKE_TYPES
        )
        compare_numeric_type = any(
            compare_dtype.startswith(t) for t in NUMERIC_SNOWFLAKE_TYPES
        )
        if (base_numeric_type) and (compare_numeric_type):
            if symmetric:
                # float literals keep GREATEST from coercing the tolerance to an
                # integer type when atol is an int such as 0. An inf or NaN tolerance
                # would let inf and NaN match any value, so leave the tolerance null
                # when the difference is not finite
                tolerance: sp.Column = spf.when(
                    spf.abs(spf.col(col1) - spf.col(col2)) < spf.lit(float("inf")),
                    spf.greatest(
                        spf.lit(float(atol)),
                        spf.lit(float(rtol))
                        * spf.greatest(spf.abs(spf.col(col1)), spf.abs(spf.col(col2))),
                    ),
                )
            else:
                tolerance = spf.lit(atol) + (spf.lit(rtol) * spf.abs(spf.col(col2)))
            try:
                return dataframe.withColumn(
                    col_match,
                    spf.when(
                        (spf.col(col1).eqNullSafe(spf.col(col2)))
                        | (spf.abs(spf.col(col1) - spf.col(col2)) <= tolerance),
                        # corner case of col1 != null and col2 == null returns True incorrectly
                        spf.when(
                            (spf.is_null(spf.col(col1)) == False)  # noqa: E712
                            & (spf.is_null(spf.col(col2)) == True),  # noqa: E712
                            spf.lit(False),
                        ).otherwise(spf.lit(True)),
                    ).otherwise(spf.lit(False)),
                )
            except Exception:
                return dataframe.withColumn(col_match, spf.lit(False))
        else:
            return None
