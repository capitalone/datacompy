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

"""String / Dates / Mixed Comparator Class."""

import logging
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from datacompy.comparator.base import BaseComparator

LOG = logging.getLogger(__name__)

# Initialize optional dependencies
ps = None
sp = None
spf = None

try:
    import pyspark as ps

    from datacompy.comparator.utility import (
        get_spark_column_dtypes,
        get_spark_functions,
    )

    PYSPARK_STRING_TYPE = {"string", "char", "varchar"}
    PYSPARK_DATE_TYPE = {"date", "timestamp"}
except ImportError:
    PYSPARK_STRING_TYPE = None
    PYSPARK_DATE_TYPE = None

try:
    import snowflake.snowpark as sp
    import snowflake.snowpark.functions as spf

    from datacompy.comparator.utility import get_snowflake_column_dtypes

    SNOWFLAKE_STRING_TYPE = {"string"}
    SNOWFLAKE_DATE_TYPE = {"date", "time", "timestamp"}

except ImportError:
    SNOWFLAKE_STRING_TYPE = None
    SNOWFLAKE_DATE_TYPE = None

DEFAULT_VALUE = "DATACOMPY_NULL"
POLARS_STRING_TYPE = {"String", "Utf8"}
POLARS_DATE_TYPE = {"Date", "Datetime"}


PANDAS_STRING_TYPE = {"string", "categorical"}
PANDAS_DATE_TYPES = {
    "datetime64",
    "datetime",
    "date",
    "timedelta64",
    "timedelta",
    "time",
    "period",
}


class PolarsStringComparator(BaseComparator):
    """Comparator for string / temporal / date columns in Polars."""

    def compare(
        self,
        col1: pl.Expr,
        col2: pl.Expr,
        dtype1: pl.DataType,
        dtype2: pl.DataType,
        ignore_space: bool = True,
        ignore_case: bool = True,
    ) -> pl.Expr | None:
        """Compare two Polars columns, taking into account optional normalization for spaces and case sensitivity.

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
        ignore_space : bool
            Whether to ignore leading and trailing whitespace when comparing strings.
        ignore_case : bool
            Whether to ignore case when comparing strings.

        Returns
        -------
        pl.Expr
            A Polars column of boolean values where each element indicates
            whether the corresponding elements in `col1` and `col2` are equal.
            Handles missing values by treating nulls as equal.
        None
            If the columns are not comparable.

        Notes
        -----
        Casting depends on the pair of dtypes:

        - String and ``Date`` / ``Datetime``: the string column is parsed with
          ``str.to_datetime(strict=False)``, so a ``Date`` matches a string
          with a midnight time component. A string that fails to parse is
          treated as null, so it matches a null and nothing else. Against a
          time zone aware ``Datetime``, strings are parsed in that column's
          time zone: strings with an offset are converted to it, and strings
          without one are read as local times in it.
        - String and String, or either side ``Null``: no cast is applied. String
          columns are normalized according to ``ignore_space`` and
          ``ignore_case`` before comparing.
        - Two ``Datetime`` columns with different time zones (including time
          zone aware versus naive): not reconciled. Every row compares as
          ``False`` unless both values are null.
        - Two temporal columns of the same base type, or ``Date`` and
          ``Datetime``: compared directly, so Polars upcasts ``Date`` to
          ``Datetime`` and aligns time units.
        - Two temporal columns of different base types (for example ``Date``
          and ``Time``): both are cast to ``String`` and compared as text.
        - Two ``Categorical`` or ``Enum`` columns (or one of each): both are
          cast to ``String`` and compared without whitespace and case
          normalization. Comparing cast labels avoids ``Enum`` category-set
          mismatches and avoids a ``StringCacheMismatchError`` on older Polars
          when ``Categorical`` columns were built without a shared string cache.
        """
        base1 = dtype1.base_type()
        base2 = dtype2.base_type()

        # if one is a string and another is a date
        if (str(base1) in POLARS_DATE_TYPE and str(base2) in POLARS_STRING_TYPE) or (
            str(base2) in POLARS_DATE_TYPE and str(base1) in POLARS_STRING_TYPE
        ):
            return polars_compare_string_and_date_columns(col1, col2, dtype1, dtype2)
        # both are strings, treating an all-null column (Null dtype, no value to signal a type)
        # as string-compatible
        elif (str(base1) in POLARS_STRING_TYPE or dtype1 == pl.Null) and (
            str(base2) in POLARS_STRING_TYPE or dtype2 == pl.Null
        ):
            if not ignore_space and not ignore_case:
                return col1.eq_missing(col2)
            col1 = polars_normalize_string_column(
                col1, dtype1, ignore_space, ignore_case
            )
            col2 = polars_normalize_string_column(
                col2, dtype2, ignore_space, ignore_case
            )
            return col1.eq_missing(col2)
        elif (dtype1.is_temporal() and dtype2.is_temporal()) or (
            base1 in (pl.Categorical, pl.Enum) and base2 in (pl.Categorical, pl.Enum)
        ):
            if (
                isinstance(dtype1, pl.Datetime)
                and isinstance(dtype2, pl.Datetime)
                and (dtype1.time_zone != dtype2.time_zone)
            ):
                return col1.is_null() & col2.is_null()
            if base1 in (pl.Categorical, pl.Enum):
                return col1.cast(pl.String).eq_missing(col2.cast(pl.String))
            if (base1 == base2) or {base1, base2} <= {pl.Date, pl.Datetime}:
                return col1.eq_missing(col2)

            return col1.cast(pl.String).eq_missing(col2.cast(pl.String))

        return None


class PandasStringComparator(BaseComparator):
    """Comparator for string / date / mixed columns in Pandas.

    Parameters
    ----------
    ignore_space : bool
        Whether to ignore leading and trailing whitespace when comparing strings.
    ignore_case : bool
        Whether to ignore case when comparing strings.
    """

    def compare(
        self,
        col1: pd.Series,
        col2: pd.Series,
        ignore_space: bool = True,
        ignore_case: bool = True,
    ) -> pd.Series | None:
        """Compare two Pandas Series column-wise, taking into account optional normalization for spaces and case sensitivity.

        Parameters
        ----------
        col1 : pd.Series
            The first Pandas Series to compare.
        col2 : pd.Series
            The second Pandas Series to compare.
        ignore_space : bool
            Whether to ignore leading and trailing whitespace when comparing strings.
        ignore_case : bool
            Whether to ignore case when comparing strings.

        Returns
        -------
        pd.Series | None
            A Pandas Series of boolean values where each element indicates
            whether the corresponding elements in `col1` and `col2` are equal.
            Handles missing values by treating nulls as equal.
        None
            if the columns are not comparable.

        Note
        ----
        Pandas dataframes allow for mixed typing which is unique and is also handled here.

        Raises
        ------
        Exception
            If the comparison fails due to incompatible types or other issues,
            attempts to cast both columns to strings for comparison. If this
            also fails, returns a Series of `False` values with the same length
            as `col1`.
        """
        # check the shape first and short circuit
        if col1.shape != col2.shape:
            return None

        col1_type = pd.api.types.infer_dtype(col1, skipna=True)
        col2_type = pd.api.types.infer_dtype(col2, skipna=True)

        # if one is a string and another is a date
        if (col1_type in PANDAS_DATE_TYPES and col2_type in PANDAS_STRING_TYPE) or (
            col2_type in PANDAS_DATE_TYPES and col1_type in PANDAS_STRING_TYPE
        ):
            return pandas_compare_string_and_date_columns(col1, col2)
        # if both are strings, treating an all-null column (infer_dtype reports
        # "empty" when there's no non-null value to signal a type) as string-compatible
        elif (col1_type in PANDAS_STRING_TYPE or col1_type == "empty") and (
            col2_type in PANDAS_STRING_TYPE or col2_type == "empty"
        ):
            col1 = pandas_normalize_string_column(col1, ignore_space, ignore_case)
            col2 = pandas_normalize_string_column(col2, ignore_space, ignore_case)
            try:
                return pd.Series(
                    (col1.fillna(DEFAULT_VALUE) == col2.fillna(DEFAULT_VALUE))
                    | (col1.isnull() & col2.isnull())
                )
            except Exception:
                try:
                    # If fillna fails (e.g. Categorical), try casting to str first
                    c1 = col1.astype("str")
                    c2 = col2.astype("str")
                    return pd.Series(
                        (c1.fillna(DEFAULT_VALUE) == c2.fillna(DEFAULT_VALUE))
                        | (c1.isnull() & c2.isnull())
                    )
                except Exception:
                    try:
                        return pd.Series(col1.astype("str") == col2.astype("str"))
                    except Exception:
                        return pd.Series(False, index=col1.index)
        # if both are mixed or dates
        elif (
            pd.api.types.infer_dtype(col1).startswith("mixed")
            and pd.api.types.infer_dtype(col2).startswith("mixed")
        ) or (col1_type in PANDAS_DATE_TYPES and col2_type in PANDAS_DATE_TYPES):
            # Two datetime64 columns in the same time zone, or two timedelta64
            # columns, compare by value. astype("str") picks one text format
            # per column (date only, or down to the smallest unit present), so
            # equal values in differently formatted columns would not match.
            if _pandas_temporal_by_value(col1.dtype, col2.dtype):
                return pd.Series((col1 == col2) | (col1.isnull() & col2.isnull()))
            # Handle mixed type columns by casting to a string and comparing
            try:
                return pd.Series(
                    col1.astype("str").fillna(DEFAULT_VALUE)
                    == col2.astype("str").fillna(DEFAULT_VALUE)
                )
            except Exception:
                return pd.Series(False, index=col1.index)
        else:  # if not one of the supported type usecases
            return None


class SparkStringComparator(BaseComparator):
    """Comparator for string / temporal / date columns in PySpark."""

    def compare(
        self,
        dataframe: "ps.sql.DataFrame",
        col1: str,
        col2: str,
        ignore_space: bool = True,
        ignore_case: bool = True,
    ) -> "ps.sql.Column | None":
        """Compare two columns in a PySpark DataFrame for string equality.

        Parameters
        ----------
        dataframe : pyspark.sql.DataFrame
            The PySpark DataFrame containing the columns to compare.
        col1 : str
            The name of the first column to compare.
        col2 : str
            The name of the second column to compare.
        ignore_space : bool
            Whether to ignore leading and trailing whitespace when comparing strings.
        ignore_case : bool
            Whether to ignore case when comparing strings.

        Returns
        -------
        pyspark.sql.Column
            A Column containing boolean values indicating whether the values in
            `col1` and `col2` are equal.
        None
            Columns are not comparable if their datatypes are not in any of the string or date combination.

        Raises
        ------
        Exception
            If the comparison fails due to incompatible types or other issues,
            `None` is returned.
        """
        # if col1 and col2 of dataframe are of type string OR timestamp
        base_dtype, compare_dtype = get_spark_column_dtypes(dataframe, col1, col2)
        base_string_type = any(base_dtype.startswith(t) for t in PYSPARK_STRING_TYPE)
        compare_string_type = any(
            compare_dtype.startswith(t) for t in PYSPARK_STRING_TYPE
        )
        base_date_type = any(base_dtype.startswith(t) for t in PYSPARK_DATE_TYPE)
        compare_date_type = any(compare_dtype.startswith(t) for t in PYSPARK_DATE_TYPE)
        if (
            ((base_string_type) and (compare_string_type))
            or (
                ((base_string_type) and (compare_date_type))
                or ((base_date_type) and (compare_string_type))  # string/date compare.
            )
            or ((base_date_type) and (compare_date_type))  # date/date compare.
        ):
            psf = get_spark_functions(dataframe)
            try:
                if base_date_type and compare_date_type:
                    # Both are date/timestamp: compare directly, no string conversion needed.
                    col1_expr = psf.col(col1)
                    col2_expr = psf.col(col2)
                elif base_date_type and compare_string_type:
                    # Cast the string to match the date column's type using TRY_CAST so
                    # malformed strings return NULL instead of throwing in ANSI mode.
                    col1_expr = psf.col(col1)
                    col2_expr = psf.expr(f"TRY_CAST(`{col2}` AS {base_dtype})")
                elif base_string_type and compare_date_type:
                    col1_expr = psf.expr(f"TRY_CAST(`{col1}` AS {compare_dtype})")
                    col2_expr = psf.col(col2)
                else:
                    # Both strings: compare as-is with optional normalisation.
                    col1_expr = psf.col(col1)
                    col2_expr = psf.col(col2)
                col1_expr = spark_normalize_string_column(
                    col1_expr, ignore_space, ignore_case
                )
                col2_expr = spark_normalize_string_column(
                    col2_expr, ignore_space, ignore_case
                )

                return psf.when(
                    col1_expr.eqNullSafe(col2_expr), psf.lit(True)
                ).otherwise(psf.lit(False))
            except Exception:
                return psf.lit(False)
        else:
            return None


class SnowflakeStringComparator(BaseComparator):
    """Comparator for string columns in Snowflake."""

    def compare(
        self,
        dataframe: "sp.DataFrame",
        col1: str,
        col2: str,
        col_match: str,
        ignore_space: bool = True,
        ignore_case: bool = True,
    ) -> "sp.DataFrame | None":
        """Compare two columns in a Snowflake DataFrame for string equality.

        Parameters
        ----------
        dataframe : snowflake.snowpark.DataFrame
            The Snowflake DataFrame containing the columns to compare.
        col1 : str
            The name of the first column to compare.
        col2 : str
            The name of the second column to compare.
        col_match : str
            The name of the output column that will store the comparison results.
        ignore_space : bool
            Whether to ignore leading and trailing whitespace when comparing strings.
        ignore_case : bool
            Whether to ignore case when comparing strings.

        Returns
        -------
        snowflake.snowpark.DataFrame
            The DataFrame with an additional column containing the comparison results.

        None
            If the comparison fails due to incompatible types or other issues,
            `None` is returned.

        Raises
        ------
        Exception
            If the comparison fails due to incompatible types or other issues,
            `None` is returned.
        """
        # if col1 and col2 of dataframe are of type string
        base_dtype, compare_dtype = get_snowflake_column_dtypes(dataframe, col1, col2)
        base_string_type = any(base_dtype.startswith(t) for t in SNOWFLAKE_STRING_TYPE)
        compare_string_type = any(
            compare_dtype.startswith(t) for t in SNOWFLAKE_STRING_TYPE
        )
        base_date_type = any(base_dtype.startswith(t) for t in SNOWFLAKE_DATE_TYPE)
        compare_date_type = any(
            compare_dtype.startswith(t) for t in SNOWFLAKE_DATE_TYPE
        )
        if (
            (base_string_type and compare_string_type)
            or (
                ((base_string_type) and (compare_date_type))
                or ((base_date_type) and (compare_string_type))  # string/date compare.
            )
            or ((base_date_type) and (compare_date_type))  # date/date compare.
        ):
            try:
                col1 = snowpark_normalize_string_column(
                    spf.col(col1), ignore_space, ignore_case
                )
                col2 = snowpark_normalize_string_column(
                    spf.col(col2), ignore_space, ignore_case
                )

                return dataframe.withColumn(
                    col_match,
                    spf.when(col1.eqNullSafe(col2), spf.lit(True)).otherwise(
                        spf.lit(False)
                    ),
                )
            except Exception:
                return dataframe.withColumn(col_match, spf.lit(False))
        else:
            return None


def pandas_normalize_string_column(
    column: pd.Series, ignore_spaces: bool, ignore_case: bool
) -> pd.Series:
    """Normalize a string column by converting to upper case and stripping whitespace.

    Parameters
    ----------
    column : pd.Series
        The column to normalize
    ignore_spaces : bool
        Whether to ignore spaces when normalizing
    ignore_case : bool
        Whether to ignore case when normalizing

    Returns
    -------
    pd.Series
        The normalized column

    Notes
    -----
    Will not operate on categorical columns.
    """
    if (column.dtype.kind == "O" and pd.api.types.infer_dtype(column) == "string") or (
        pd.api.types.is_string_dtype(column)
        and not isinstance(column.dtype, pd.CategoricalDtype)
    ):
        column = column.str.strip() if ignore_spaces else column
        column = column.str.upper() if ignore_case else column
    return column


def polars_normalize_string_column(
    column: pl.Expr,
    dtype: pl.DataType,
    ignore_spaces: bool,
    ignore_case: bool,
) -> pl.Expr:
    """Normalize a string column by converting to upper case and stripping whitespace.

    Parameters
    ----------
    column : pl.Expr
        The column to normalize
    dtype : pl.DataType
        The data type of the column
    ignore_spaces : bool
        Whether to ignore spaces when normalizing
    ignore_case : bool
        Whether to ignore case when normalizing

    Returns
    -------
    pl.Expr
        The normalized column

    Notes
    -----
    Will not operate on categorical columns.
    """
    if str(dtype.base_type()) in POLARS_STRING_TYPE:
        if ignore_spaces:
            column = column.str.strip_chars()
        if ignore_case:
            column = column.str.to_uppercase()
    return column


def spark_normalize_string_column(
    column: "ps.sql.Column", ignore_spaces: bool, ignore_case: bool
) -> "ps.sql.Column":
    """Normalize a string column by converting to upper case and stripping whitespace.

    Parameters
    ----------
    column : pyspark.sql.Column
        The column to normalize
    ignore_spaces : bool
        Whether to ignore spaces when normalizing
    ignore_case : bool
        Whether to ignore case when normalizing

    Returns
    -------
    pyspark.sql.Column
        The normalized column
    """
    psf = get_spark_functions(column)
    if ignore_spaces:
        column = psf.trim(column)
    if ignore_case:
        column = psf.upper(column)
    return column


def snowpark_normalize_string_column(
    column: "sp.Column", ignore_spaces: bool, ignore_case: bool
) -> "sp.Column":
    """Normalize a string column by converting to upper case and stripping whitespace.

    Parameters
    ----------
    column : snowflake.snowpark.Column
        The column to normalize
    ignore_spaces : bool
        Whether to ignore spaces when normalizing
    ignore_case : bool
        Whether to ignore case when normalizing

    Returns
    -------
    snowflake.snowpark.Column
        The normalized column
    """
    if ignore_spaces:
        column = spf.trim(column)
    if ignore_case:
        column = spf.upper(column)
    return column


def _pandas_temporal_by_value(dtype1: Any, dtype2: Any) -> bool:
    """Check whether two Pandas dtypes are temporal and comparable by value.

    True for two ``datetime64`` dtypes in the same time zone (or both naive)
    and for two ``timedelta64`` dtypes, whatever their units.
    """
    native = (np.dtype, pd.DatetimeTZDtype)
    return (
        isinstance(dtype1, native)
        and isinstance(dtype2, native)
        and dtype1.kind in "mM"
        and dtype1.kind == dtype2.kind
        and str(getattr(dtype1, "tz", None)) == str(getattr(dtype2, "tz", None))
    )


def pandas_compare_string_and_date_columns(
    col_1: "pd.Series[Any]", col_2: "pd.Series[Any]"
) -> "pd.Series[bool]":
    """Compare a string column and date column, value-wise.

    This tries to:
    - convert a string column to a date column and compare
    - try with format=mixed
    - finally cast as strings and then compare

    Parameters
    ----------
    col_1 : Pandas.Series
        The first column to look at
    col_2 : Pandas.Series
        The second column

    Returns
    -------
    pandas.Series
        A series of Boolean values.  True == the values match, False == the
        values don't match.
    """
    if col_1.dtype.kind == "O":
        obj_column = col_1
        date_column = col_2
    else:
        obj_column = col_2
        date_column = col_1

    try:
        return pd.Series(
            (pd.to_datetime(obj_column) == date_column)
            | (obj_column.isnull() & date_column.isnull())
        )
    except Exception:
        try:
            return pd.Series(
                (pd.to_datetime(obj_column, format="mixed") == date_column)
                | (obj_column.isnull() & date_column.isnull())
            )
        except Exception:
            try:
                return pd.Series(
                    obj_column.astype(str).fillna(DEFAULT_VALUE)
                    == date_column.astype(str).fillna(DEFAULT_VALUE)
                )
            except Exception:
                return pd.Series(False, index=col_1.index)


def polars_compare_string_and_date_columns(
    col_1: pl.Expr,
    col_2: pl.Expr,
    dtype1: pl.DataType,
    dtype2: pl.DataType,
) -> pl.Expr:
    """Compare a string column and date column, value-wise.

    This tries to convert a string column to a date column and compare that way.

    Parameters
    ----------
    col_1 : pl.Expr
        The first column to look at
    col_2 : pl.Expr
        The second column
    dtype1 : pl.DataType
        The data type of the first column.
    dtype2 : pl.DataType
        The data type of the second column.

    Returns
    -------
    pl.Expr
        A column of Boolean values.  True == the values match, False == the
        values don't match.
    """
    if str(dtype1.base_type()) in POLARS_STRING_TYPE:
        str_column, date_column, date_dtype = col_1, col_2, dtype2
    else:
        str_column, date_column, date_dtype = col_2, col_1, dtype1

    time_zone = getattr(date_dtype, "time_zone", None)
    return str_column.str.to_datetime(strict=False, time_zone=time_zone).eq_missing(
        date_column
    )
