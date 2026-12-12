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
Compare two Snowpark SQL DataFrames and Snowflake tables.

Originally this package was meant to provide similar functionality to
PROC COMPARE in SAS - i.e. human-readable reporting on the difference between
two dataframes.
"""

import logging
from collections import Counter
from copy import deepcopy
from functools import reduce
from operator import or_
from typing import Any, Dict, List, Tuple, Union, cast

import snowflake.snowpark as sp
from ordered_set import OrderedSet
from snowflake.connector.errors import DatabaseError, ProgrammingError
from snowflake.snowpark import Window
from snowflake.snowpark.exceptions import SnowparkSQLException
from snowflake.snowpark.functions import (
    abs,
    col,
    concat,
    contains,
    count,
    is_null,
    lit,
    monotonically_increasing_id,
    row_number,
    trim,
    try_cast,
    when,
)
from snowflake.snowpark.functions import max as max_
from snowflake.snowpark.functions import sum as sum_
from snowflake.snowpark.types import (
    BooleanType,
    ByteType,
    DateType,
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    ShortType,
    StringType,
    TimestampType,
)

from datacompy.base import (
    BaseCompare,
    ColumnStat,
    get_column_tolerance,
    validate_tolerance_parameter,
)
from datacompy.comparator import (
    SnowflakeArrayLikeComparator,
    SnowflakeBooleanComparator,
    SnowflakeNumericComparator,
    SnowflakeStringComparator,
)
from datacompy.comparator.base import BaseComparator

LOG = logging.getLogger(__name__)


NUMERIC_SNOWPARK_TYPES = [
    ByteType,
    ShortType,
    IntegerType,
    LongType,
    FloatType,
    DoubleType,
    DecimalType,
]

_SNOWFLAKE_DEFAULT_COMPARATORS = [
    SnowflakeArrayLikeComparator(),
    SnowflakeBooleanComparator(),
    SnowflakeNumericComparator(),
    SnowflakeStringComparator(),
]


class SnowflakeCompare(BaseCompare):
    """Comparison class to be used to compare whether two Snowpark dataframes are equal.

    df1 and df2 can refer to either a Snowpark dataframe or the name of a valid Snowflake table.
    The data structures which df1 and df2 represent must contain all of the join_columns,
    with unique column names. Differences between values are compared to
    abs_tol + rel_tol * abs(df2['value']).

    Parameters
    ----------
    session: snowflake.snowpark.session
        Session with the required connection session info for user and targeted tables
    df1 : Union[str, sp.Dataframe]
        First table to check, provided either as the table's name or as a Snowpark DF.
    df2 : Union[str, sp.Dataframe]
        Second table to check, provided either as the table's name or as a Snowpark DF.
    join_columns : list or str, optional
        Column(s) to join dataframes on.  If a string is passed in, that one
        column will be used.
    abs_tol : float or dict, optional
        Absolute tolerance between two values. Can be either a float value applied to all columns,
        or a dictionary mapping column names to specific tolerance values. The special key "default"
        in the dictionary specifies the tolerance for columns not explicitly listed.
    rel_tol : float or dict, optional
        Relative tolerance between two values. Can be either a float value applied to all columns,
        or a dictionary mapping column names to specific tolerance values. The special key "default"
        in the dictionary specifies the tolerance for columns not explicitly listed.
    df1_name : str, optional
        A string name for the first dataframe. If used alongside a snowflake table,
        overrides the default convention of naming the dataframe after the table.
    df2_name : str, optional
        A string name for the second dataframe.
    ignore_spaces : bool, optional
        Flag to strip whitespace (including newlines) from string columns (including any join
        columns).
    ignore_case : bool, optional
        Flag to ignore the case of string columns
    custom_comparators : list of ``BaseComparator``, optional
        A list of custom comparator classes to use to compare columns.
    symmetric_tolerance : bool, optional
        If True, numeric columns are compared with symmetric ``math.isclose``
        semantics, ``|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)``, so the
        result does not depend on which dataframe is ``df1``. By default, the
        ``np.isclose`` semantics ``|a - b| <= abs_tol + rel_tol * |b|`` are used.
        The two tolerances combine with ``max`` instead of being added, so with
        both set this can be stricter than the default.
    """

    def __init__(
        self,
        session: "sp.Session",
        df1: Union[str, "sp.DataFrame"],
        df2: Union[str, "sp.DataFrame"],
        join_columns: List[str] | str | None,
        abs_tol: float | Dict[str, float] = 0,
        rel_tol: float | Dict[str, float] = 0,
        df1_name: str | None = None,
        df2_name: str | None = None,
        ignore_spaces: bool = False,
        ignore_case: bool = False,
        custom_comparators: List[BaseComparator] | None = None,
        symmetric_tolerance: bool = False,
    ) -> None:
        self.custom_comparators = custom_comparators or []
        self.symmetric_tolerance = symmetric_tolerance
        # Validate tolerance parameters first
        self._abs_tol_dict = validate_tolerance_parameter(
            abs_tol, "abs_tol", case_mode="upper"
        )
        self._rel_tol_dict = validate_tolerance_parameter(
            rel_tol, "rel_tol", case_mode="upper"
        )
        self._sensitive_columns: List[str] | None = None

        if join_columns is None:
            errmsg = "join_columns cannot be None"
            raise ValueError(errmsg)
        elif not join_columns:
            errmsg = "join_columns is empty"
            raise ValueError(errmsg)
        elif isinstance(join_columns, str | int | float):
            self.join_columns = [str(join_columns).replace('"', "").upper()]
        else:
            self.join_columns = [
                str(c).replace('"', "").upper() for c in cast(List[str], join_columns)
            ]

        self._any_dupes: bool = False
        self.session = session
        self.df1 = (df1, df1_name)
        self.df2 = (df2, df2_name)
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.ignore_spaces = ignore_spaces
        self.ignore_case = ignore_case
        self.df1_unq_rows: sp.DataFrame
        self.df2_unq_rows: sp.DataFrame
        self.intersect_rows: sp.DataFrame
        self._matching_rows_count = 0
        self._intersect_rows_count = 0
        self._df1_unq_rows_count = 0
        self._df2_unq_rows_count = 0
        self.column_stats: List[ColumnStat] = []
        self._compare(ignore_spaces=ignore_spaces, ignore_case=ignore_case)

    def _get_comparators(self) -> List[BaseComparator]:
        """Build and return the list of comparators to be used.

        Custom comparators are placed first, followed by the default ones.
        """
        return self.custom_comparators + _SNOWFLAKE_DEFAULT_COMPARATORS

    @property
    def df1(self) -> "sp.DataFrame":
        """The first dataframe."""
        return self._df1

    @df1.setter
    def df1(self, df1: tuple[Union[str, "sp.DataFrame"], str | None]) -> None:
        """Check that df1 is either a Snowpark DF or the name of a valid Snowflake table."""
        (df, df_name) = df1
        if isinstance(df, str):
            table_name = [table_comp.upper() for table_comp in df.split(".")]
            if len(table_name) != 3:
                errmsg = f"{df} is not a valid table name. Be sure to include the target db and schema."
                raise ValueError(errmsg)
            self.df1_name = df_name.upper() if df_name else "__".join(table_name)
            self._df1 = self.session.table(df)
        else:
            self._df1 = df
            self.df1_name = df_name.upper() if df_name else "DF1"
        self._validate_dataframe(self.df1_name, "df1")

    @property
    def df2(self) -> "sp.DataFrame":
        """The second dataframe."""
        return self._df2

    @df2.setter
    def df2(self, df2: tuple[Union[str, "sp.DataFrame"], str | None]) -> None:
        """Check that df2 is either a Snowpark DF or the name of a valid Snowflake table."""
        (df, df_name) = df2
        if isinstance(df, str):
            table_name = [table_comp.upper() for table_comp in df.split(".")]
            if len(table_name) != 3:
                errmsg = f"{df} is not a valid table name. Be sure to include the target db and schema."
                raise ValueError(errmsg)
            self.df2_name = df_name.upper() if df_name else "__".join(table_name)
            self._df2 = self.session.table(df)
        else:
            self._df2 = df
            self.df2_name = df_name.upper() if df_name else "DF2"
        self._validate_dataframe(self.df2_name, "df2")

    def _set_and_validate_sensitive_columns(
        self, sensitive_columns: List[str] | None
    ) -> None:
        """Set and validate sensitive columns.

        Notes
        -----
        - Normalizes empty lists to None so there is only one representation
          for "no sensitive columns".
        - This method requires an override in SnowflakeCompare because the class
          does not support the cast_column_names_lower attribute.
        - All columns will be converted to non-case-sensitive uppercase to match
          with intent in _validate_dataframe.
        """
        self._sensitive_columns = sensitive_columns or None
        if not self._sensitive_columns:
            return

        if not all(isinstance(c, str) for c in self.sensitive_columns):
            raise TypeError("sensitive_columns must be a list of strings")

        # Force all columns to be non-case-sensitive
        self._sensitive_columns = [
            str(c).replace('"', "").upper() for c in self.sensitive_columns
        ]

        # Check duplicates
        duplicates = {c for c, n in Counter(self.sensitive_columns).items() if n > 1}
        if duplicates:
            raise ValueError(f"duplicate columns: {duplicates}")

        # Warn if column not found in either dataframe
        unused = [
            c
            for c in self.sensitive_columns
            if (c not in self.df1.columns) and (c not in self.df2.columns)
        ]
        if unused:
            LOG.warning(
                f"sensitive columns not found in either df1 or df2 will be ignored: {unused}"
            )

    def hide_sensitive_columns(self, sensitive_columns: List[str]) -> None:
        """Hides sensitive columns of df1 or df2 if applicable in the compare.

        Parameters
        ----------
        sensitive_columns : List[str]
            List of column names to hide. Column names are case-insensitive and
            will be normalized to uppercase. Quoted identifiers (e.g. '"col"')
            will have quotes stripped before matching.
        """
        # Don't allow hiding columns again before first revealing
        if self.sensitive_columns:
            raise ValueError(
                "sensitive columns are already hidden, call reveal_sensitive_columns() first"
            )

        self._set_and_validate_sensitive_columns(sensitive_columns)
        # Don't do anything if [] is passed (normalized to None)
        if not self.sensitive_columns:
            return
        # Derived stats (max_diff, null_diff) come from raw values and must not
        # survive masking (issue #565).
        self._mask_sensitive_column_stats()
        sensitive = set(self.sensitive_columns)  # Otherwise this fails due to None
        sensitive_with_suffixes = (
            sensitive
            | {f"{c}_{self.df1_name}" for c in sensitive}
            | {f"{c}_{self.df2_name}" for c in sensitive}
        )

        # Hide columns in unq_rows
        for df_name in ("df1_unq_rows", "df2_unq_rows"):
            df = getattr(self, df_name)
            LOG.debug(f"Hiding sensitive columns in {df_name}")
            cols_to_hide = [c for c in df.columns if c in sensitive_with_suffixes]
            if not cols_to_hide:  # skip if empty
                continue
            # Maintains column ordering for the hide
            select_cols = [
                lit("*******").alias(c) if c in cols_to_hide else col(c)
                for c in df.columns
            ]
            setattr(self, df_name, df.select(select_cols))

        # Hide columns in intersect_rows
        LOG.debug("Hiding sensitive columns in intersect_rows")
        cols_to_hide = [
            c for c in self.intersect_rows.columns if c in sensitive_with_suffixes
        ]
        if not cols_to_hide:  # skip if empty
            return
        select_cols = [
            lit("*******").alias(c) if c in cols_to_hide else col(c)
            for c in self.intersect_rows.columns
        ]
        self.intersect_rows = self.intersect_rows.select(select_cols)

    def _validate_dataframe(self, df_name: str, index: str) -> None:
        """Validate the provided Snowpark dataframe.

        The dataframe can either be a standalone Snowpark dataframe or a representative
        of a Snowflake table - in the latter case we check that the table it represents
        is a valid table by forcing a collection.

        Parameters
        ----------
        df_name : str
            Name of the Snowflake table / Snowpark dataframe
        index : str
            The "index" of the dataframe - df1 or df2.
        """
        df = getattr(self, index)
        if not isinstance(df, sp.DataFrame):
            raise TypeError(f"{df_name} must be a valid sp.Dataframe")

        # force all columns to be non-case-sensitive
        if index == "df1":
            col_map = dict(
                zip(
                    self._df1.columns,
                    [str(c).replace('"', "").upper() for c in self._df1.columns],
                    strict=False,
                )
            )
            self._df1 = self._df1.rename(col_map)
        if index == "df2":
            col_map = dict(
                zip(
                    self._df2.columns,
                    [str(c).replace('"', "").upper() for c in self._df2.columns],
                    strict=False,
                )
            )
            self._df2 = self._df2.rename(dict(col_map))

        df = getattr(self, index)  # refresh
        if not set(self.join_columns).issubset(set(df.columns)):
            raise ValueError(f"{df_name} must have all columns from join_columns")
        if len(set(df.columns)) < len(df.columns):
            raise ValueError(f"{df_name} must have unique column names")

        # GROUP BY treats null join keys as one group, matching drop_duplicates.
        # Alias via temp_column_name so a join column named "COUNT" (or any
        # fixed alias) cannot collide with the aggregate.
        dupe_count_col = temp_column_name(df)
        if (
            df.group_by(self.join_columns)
            .agg(count(lit(1)).alias(dupe_count_col))
            .where(col(dupe_count_col) > 1)
            .limit(1)
            .count()
            > 0
        ):
            self._any_dupes = True

    def _compare(self, ignore_spaces: bool, ignore_case: bool) -> None:
        """Actually run the comparison.

        This method will log out information about what is different between
        the two dataframes.
        """
        LOG.info(f"Number of columns in common: {len(self.intersect_columns())}")
        LOG.debug("Checking column overlap")
        for column in self.df1_unq_columns():
            LOG.info(f"Column in df1 and not in df2: {column}")
        LOG.info(
            f"Number of columns in df1 and not in df2: {len(self.df1_unq_columns())}"
        )
        for column in self.df2_unq_columns():
            LOG.info(f"Column in df2 and not in df1: {column}")
        LOG.info(
            f"Number of columns in df2 and not in df1: {len(self.df2_unq_columns())}"
        )
        LOG.debug("Merging dataframes")
        self._dataframe_merge(ignore_spaces)
        self._intersect_compare(ignore_spaces, ignore_case)
        if self.matches():
            LOG.info("df1 matches df2")
        else:
            LOG.info("df1 does not match df2")

    def df1_unq_columns(self) -> OrderedSet[str]:
        """Get columns that are unique to df1."""
        return cast(
            OrderedSet[str], OrderedSet(self.df1.columns) - OrderedSet(self.df2.columns)
        )

    def df2_unq_columns(self) -> OrderedSet[str]:
        """Get columns that are unique to df2."""
        return cast(
            OrderedSet[str], OrderedSet(self.df2.columns) - OrderedSet(self.df1.columns)
        )

    def intersect_columns(self) -> OrderedSet[str]:
        """Get columns that are shared between the two dataframes."""
        return OrderedSet(self.df1.columns) & OrderedSet(self.df2.columns)

    def _dataframe_merge(self, ignore_spaces: bool) -> None:
        """Merge df1 to df2 on the join columns.

        Gets df1 - df2, df2 - df1, and df1 & df2
        joining on the ``join_columns``.
        """
        LOG.debug("Outer joining")

        df1 = self.df1
        df2 = self.df2
        temp_join_columns = deepcopy(self.join_columns)

        if self._any_dupes:
            LOG.debug("Duplicate rows found, deduping by order of remaining fields")
            # setting internal index
            LOG.info("Adding internal index to dataframes")
            df1 = df1.withColumn(
                "__index", monotonically_increasing_id()
            ).cache_result()
            df2 = df2.withColumn(
                "__index", monotonically_increasing_id()
            ).cache_result()

            # Create order column for uniqueness of match
            order_column = temp_column_name(df1, df2)
            df1 = df1.join(
                _generate_id_within_group(df1, temp_join_columns, order_column),
                on="__index",
                how="inner",
            ).drop("__index")
            df2 = df2.join(
                _generate_id_within_group(df2, temp_join_columns, order_column),
                on="__index",
                how="inner",
            ).drop("__index")
            temp_join_columns.append(order_column)

        if ignore_spaces:
            df1_dtypes = dict(df1.dtypes)
            df2_dtypes = dict(df2.dtypes)
            df1_trims = {
                column: trim(col(column))
                for column in self.join_columns
                if "string" in df1_dtypes.get(column, "")
            }
            df2_trims = {
                column: trim(col(column))
                for column in self.join_columns
                if "string" in df2_dtypes.get(column, "")
            }
            if df1_trims:
                df1 = df1.with_columns(list(df1_trims), list(df1_trims.values()))
            if df2_trims:
                df2 = df2.with_columns(list(df2_trims), list(df2_trims.values()))

        df1 = df1.withColumn("merge", lit(True))
        df2 = df2.withColumn("merge", lit(True))

        df1 = df1.rename({c: f"{c}_{self.df1_name}" for c in df1.columns})
        df2 = df2.rename({c: f"{c}_{self.df2_name}" for c in df2.columns})

        # NULL SAFE Outer join, not possible with Snowpark Dataframe join
        df1.createOrReplaceTempView("df1")
        df2.createOrReplaceTempView("df2")
        on = " and ".join(
            [
                f"EQUAL_NULL(df1.{c}_{self.df1_name}, df2.{c}_{self.df2_name})"
                for c in temp_join_columns
            ]
        )
        outer_join = self.session.sql(
            """
        SELECT * FROM
        df1 FULL OUTER JOIN df2
        ON
        """
            + on
        )
        # Create join indicator
        outer_join = outer_join.withColumn(
            "_merge",
            when(
                outer_join[f"MERGE_{self.df1_name}"]
                & outer_join[f"MERGE_{self.df2_name}"],
                lit("BOTH"),
            )
            .when(
                outer_join[f"MERGE_{self.df1_name}"]
                & outer_join[f"MERGE_{self.df2_name}"].is_null(),
                lit("LEFT_ONLY"),
            )
            .when(
                outer_join[f"MERGE_{self.df1_name}"].is_null()
                & outer_join[f"MERGE_{self.df2_name}"],
                lit("RIGHT_ONLY"),
            ),
        )

        df1 = df1.drop(f"MERGE_{self.df1_name}")
        df2 = df2.drop(f"MERGE_{self.df2_name}")

        # Clean up temp columns for duplicate row matching
        if self._any_dupes:
            outer_join = outer_join.select_expr(
                f"* EXCLUDE ({order_column}_{self.df1_name}, {order_column}_{self.df2_name})"
            )
            df1 = df1.drop(f"{order_column}_{self.df1_name}")
            df2 = df2.drop(f"{order_column}_{self.df2_name}")

        # Capitalization required - clean up
        df1_cols = get_merged_columns(df1, outer_join, self.df1_name)
        df2_cols = get_merged_columns(df2, outer_join, self.df2_name)

        merge_counts = {
            row[0]: int(row[1])
            for row in outer_join.group_by("_merge").count().collect()
        }
        self._df1_unq_rows_count = merge_counts.get("LEFT_ONLY", 0)
        self._df2_unq_rows_count = merge_counts.get("RIGHT_ONLY", 0)
        self._intersect_rows_count = merge_counts.get("BOTH", 0)

        LOG.debug("Selecting df1 unique rows")
        self.df1_unq_rows = outer_join[outer_join["_merge"] == "LEFT_ONLY"][df1_cols]

        LOG.debug("Selecting df2 unique rows")
        self.df2_unq_rows = outer_join[outer_join["_merge"] == "RIGHT_ONLY"][df2_cols]
        LOG.info(f"Number of rows in df1 and not in df2: {self._df1_unq_rows_count}")
        LOG.info(f"Number of rows in df2 and not in df1: {self._df2_unq_rows_count}")

        LOG.debug("Selecting intersecting rows")
        self.intersect_rows = outer_join[outer_join["_merge"] == "BOTH"]
        LOG.info(
            "Number of rows in df1 and df2 (not necessarily equal): "
            f"{self._intersect_rows_count}"
        )

    def _intersect_compare(self, ignore_spaces: bool, ignore_case: bool) -> None:
        """Run the comparison on the intersect dataframe.

        This loops through all columns that are shared between df1 and df2, and
        creates a column column_match which is True for matches, False otherwise.
        Finally calculates and stores the compare metrics for matching column pairs.
        """
        LOG.debug("Comparing intersection")
        match_names: List[str] = []
        match_exprs: List[Any] = []
        for c in self.intersect_columns():
            if c in self.join_columns:
                continue
            col_1 = f"{c}_{self.df1_name}"
            col_2 = f"{c}_{self.df2_name}"
            col_match = f"{c}_MATCH"
            match_names.append(col_match)
            match_exprs.append(
                columns_equal(
                    dataframe=self.intersect_rows,
                    col_1=col_1,
                    col_2=col_2,
                    rel_tol=get_column_tolerance(c, self._rel_tol_dict),
                    abs_tol=get_column_tolerance(c, self._abs_tol_dict),
                    ignore_spaces=ignore_spaces,
                    ignore_case=ignore_case,
                    comparators=self._get_comparators(),
                    symmetric_tolerance=self.symmetric_tolerance,
                )
            )
        # One with_columns keeps the plan shallow; chained withColumn used to
        # recurse past the default Python limit on wide compares. Cache once
        # after the intersect plan is final so the stats aggregation does not
        # recompute the join. If the batch fails at materialization, probe each
        # expression alone against the shallow frame and replace failures with
        # lit(False) (same as an unmatched comparator) before caching again.
        if not match_names:
            self.intersect_rows = self.intersect_rows.cache_result()
        else:
            try:
                self.intersect_rows = self.intersect_rows.with_columns(
                    match_names, match_exprs
                ).cache_result()
            except (ProgrammingError, DatabaseError, SnowparkSQLException):
                LOG.warning(
                    "Batched match columns failed, probing each column comparison"
                )
                resolved: List[Any] = []
                for name, expr in zip(match_names, match_exprs, strict=True):
                    try:
                        self.intersect_rows.select(expr.alias(name)).limit(0).collect()
                        resolved.append(expr)
                    except (ProgrammingError, DatabaseError, SnowparkSQLException):
                        LOG.warning(f"Match column {name} failed, defaulting to False")
                        resolved.append(lit(False))
                self.intersect_rows = self.intersect_rows.with_columns(
                    match_names, resolved
                ).cache_result()

        # Every per-column statistic (match count, max diff, null diff) plus the
        # row count and all-columns matching-row count is gathered in a single
        # aggregation, so the comparison runs one query here no matter how many
        # columns are compared. Results are read back by position.
        agg_exprs = [count(lit(1))]
        stat_positions: Dict[str, Tuple[int, int | None, int]] = {}
        max_diff_positions: List[int] = []
        match_columns: List[str] = []
        for column in self.intersect_columns():
            if column in self.join_columns:
                continue
            col_1 = f"{column}_{self.df1_name}"
            col_2 = f"{column}_{self.df2_name}"
            col_match = f"{column}_MATCH"
            match_columns.append(col_match)
            match_pos = len(agg_exprs)
            agg_exprs.append(sum_(when(col(col_match) == True, 1).otherwise(0)))  # noqa: E712
            max_diff_agg = _max_diff_agg(self.intersect_rows, col_1, col_2)
            max_diff_pos: int | None = None
            if max_diff_agg is not None:
                max_diff_pos = len(agg_exprs)
                max_diff_positions.append(max_diff_pos)
                agg_exprs.append(max_diff_agg)
            null_diff_pos = len(agg_exprs)
            agg_exprs.append(_null_diff_agg(col_1, col_2))
            stat_positions[column] = (match_pos, max_diff_pos, null_diff_pos)

        matching_rows_pos: int | None = None
        if match_columns:
            matching_rows_pos = len(agg_exprs)
            agg_exprs.append(
                sum_(when(_all_match_columns_expr(match_columns), 1).otherwise(0))
            )

        stats = self._collect_column_stats(agg_exprs, max_diff_positions)
        all_rows_count = int(stats[0])
        self._intersect_rows_count = all_rows_count
        self._matching_rows_count = (
            int(stats[matching_rows_pos] or 0)
            if matching_rows_pos is not None
            else all_rows_count
        )

        # metric calculation
        for column in self.intersect_columns():
            col_match = f"{column}_MATCH"

            if column in self.join_columns:
                if not self.only_join_columns():
                    row_cnt = all_rows_count
                else:
                    row_cnt = (
                        all_rows_count
                        + self._df1_unq_rows_count
                        + self._df2_unq_rows_count
                    )
                match_cnt = all_rows_count
                max_diff = 0
                null_diff = 0
            else:
                row_cnt = all_rows_count
                match_pos, max_diff_pos, null_diff_pos = stat_positions[column]
                # default 0 to avoid None for empty rows
                match_cnt = int(stats[match_pos] or 0)
                max_diff = (stats[max_diff_pos] or 0) if max_diff_pos is not None else 0
                null_diff = int(stats[null_diff_pos] or 0)

            if row_cnt > 0:
                match_rate = float(match_cnt) / row_cnt
            else:
                match_rate = 0
            LOG.info(f"{column}: {match_cnt} / {row_cnt} ({match_rate:.2%}) match")

            col1_dtype_instance, _ = _get_column_dtypes(self.df1, column, column)
            col2_dtype_instance, _ = _get_column_dtypes(self.df2, column, column)
            col1_dtype = type(col1_dtype_instance)
            col2_dtype = type(col2_dtype_instance)

            self.column_stats.append(
                {
                    "column": column,
                    "match_column": col_match,
                    "match_cnt": match_cnt,
                    "unequal_cnt": row_cnt - match_cnt,
                    "dtype1": col1_dtype_instance.simple_string(),
                    "dtype2": col2_dtype_instance.simple_string(),
                    "all_match": all(
                        (
                            col1_dtype == col2_dtype,
                            row_cnt == match_cnt,
                        )
                    ),
                    "max_diff": max_diff,
                    "null_diff": null_diff,
                    "rel_tol": get_column_tolerance(column, self._rel_tol_dict),
                    "abs_tol": get_column_tolerance(column, self._abs_tol_dict),
                }
            )

    def _collect_column_stats(
        self, agg_exprs: List["sp.Column"], max_diff_positions: List[int]
    ) -> List[Any]:
        """Run the batched column statistics aggregation over ``intersect_rows``.

        A max diff that Snowflake rejects at runtime would otherwise fail the
        whole aggregation, so on error the aggregation is retried without the
        max diff expressions, and each max diff is computed on its own with
        failures mapped to ``None`` (reported as 0).

        Parameters
        ----------
        agg_exprs : List[sp.Column]
            Aggregate expressions to evaluate.
        max_diff_positions : List[int]
            Positions in ``agg_exprs`` holding max diff expressions.

        Returns
        -------
        List[Any]
            One value per expression in ``agg_exprs``, in the same order.
        """

        def run(exprs: List["sp.Column"]) -> List[Any]:
            # The output holds only these aggregates, so the aliases cannot
            # collide with a user column name.
            if not exprs:
                return []
            aliased = [e.alias(f"_DATACOMPY_STAT_{i}") for i, e in enumerate(exprs)]
            # A global aggregation always returns exactly one row.
            return list(self.intersect_rows.agg(*aliased).collect()[0])

        try:
            return run(agg_exprs)
        except (ProgrammingError, DatabaseError, SnowparkSQLException):
            if not max_diff_positions:
                raise
            LOG.warning(
                "Batched column statistics failed, computing max_diff per column"
            )
        stats = run(
            [
                lit(None) if i in max_diff_positions else expr
                for i, expr in enumerate(agg_exprs)
            ]
        )
        for pos in max_diff_positions:
            try:
                stats[pos] = run([agg_exprs[pos]])[0]
            except (ProgrammingError, DatabaseError, SnowparkSQLException):
                stats[pos] = None
        return stats

    def all_columns_match(self) -> bool:
        """Whether the columns all match in the dataframes.

        Returns
        -------
        bool
        True if all columns in df1 are in df2 and vice versa
        """
        return self.df1_unq_columns() == self.df2_unq_columns() == set()

    def all_rows_overlap(self) -> bool:
        """Whether the rows are all present in both dataframes.

        Returns
        -------
        bool
            True if all rows in df1 are in df2 and vice versa (based on
            existence for join option)
        """
        return self._df1_unq_rows_count == self._df2_unq_rows_count == 0

    def count_matching_rows(self) -> int:
        """Count the number of rows match (on overlapping fields).

        Returns
        -------
        int
            Number of matching rows
        """
        return self._matching_rows_count

    def intersect_rows_match(self) -> bool:
        """Check whether the intersect rows all match."""
        if self._intersect_rows_count == 0:
            return False
        return self.count_matching_rows() == self._intersect_rows_count

    def matches(self, ignore_extra_columns: bool = False) -> bool:
        """Return True or False if the dataframes match.

        Parameters
        ----------
        ignore_extra_columns : bool
            Ignores any columns in one dataframe and not in the other.

        Returns
        -------
        bool
            True or False if the dataframes match.
        """
        return not (
            (not ignore_extra_columns and not self.all_columns_match())
            or not self.all_rows_overlap()
            or not self.intersect_rows_match()
        )

    def subset(self) -> bool:
        """Return True if dataframe 2 is a subset of dataframe 1.

        Dataframe 2 is considered a subset if all of its columns are in
        dataframe 1, and all of its rows match rows in dataframe 1 for the
        shared columns.

        Returns
        -------
        bool
            True if dataframe 2 is a subset of dataframe 1.
        """
        return not (
            self.df2_unq_columns() != set()
            or self._df2_unq_rows_count != 0
            or not self.intersect_rows_match()
        )

    def sample_mismatch(
        self, column: str, sample_count: int = 10, for_display: bool = False
    ) -> "sp.DataFrame":
        """Return sample mismatches.

        Gets a sub-dataframe which contains the identifying
        columns, and df1 and df2 versions of the column.

        Parameters
        ----------
        column : str
            The raw column name (i.e. without ``_df1`` appended)
        sample_count : int, optional
            The number of sample records to return.  Defaults to 10.
        for_display : bool, optional
            Whether this is just going to be used for display (overwrite the
            column names)

        Returns
        -------
        sp.DataFrame
            A sample of the intersection dataframe, containing only the
            "pertinent" columns, for rows that don't match on the provided
            column.
        """
        column = column.upper()
        if not self.only_join_columns() and column not in self.join_columns:
            col_match_name = f"{column}_MATCH"
            if col_match_name not in self.intersect_rows.columns:
                return None
            mismatch_cols = [
                *[col(f"{c}_{self.df1_name}").alias(c) for c in self.join_columns],
                col(f"{column}_{self.df1_name}"),
                col(f"{column}_{self.df2_name}"),
            ]
            mismatch_df = self.intersect_rows.where(
                col(col_match_name) == False  # noqa: E712
            ).select(mismatch_cols)

            if for_display:
                mismatch_df = mismatch_df.toDF(
                    *[
                        *self.join_columns,
                        f"{column} ({self.df1_name})",
                        f"{column} ({self.df2_name})",
                    ]
                )
        else:
            df1_col = f"{column}_{self.df1_name}"
            df2_col = f"{column}_{self.df2_name}"
            mismatch_df = (
                self.df1_unq_rows[[df1_col]]
                .union_all(self.df2_unq_rows[[df2_col]])
                .toDF(column)
            )

        return mismatch_df.limit(sample_count)

    def _sample_mismatches_for_report(self, sample_count: int) -> List[Any]:
        """Sample mismatches for all unequal columns concurrently.

        Builds the same per-column frames as :meth:`sample_mismatch` (so mixed
        dtypes stay isolated), then materializes them with async
        ``to_pandas(block=False)`` so the round trips overlap. Results are
        gathered in column order for report rendering.

        Snowpark local testing does not support async jobs; in that case the
        frames are collected sequentially.
        """
        if sample_count <= 0:
            return []

        samples = [
            self.sample_mismatch(col_stat["column"], sample_count, for_display=True)
            for col_stat in self.column_stats
            if col_stat["unequal_cnt"] > 0
        ]
        samples = [sample for sample in samples if sample is not None]
        if not samples:
            return []

        try:
            jobs = [sample.to_pandas(block=False) for sample in samples]
        except NotImplementedError:
            # Local testing mode rejects async jobs.
            return [sample.to_pandas() for sample in samples]
        return [job.result() for job in jobs]

    def all_mismatch(self, ignore_matching_cols: bool = False) -> "sp.DataFrame":
        """Get all rows with any columns that have a mismatch.

        Returns all df1 and df2 versions of the columns and join
        columns.

        Parameters
        ----------
        ignore_matching_cols : bool, optional
            Whether showing the matching columns in the output or not. The default is False.

        Returns
        -------
        sp.DataFrame
            All rows of the intersection dataframe, containing any columns, that don't match.
        """
        match_list = []
        return_list = []
        if self.only_join_columns():
            LOG.info("Only join keys in data, returning mismatches based on unq_rows")
            df1_cols = [f"{cols}_{self.df1_name}" for cols in self.join_columns]
            df2_cols = [f"{cols}_{self.df2_name}" for cols in self.join_columns]
            to_return = self.df1_unq_rows[df1_cols].union_all(
                self.df2_unq_rows[df2_cols]
            )
            return to_return.rename(
                {f"{c}_{self.df1_name}": c for c in self.join_columns}
            )

        match_cols = [c for c in self.intersect_rows.columns if c.endswith("_MATCH")]
        if match_cols:
            agg_exprs = [
                sum_(when(col(c) == False, 1).otherwise(0))  # noqa: E712
                for c in match_cols
            ]
            mismatch_row = self.intersect_rows.agg(*agg_exprs).collect()[0]
            mismatch_counts = {
                c: (mismatch_row[i] or 0) for i, c in enumerate(match_cols)
            }
        else:
            mismatch_counts = {}

        for c in match_cols:
            orig_col_name = c[:-6]
            # SUM over zero rows is NULL, so default to 0 the way
            # _intersect_compare does.
            if not ignore_matching_cols or (
                ignore_matching_cols and mismatch_counts[c] > 0
            ):
                LOG.debug(f"Adding column {orig_col_name} to the result.")
                match_list.append(c)
                return_list.extend(
                    [
                        f"{orig_col_name}_{self.df1_name}",
                        f"{orig_col_name}_{self.df2_name}",
                    ]
                )
            elif ignore_matching_cols:
                LOG.debug(
                    f"Column {orig_col_name} is equal in df1 and df2. It will not be added to the result."
                )
        if len(match_list) == 0:
            LOG.info("No match columns found, returning mismatches based on unq_rows")
            df1_cols = [f"{cols}_{self.df1_name}" for cols in self.join_columns]
            df2_cols = [f"{cols}_{self.df2_name}" for cols in self.join_columns]
            to_return = self.df1_unq_rows[df1_cols].union_all(
                self.df2_unq_rows[df2_cols]
            )
            return to_return.rename(
                {f"{c}_{self.df1_name}": c for c in self.join_columns}
            )
        mm_rows = self.intersect_rows.withColumn(
            "match_array", concat(*match_list)
        ).where(contains(col("match_array"), lit("false")))

        mm_rows = mm_rows.rename({f"{c}_{self.df1_name}": c for c in self.join_columns})

        return mm_rows.select(self.join_columns + return_list)

    def _table_shape(self, df: Any) -> tuple[int, int]:
        return (df.count(), len(df.columns))

    def _row_count(self, df: Any, _cache: Dict[int, int] | None = None) -> int:
        # Prefer counts captured during merge/compare when the caller passes the
        # known result frames (report generation does this).
        if df is self.df1_unq_rows:
            return self._df1_unq_rows_count
        if df is self.df2_unq_rows:
            return self._df2_unq_rows_count
        if df is self.intersect_rows:
            return self._intersect_rows_count
        if _cache is not None:
            key = id(df)
            if key not in _cache:
                _cache[key] = df.count()
            return _cache[key]
        return int(df.count())

    def _select_first_n_columns(self, df: Any, n: int) -> Any:
        return df.select(df.columns[:n])

    def _column_names(self, df: Any) -> List[str]:
        return list(df.columns)


def columns_equal(
    dataframe: "sp.DataFrame",
    col_1: str,
    col_2: str,
    rel_tol: float = 0,
    abs_tol: float = 0,
    ignore_spaces: bool = False,
    ignore_case: bool = False,
    comparators: List[BaseComparator] | None = None,
    symmetric_tolerance: bool = False,
    **kwargs,
) -> "sp.Column":
    """Compare two columns from a dataframe.

    Returns a boolean Snowpark Column for use with ``.withColumn(...)`` /
    ``.with_columns(...)``.

    - Two nulls (np.nan) will evaluate to True.
    - A null and a non-null value will evaluate to False.
    - Numeric values will use the relative and absolute tolerances.
    - Decimal values (decimal.Decimal) will attempt to be converted to floats
      before comparing
    - Non-numeric values (i.e. where np.isclose can't be used) will just
      trigger True on two nulls or exact matches.

    Parameters
    ----------
    dataframe: sp.DataFrame
        DataFrame to do comparison on
    col_1 : str
        The first column to look at
    col_2 : str
        The second column
    rel_tol : float, optional
        Relative tolerance
    abs_tol : float, optional
        Absolute tolerance
    ignore_spaces : bool, optional
        Flag to strip whitespace (including newlines) from string columns
    ignore_case : bool, optional
        Flag to ignore the case of string columns
    comparators: List[BaseComparator] | None = None,
        A list of custom comparator classes to use to compare columns.
    symmetric_tolerance : bool, optional
        If True, compare numeric columns with symmetric ``math.isclose``
        semantics instead of ``np.isclose`` semantics. Default is False.
    **kwargs
        Additional keyword arguments to pass to custom comparators.

    Returns
    -------
    sp.Column
        Boolean Column: True if values match according to the rules above,
        False otherwise.

    Note
    ----
    This used to return a DataFrame with a ``col_match`` column added. It now
    returns a Column expression for use with ``.withColumn`` /
    ``.with_columns``, matching Spark. Custom Snowflake comparators must return
    a Column (or ``None``), not a DataFrame.
    """
    comparators_ = comparators
    if not comparators_:
        # If no comparators are passed, behave as before.
        comparators_ = _SNOWFLAKE_DEFAULT_COMPARATORS

    # only pass symmetric when it is set, so custom comparators that override
    # compare() with the older signature keep working
    symmetric_kwargs = {"symmetric": True} if symmetric_tolerance else {}
    for comparator in comparators_:
        if isinstance(comparator, SnowflakeBooleanComparator):
            compare = comparator.compare(dataframe, col_1, col_2)
        elif isinstance(comparator, SnowflakeNumericComparator):
            compare = comparator.compare(
                dataframe,
                col_1,
                col_2,
                rtol=rel_tol,
                atol=abs_tol,
                **symmetric_kwargs,
            )
        elif isinstance(comparator, SnowflakeStringComparator):
            compare = comparator.compare(
                dataframe,
                col_1,
                col_2,
                ignore_space=ignore_spaces,
                ignore_case=ignore_case,
            )
        elif isinstance(comparator, SnowflakeArrayLikeComparator):
            compare = comparator.compare(dataframe, col_1, col_2)
        else:
            # for custom comparators pass all the available parameters
            # custom comparators can ignore what they don't need.
            compare = comparator.compare(dataframe, col_1, col_2, **kwargs)

        if compare is not None:
            LOG.info(
                f"Using comparator: {comparator.__class__.__name__} for column ({col_1}, {col_2}) comparison."
            )
            return compare

    # No comparator claimed the pair. Fallback to two nulls compare equal,
    # everything else is a mismatch.
    return col(col_1).isNull() & col(col_2).isNull()


def _all_match_columns_expr(match_columns: List[str]) -> "sp.Column":
    """Return a boolean column that is True when every match column is True.

    Builds a balanced ``&`` tree instead of ``reduce(and_, ...)``. A left-nested
    tree is ``O(n)`` deep and can exceed Python's recursion limit when Snowpark
    analyzes wide compares; a balanced tree is only ``O(log n)`` deep.
    """
    conds: List[sp.Column] = [col(c) == True for c in match_columns]  # noqa: E712
    while len(conds) > 1:
        next_level: List[sp.Column] = []
        for i in range(0, len(conds), 2):
            if i + 1 < len(conds):
                next_level.append(conds[i] & conds[i + 1])
            else:
                next_level.append(conds[i])
        conds = next_level
    return conds[0]


def get_merged_columns(
    original_df: "sp.DataFrame", merged_df: "sp.DataFrame", suffix: str
) -> List[str]:
    """Get the columns from an original dataframe, in the new merged dataframe.

    Parameters
    ----------
    original_df : sp.DataFrame
        The original, pre-merge dataframe
    merged_df : sp.DataFrame
        Post-merge with another dataframe, with suffixes added in.
    suffix : str
        What suffix was used to distinguish when the original dataframe was
        overlapping with the other merged dataframe.

    Returns
    -------
    List[str]
        Column list of the original dataframe pre suffix
    """
    columns = []
    for column in original_df.columns:
        if column in merged_df.columns:
            columns.append(column)
        elif f"{column}_{suffix}" in merged_df.columns:
            columns.append(f"{column}_{suffix}")
        else:
            raise ValueError("Column not found: %s", column)
    return columns


def _max_diff_agg(
    dataframe: "sp.DataFrame", col_1: str, col_2: str
) -> "sp.Column | None":
    """Build the aggregate expression for the max absolute difference of two columns.

    Matches the other backends: numeric columns are cast to ``FLOAT``,
    booleans count as 1 and 0, and string columns are parsed with
    ``TRY_CAST``. If any non-null string fails to parse, the max diff is 0
    for the whole column. Null and ``NaN`` differences are ignored. Returns
    ``None`` when either column is any other type (e.g. ``DATE``,
    ``TIMESTAMP``, ``ARRAY``, ``VARIANT``, ``BINARY``), so those columns
    report a max diff of 0. Casting them to ``FLOAT`` would abort the whole
    batched aggregation.

    Parameters
    ----------
    dataframe : sp.DataFrame
        DataFrame containing the two columns.
    col_1 : str
        Name of the first column.
    col_2 : str
        Name of the second column.

    Returns
    -------
    sp.Column or None
        Aggregate expression for the maximum absolute difference, or ``None``
        when the column type has no numeric max diff.
    """
    numeric_types = tuple(NUMERIC_SNOWPARK_TYPES)
    values = []
    cast_failures = []
    for name, dtype in zip(
        (col_1, col_2), _get_column_dtypes(dataframe, col_1, col_2), strict=True
    ):
        if isinstance(dtype, numeric_types):
            values.append(col(name).cast(FloatType()))
        elif isinstance(dtype, BooleanType):
            # No ELSE branch, so a null boolean stays null.
            values.append(when(col(name), lit(1.0)).when(~col(name), lit(0.0)))
        elif isinstance(dtype, StringType):
            parsed = try_cast(col(name), FloatType())
            values.append(parsed)
            cast_failures.append(col(name).is_not_null() & parsed.is_null())
        else:
            LOG.warning(
                f"Cannot calculate max_diff for non-numeric columns: "
                f"{col_1}, {col_2}, defaulting to 0."
            )
            return None
    abs_diff = abs(values[0] - values[1])
    # Snowflake treats NaN as equal to NaN and sorts it above every other
    # value, so NaN differences must be filtered out before MAX.
    max_diff: sp.Column = max_(when(abs_diff != lit("NaN").cast(FloatType()), abs_diff))
    if cast_failures:
        any_failed = count(when(reduce(or_, cast_failures), lit(1))) > 0
        max_diff = when(any_failed, lit(0.0)).otherwise(max_diff)
    return max_diff


def _null_diff_agg(col_1: str, col_2: str) -> "sp.Column":
    """Build the aggregate expression counting rows where exactly one side is null.

    Parameters
    ----------
    col_1 : str
        Name of the first column.
    col_2 : str
        Name of the second column.

    Returns
    -------
    sp.Column
        Aggregate expression counting rows where exactly one of the two
        columns is null.
    """
    col_1_null = is_null(col(col_1))
    col_2_null = is_null(col(col_2))
    # COUNT ignores the NULLs produced by an unmatched WHEN, and is 0 (never
    # NULL) on an empty frame.
    null_diff: sp.Column = count(
        when((~col_1_null & col_2_null) | (col_1_null & ~col_2_null), lit(1))
    )
    return null_diff


def calculate_max_diff(dataframe: "sp.DataFrame", col_1: str, col_2: str) -> float:
    """Get a maximum difference between two columns.

    Parameters
    ----------
    dataframe: sp.DataFrame
        DataFrame to do comparison on
    col_1 : str
        The first column to look at
    col_2 : str
        The second column

    Returns
    -------
    float
        max diff
    """
    # Attempting to coalesce maximum diff for non-numeric results in error, if error return 0 max diff.
    diff = dataframe.select(
        (col(col_1).astype("float") - col(col_2).astype("float")).alias("diff")
    )
    abs_diff = diff.select(abs(col("diff")).alias("abs_diff"))
    max_diff: float = (
        abs_diff.where(is_null(col("abs_diff")) == False)  # noqa: E712
        .agg({"abs_diff": "max"})
        .collect(block=False)
    )
    return max_diff


def calculate_null_diff(dataframe: "sp.DataFrame", col_1: str, col_2: str) -> int:
    """Get the null differences between two columns.

    Parameters
    ----------
    dataframe: sp.DataFrame
        DataFrame to do comparison on
    col_1 : str
        The first column to look at
    col_2 : str
        The second column

    Returns
    -------
    int
        null diff
    """
    nulls_df = dataframe.withColumn(
        "col_1_null",
        when(col(col_1).isNull() == True, lit(True)).otherwise(  # noqa: E712
            lit(False)
        ),
    )
    nulls_df = nulls_df.withColumn(
        "col_2_null",
        when(col(col_2).isNull() == True, lit(True)).otherwise(  # noqa: E712
            lit(False)
        ),
    ).select(["col_1_null", "col_2_null"])

    # (not a and b) or (a and not b)
    null_diff = nulls_df.where(
        ((col("col_1_null") == False) & (col("col_2_null") == True))  # noqa: E712
        | ((col("col_1_null") == True) & (col("col_2_null") == False))  # noqa: E712
    ).count(block=False)

    return null_diff


def _generate_id_within_group(
    dataframe: "sp.DataFrame", join_columns: List[str], order_column_name: str
) -> "sp.DataFrame":
    """Generate an ID column that can be used to deduplicate identical rows.

    The series generated
    is the order within a unique group, and it handles nulls. Requires a ``__index`` column.

    Parameters
    ----------
    dataframe : sp.DataFrame
        The dataframe to operate on
    join_columns : list
        List of strings which are the join columns
    order_column_name: str
        The name of the ``row_number`` column name

    Returns
    -------
    sp.DataFrame
        Original dataframe with the ID column that's unique in each group
    """
    default_value = "DATACOMPY_NULL"
    null_check = False
    default_check = False
    for c in join_columns:
        if dataframe.where(col(c).isNull()).limit(1).collect():
            null_check = True
            break
    for c in [
        column for column, type in dataframe[join_columns].dtypes if "string" in type
    ]:
        if dataframe.where(col(c).isin(default_value)).limit(1).collect():
            default_check = True
            break

    if null_check:
        if default_check:
            raise ValueError(f"{default_value} was found in your join columns")

        return (
            dataframe.select(
                *(col(c).cast("string").alias(c) for c in join_columns + ["__index"])  # noqa: RUF005
            )
            .fillna(default_value)
            .withColumn(
                order_column_name,
                row_number().over(Window.orderBy("__index").partitionBy(join_columns))
                - 1,
            )
            .select(["__index", order_column_name])
        )
    else:
        return (
            dataframe.select(join_columns + ["__index"])  # noqa: RUF005
            .withColumn(
                order_column_name,
                row_number().over(Window.orderBy("__index").partitionBy(join_columns))
                - 1,
            )
            .select(["__index", order_column_name])
        )


def _get_column_dtypes(
    dataframe: "sp.DataFrame", col_1: "str", col_2: "str"
) -> tuple[str, str]:
    """Get the dtypes of two columns.

    Parameters
    ----------
    dataframe: sp.DataFrame
        DataFrame to do comparison on
    col_1 : str
        The first column to look at
    col_2 : str
        The second column

    Returns
    -------
    Tuple(str, str)
        Tuple of base and compare datatype
    """
    df_raw_dtypes = [
        (name, field.datatype)
        for name, field in zip(
            dataframe.schema.names, dataframe.schema.fields, strict=False
        )
    ]
    base_dtype = next(d[1] for d in df_raw_dtypes if d[0] == col_1)
    compare_dtype = next(d[1] for d in df_raw_dtypes if d[0] == col_2)
    return base_dtype, compare_dtype


def _is_comparable(type1: str, type2: str) -> bool:
    """Check if two SnowPark data types can be safely compared.

    Two data types are considered comparable if any of the following apply:
        1. Both data types are the same
        2. Both data types are numeric

    Parameters
    ----------
    type1 : str
        A string representation of a Snowpark data type
    type2 : str
        A string representation of a Snowpark data type

    Returns
    -------
    bool
        True if both data types are comparable
    """
    return (
        type1 == type2
        or (type1 in NUMERIC_SNOWPARK_TYPES and type2 in NUMERIC_SNOWPARK_TYPES)
        or (type1 == StringType and type2 == DateType)
        or (type1 == DateType and type2 == StringType)
        or (type1 == StringType and type2 == TimestampType)
        or (type1 == TimestampType and type2 == StringType)
    )


def temp_column_name(*dataframes) -> str:
    """Get a temp column name that isn't included in columns of any dataframes.

    Parameters
    ----------
    dataframes : list of DataFrames
        The DataFrames to create a temporary column name for

    Returns
    -------
    str
        String column name that looks like '_temp_x' for some integer x
    """
    i = 0
    columns = []
    for dataframe in dataframes:
        columns = columns + list(dataframe.columns)
    columns = set(columns)

    while True:
        temp_column = f"_TEMP_{i}"
        unique = True

        if temp_column in columns:
            i += 1
            unique = False
        if unique:
            return temp_column
