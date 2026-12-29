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
Compare two PySpark SQL DataFrames.

Originally this package was meant to provide similar functionality to
PROC COMPARE in SAS - i.e. human-readable reporting on the difference between
two dataframes.
"""

import logging
from copy import deepcopy
from functools import reduce
from operator import and_
from typing import Any, Dict, List, Tuple

import pandas as pd
import pyspark.sql
from ordered_set import OrderedSet

from datacompy.base import (
    BaseCompare,
    ColumnStat,
    get_column_tolerance,
    temp_column_name,
    validate_tolerance_parameter,
)
from datacompy.comparator import (
    SparkArrayLikeComparator,
    SparkBooleanComparator,
    SparkNumericComparator,
    SparkStringComparator,
)
from datacompy.comparator.base import BaseComparator
from datacompy.comparator.utility import (
    get_spark_column_dtypes,
    get_spark_functions,
    get_spark_window,
    is_spark_connect_dataframe,
)

LOG = logging.getLogger(__name__)


_SPARK_DEFAULT_COMPARATORS = [
    SparkArrayLikeComparator(),
    SparkBooleanComparator(),
    SparkNumericComparator(),
    SparkStringComparator(),
]


def decimal_comparator():
    """Check equality with decimal(X, Y) types.

    Otherwise treated as the string "decimal".
    """

    class DecimalComparator(str):
        def __eq__(self, other):
            return len(other) >= 7 and other[0:7] == "decimal"

    return DecimalComparator("decimal")


NUMERIC_SPARK_TYPES = [
    "tinyint",
    "smallint",
    "int",
    "bigint",
    "float",
    "double",
    decimal_comparator(),
]


class SparkSQLCompare(BaseCompare):
    """Comparison class to be used to compare whether two Spark SQL dataframes are equal.

    Both df1 and df2 should be dataframes containing all of the join_columns,
    with unique column names. Differences between values are compared to
    abs_tol + rel_tol * abs(df2['value']).

    Parameters
    ----------
    spark_session : pyspark.sql.SparkSession
        A ``SparkSession`` to be used to execute Spark commands in the comparison.
    df1 : pyspark.sql.DataFrame
        First dataframe to check
    df2 : pyspark.sql.DataFrame
        Second dataframe to check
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
        A string name for the first dataframe.  This allows the reporting to
        print out an actual name instead of "df1", and allows human users to
        more easily track the dataframes.
    df2_name : str, optional
        A string name for the second dataframe
    ignore_spaces : bool, optional
        Flag to strip whitespace (including newlines) from string columns (including any join
        columns)
    ignore_case : bool, optional
        Flag to ignore the case of string columns
    cast_column_names_lower: bool, optional
        Boolean indicator that controls of column names will be cast into lower case
    custom_comparators : list of ``BaseComparator``, optional
        A list of custom comparator classes to use to compare columns.
    symmetric_tolerance : bool, optional
        If True, numeric columns are compared with symmetric ``math.isclose``
        semantics, ``|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)``, so the
        result does not depend on which dataframe is ``df1``. By default, the
        ``np.isclose`` semantics ``|a - b| <= abs_tol + rel_tol * |b|`` are used.
        The two tolerances combine with ``max`` instead of being added, so with
        both set this can be stricter than the default.
    cache_intermediates : bool, optional
        Flag to enable/disable caching of intermediate DataFrames. Set to False when using
        Databricks Serverless or other environments that don't support caching. Defaults to True.
    """

    def __init__(
        self,
        spark_session: "pyspark.sql.SparkSession",
        df1: "pyspark.sql.DataFrame",
        df2: "pyspark.sql.DataFrame",
        join_columns: List[str] | str,
        abs_tol: float | Dict[str, float] = 0,
        rel_tol: float | Dict[str, float] = 0,
        df1_name: str = "df1",
        df2_name: str = "df2",
        ignore_spaces: bool = False,
        ignore_case: bool = False,
        cast_column_names_lower: bool = True,
        custom_comparators: List[BaseComparator] | None = None,
        cache_intermediates: bool = True,
        symmetric_tolerance: bool = False,
    ) -> None:
        self.cast_column_names_lower = cast_column_names_lower
        self.custom_comparators = custom_comparators or []
        self.symmetric_tolerance = symmetric_tolerance
        self.cache_intermediates = cache_intermediates
        self._sensitive_columns: List[str] | None = None

        # Validate tolerance parameters first
        self._abs_tol_dict = validate_tolerance_parameter(
            abs_tol, "abs_tol", "lower" if cast_column_names_lower else "preserve"
        )
        self._rel_tol_dict = validate_tolerance_parameter(
            rel_tol, "rel_tol", "lower" if cast_column_names_lower else "preserve"
        )

        if isinstance(join_columns, str | int | float):
            self.join_columns = [
                (
                    str(join_columns).lower()
                    if self.cast_column_names_lower
                    else str(join_columns)
                )
            ]
        else:
            self.join_columns = [
                str(c).lower() if self.cast_column_names_lower else str(c)
                for c in join_columns
            ]

        self.spark_session = spark_session
        self._any_dupes: bool = False
        self.df1 = df1
        self.df2 = df2
        self.df1_name = df1_name
        self.df2_name = df2_name
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.ignore_spaces = ignore_spaces
        self.ignore_case = ignore_case
        self.df1_unq_rows: pyspark.sql.DataFrame
        self.df2_unq_rows: pyspark.sql.DataFrame
        self.intersect_rows: pyspark.sql.DataFrame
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
        return self.custom_comparators + _SPARK_DEFAULT_COMPARATORS

    @property
    def df1(self) -> "pyspark.sql.DataFrame":
        """The first dataframe."""
        return self._df1

    @df1.setter
    def df1(self, df1: "pyspark.sql.DataFrame") -> None:
        """Check that it is a dataframe and has the join columns."""
        self._df1 = df1
        self._validate_dataframe(
            "df1", cast_column_names_lower=self.cast_column_names_lower
        )

    @property
    def df2(self) -> "pyspark.sql.DataFrame":
        """The second dataframe."""
        return self._df2

    @df2.setter
    def df2(self, df2: "pyspark.sql.DataFrame") -> None:
        """Check that it is a dataframe and has the join columns."""
        self._df2 = df2
        self._validate_dataframe(
            "df2", cast_column_names_lower=self.cast_column_names_lower
        )

    def hide_sensitive_columns(self, sensitive_columns: List[str]) -> None:
        """Hides sensitive columns of df1 or df2 if applicable in the compare."""
        F = get_spark_functions(self.df1)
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
            cols_to_hide = [col for col in df.columns if col in sensitive_with_suffixes]
            if not cols_to_hide:  # skip if empty
                continue
            # Maintains column ordering for the hide
            select_cols = [
                F.lit("*******").alias(col) if col in cols_to_hide else F.col(col)
                for col in df.columns
            ]
            setattr(self, df_name, df.select(select_cols))

        # Hide columns in intersect_rows
        LOG.debug("Hiding sensitive columns in intersect_rows")
        cols_to_hide = [
            col for col in self.intersect_rows.columns if col in sensitive_with_suffixes
        ]
        if not cols_to_hide:  # skip if empty
            return
        select_cols = [
            F.lit("*******").alias(col) if col in cols_to_hide else F.col(col)
            for col in self.intersect_rows.columns
        ]
        # avoid orphaned cached data (incl. unmasked sensitive vals) in executor memory
        if self.cache_intermediates:
            self.intersect_rows.unpersist()
        self.intersect_rows = self.intersect_rows.select(select_cols)

    def _validate_dataframe(
        self, index: str, cast_column_names_lower: bool = True
    ) -> None:
        """Check that it is a dataframe and has the join columns.

        Parameters
        ----------
        index : str
            The "index" of the dataframe - df1 or df2.
        cast_column_names_lower: bool, optional
            Boolean indicator that controls of column names will be cast into lower case

        Return
        ------
        None
        """
        dataframe = getattr(self, index)

        # On PySpark 4.x the Spark Connect DataFrame subclasses the classic one,
        # so the isinstance check alone would be enough. On 3.5 it does not,
        # hence the second check -- which deliberately avoids importing
        # pyspark.sql.connect, since that package requires the optional grpcio
        # dependency and raises ImportError without it. It must stay specific to
        # the DataFrame class: a check for "any Spark Connect object" would let a
        # Column or a GroupedData through, and the failure would surface later as
        # an unrelated error instead of the TypeError below.
        if not isinstance(dataframe, pyspark.sql.DataFrame) and not (
            is_spark_connect_dataframe(dataframe)
        ):
            raise TypeError(
                f"{index} must be a pyspark.sql.DataFrame or pyspark.sql.connect.dataframe.DataFrame (Spark 3.4.0 and above)"
            )

        if cast_column_names_lower:
            if index == "df1":
                self._df1 = dataframe.toDF(*[str(c).lower() for c in dataframe.columns])
            if index == "df2":
                self._df2 = dataframe.toDF(*[str(c).lower() for c in dataframe.columns])
        else:
            # Don't allow case sensitive columns
            lower_cols = [c.lower() for c in dataframe.columns]
            if len(set(lower_cols)) < len(lower_cols):
                dupes = {
                    c for c in dataframe.columns if lower_cols.count(c.lower()) > 1
                }
                raise ValueError(
                    f"{index} has columns that differ only by case: {dupes}. "
                    "Spark strongly discourages use of case sensitive column names. "
                    "Rename columns to be unique regardless of case. "
                    "See: https://spark.apache.org/docs/latest/api/python/tutorial/"
                    "pandas_on_spark/best_practices.html#do-not-use-duplicated-column-names"
                )

        # Check if join_columns are present in the dataframe
        dataframe = getattr(self, index)  # refresh
        if not set(self.join_columns).issubset(set(dataframe.columns)):
            missing_cols = set(self.join_columns) - set(dataframe.columns)
            raise ValueError(
                f"{index} must have all columns from join_columns: {missing_cols}"
            )

        if len(set(dataframe.columns)) < len(dataframe.columns):
            raise ValueError(f"{index} must have unique column names")

        # groupBy treats null join keys as one group, matching drop_duplicates;
        # countDistinct would ignore nulls and mis-flag a single null key.
        # Alias via temp_column_name so a join column named "count" (or any
        # fixed alias) cannot collide with the aggregate.
        F = get_spark_functions(dataframe)
        dupe_count_col = temp_column_name(dataframe)
        if (
            dataframe.groupBy(*self.join_columns)
            .agg(F.count(F.lit(1)).alias(dupe_count_col))
            .where(F.col(dupe_count_col) > 1)
            .limit(1)
            .count()
            > 0
        ):
            self._any_dupes = True

    def _compare(self, ignore_spaces: bool, ignore_case: bool) -> None:
        """Actually run the comparison.

        This tries to run df1.equals(df2)
        first so that if they're truly equal we can tell.

        This method will log out information about what is different between
        the two dataframes, and will also return a boolean.
        """
        LOG.info(f"Number of columns in common: {len(self.intersect_columns())}")
        LOG.debug("Checking column overlap")
        for c in self.df1_unq_columns():
            LOG.info(f"Column in df1 and not in df2: {c}")
        LOG.info(
            f"Number of columns in df1 and not in df2: {len(self.df1_unq_columns())}"
        )
        for c in self.df2_unq_columns():
            LOG.info(f"Column in df2 and not in df1: {c}")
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
        return OrderedSet(self.df1.columns) - OrderedSet(self.df2.columns)

    def df2_unq_columns(self) -> OrderedSet[str]:
        """Get columns that are unique to df2."""
        return OrderedSet(self.df2.columns) - OrderedSet(self.df1.columns)

    def intersect_columns(self) -> OrderedSet[str]:
        """Get columns that are shared between the two dataframes."""
        return OrderedSet(self.df1.columns) & OrderedSet(self.df2.columns)

    def _dataframe_merge(self, ignore_spaces: bool) -> None:
        """Merge df1 to df2 on the join columns.

        To get df1 - df2, df2 - df1 and df1 & df2.
        """
        LOG.debug("Outer joining")

        df1 = self.df1
        df2 = self.df2
        F = get_spark_functions(df1)
        temp_join_columns = deepcopy(self.join_columns)

        if self._any_dupes:
            LOG.debug("Duplicate rows found, deduping by order of remaining fields")
            # setting internal index
            LOG.info("Adding internal index to dataframes")
            df1 = df1.withColumn("__index", F.monotonically_increasing_id())
            df2 = df2.withColumn("__index", F.monotonically_increasing_id())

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

            # drop index
            LOG.info("Dropping internal index")
            df1 = df1.drop("__index")
            df2 = df2.drop("__index")

        if ignore_spaces:
            df1_dtypes = dict(df1.dtypes)
            df2_dtypes = dict(df2.dtypes)
            df1_trims = {
                column: F.trim(F.col(column))
                for column in self.join_columns
                if df1_dtypes.get(column) == "string"
            }
            df2_trims = {
                column: F.trim(F.col(column))
                for column in self.join_columns
                if df2_dtypes.get(column) == "string"
            }
            # Guard empty maps: Spark Connect asserts on withColumns({}).
            if df1_trims:
                df1 = df1.withColumns(df1_trims)
            if df2_trims:
                df2 = df2.withColumns(df2_trims)

        df1_non_join_columns = OrderedSet(df1.columns) - OrderedSet(temp_join_columns)
        df2_non_join_columns = OrderedSet(df2.columns) - OrderedSet(temp_join_columns)

        df1 = df1.withColumnsRenamed(
            {c: f"{c}_{self.df1_name}" for c in df1_non_join_columns}
        )
        df2 = df2.withColumnsRenamed(
            {c: f"{c}_{self.df2_name}" for c in df2_non_join_columns}
        )

        # generate merge indicator
        df1 = df1.withColumn("_merge_left", F.lit(True))
        df2 = df2.withColumn("_merge_right", F.lit(True))

        df1 = df1.withColumnsRenamed(
            {c: f"{c}_{self.df1_name}" for c in temp_join_columns}
        )
        df2 = df2.withColumnsRenamed(
            {c: f"{c}_{self.df2_name}" for c in temp_join_columns}
        )

        # NULL SAFE Outer join, built with the DataFrame API rather than SQL so
        # that no temp views have to be registered at all. Registering them is a
        # trap either way: fixed names ("df1"/"df2") are replaced by the next
        # comparison on the same session and clobber any user view of that name,
        # while unique names accumulate for the life of the session, because a
        # Spark Connect plan holds the SQL text and re-resolves the views on
        # every action -- so they can never safely be dropped afterwards.
        # eqNullSafe is the DataFrame-API spelling of <=>.
        join_condition = reduce(
            and_,
            [
                df1[f"{c}_{self.df1_name}"].eqNullSafe(df2[f"{c}_{self.df2_name}"])
                for c in temp_join_columns
            ],
        )
        outer_join = df1.join(df2, on=join_condition, how="full_outer")

        outer_join = outer_join.withColumn("_merge", F.lit(None))  # initialize col

        # process merge indicator
        outer_join = outer_join.withColumn(
            "_merge",
            F.when(
                (outer_join["_merge_left"] == True)  # noqa: E712
                & (F.isnull(outer_join["_merge_right"])),
                "left_only",
            )
            .when(
                (F.isnull(outer_join["_merge_left"]))
                & (outer_join["_merge_right"] == True),  # noqa: E712
                "right_only",
            )
            .otherwise("both"),
        )

        # Clean up temp columns for duplicate row matching
        if self._any_dupes:
            outer_join = outer_join.drop(
                *[
                    f"{order_column}_{self.df1_name}",
                    f"{order_column}_{self.df2_name}",
                ],
            )
            df1 = df1.drop(
                *[
                    f"{order_column}_{self.df1_name}",
                    f"{order_column}_{self.df2_name}",
                ],
            )
            df2 = df2.drop(
                *[
                    f"{order_column}_{self.df1_name}",
                    f"{order_column}_{self.df2_name}",
                ],
            )

        df1_cols = get_merged_columns(df1, outer_join, self.df1_name)
        df2_cols = get_merged_columns(df2, outer_join, self.df2_name)

        merge_counts = {
            row["_merge"]: int(row["count"])
            for row in outer_join.groupBy("_merge").count().collect()
        }
        self._df1_unq_rows_count = merge_counts.get("left_only", 0)
        self._df2_unq_rows_count = merge_counts.get("right_only", 0)
        self._intersect_rows_count = merge_counts.get("both", 0)

        LOG.debug("Selecting df1 unique rows")
        self.df1_unq_rows = outer_join[outer_join["_merge"] == "left_only"][df1_cols]
        # Drop the internal merge indicator and restore original (un-suffixed) column names
        self.df1_unq_rows = self.df1_unq_rows.drop("_merge_left").withColumnsRenamed(
            {f"{c}_{self.df1_name}": c for c in self.df1.columns}
        )

        LOG.debug("Selecting df2 unique rows")
        self.df2_unq_rows = outer_join[outer_join["_merge"] == "right_only"][df2_cols]
        # Drop the internal merge indicator and restore original (un-suffixed) column names
        self.df2_unq_rows = self.df2_unq_rows.drop("_merge_right").withColumnsRenamed(
            {f"{c}_{self.df2_name}": c for c in self.df2.columns}
        )

        LOG.info(f"Number of rows in df1 and not in df2: {self._df1_unq_rows_count}")
        LOG.info(f"Number of rows in df2 and not in df1: {self._df2_unq_rows_count}")

        LOG.debug("Selecting intersecting rows")
        self.intersect_rows = outer_join[outer_join["_merge"] == "both"]
        LOG.info(
            "Number of rows in df1 and df2 (not necessarily equal): "
            f"{self._intersect_rows_count}"
        )
        # cache only if enabled
        if self.cache_intermediates:
            LOG.debug("Caching intersect_rows dataframe")
            self.intersect_rows.cache()
        else:
            LOG.debug("Caching disabled - skipping cache() on intersect_rows")

    def _intersect_compare(self, ignore_spaces: bool, ignore_case: bool) -> None:
        """Run the comparison on the intersect dataframe.

        This loops through all columns that are shared between df1 and df2, and
        creates a column column_match which is True for matches, False
        otherwise.
        """
        LOG.debug("Comparing intersection")
        F = get_spark_functions(self.intersect_rows)
        max_diff: float
        null_diff: int
        exprs = {}
        LOG.info("Generating expression columns for comparison")
        for column in self.intersect_columns():
            if column in self.join_columns:
                continue  # same as original: no per-column comparison for join cols

            col_1 = f"{column}_{self.df1_name}"
            col_2 = f"{column}_{self.df2_name}"
            col_match = f"{column}_match"

            exprs[col_match] = columns_equal(
                self.intersect_rows,
                col_1,
                col_2,
                rel_tol=get_column_tolerance(column, self._rel_tol_dict),
                abs_tol=get_column_tolerance(column, self._abs_tol_dict),
                ignore_spaces=ignore_spaces,
                ignore_case=ignore_case,
                comparators=self._get_comparators(),
                symmetric_tolerance=self.symmetric_tolerance,
            )

        if exprs:
            # Guarded because Spark Connect asserts on an empty column mapping,
            # where classic Spark treats it as a no-op. This is reached when the
            # dataframes share nothing but the join columns.
            self.intersect_rows = self.intersect_rows.withColumns(exprs)

        # Every per-column statistic (match count, max diff, null diff) plus the
        # row count and all-columns matching-row count is gathered in a single
        # aggregation, so the comparison runs one Spark job here no matter how
        # many columns are compared. Computing them column by column used to
        # cost 2 jobs per column on top of this. Results are read back by
        # position, so no alias can collide with a user column name.
        agg_exprs = [F.count(F.lit(1))]
        stat_positions: Dict[str, Tuple[int, int | None, int]] = {}
        match_columns: List[str] = []
        for column in self.intersect_columns():
            if column in self.join_columns:
                continue
            match_columns.append(f"{column}_match")
            col_1 = f"{column}_{self.df1_name}"
            col_2 = f"{column}_{self.df2_name}"
            match_pos = len(agg_exprs)
            agg_exprs.append(
                F.sum(F.when(F.col(f"{column}_match") == True, 1).otherwise(0))  # noqa: E712
            )
            max_diff_agg = _max_diff_agg(self.intersect_rows, col_1, col_2)
            max_diff_pos: int | None = None
            if max_diff_agg is not None:
                max_diff_pos = len(agg_exprs)
                agg_exprs.append(max_diff_agg)
            null_diff_pos = len(agg_exprs)
            agg_exprs.append(_null_diff_agg(self.intersect_rows, col_1, col_2))
            stat_positions[column] = (match_pos, max_diff_pos, null_diff_pos)

        matching_rows_pos: int | None = None
        if match_columns:
            all_match = reduce(
                and_,
                (F.col(col) == True for col in match_columns),  # noqa: E712
            )
            matching_rows_pos = len(agg_exprs)
            agg_exprs.append(F.sum(F.when(all_match, 1).otherwise(0)))

        # A global aggregation always returns exactly one row.
        stats = self.intersect_rows.agg(*agg_exprs).collect()[0]
        all_rows_count = stats[0]
        self._intersect_rows_count = int(all_rows_count)
        self._matching_rows_count = (
            int(stats[matching_rows_pos] or 0)
            if matching_rows_pos is not None
            else self._intersect_rows_count
        )

        # metric calculation
        for column in self.intersect_columns():
            col_match = f"{column}_match"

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
                match_cnt = stats[match_pos] or 0
                max_diff = (
                    _max_diff_result(stats[max_diff_pos])
                    if max_diff_pos is not None
                    else 0
                )
                null_diff = stats[null_diff_pos] or 0

            if row_cnt > 0:
                match_rate = float(match_cnt) / row_cnt
            else:
                match_rate = 0
            LOG.info(f"{column}: {match_cnt} / {row_cnt} ({match_rate:.2%}) match")

            col1_dtype, _ = _get_column_dtypes(self.df1, column, column)
            col2_dtype, _ = _get_column_dtypes(self.df2, column, column)

            self.column_stats.append(
                {
                    "column": column,
                    "match_column": col_match,
                    "match_cnt": match_cnt,
                    "unequal_cnt": row_cnt - match_cnt,
                    "dtype1": str(col1_dtype),
                    "dtype2": str(col2_dtype),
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
        """
        return (
            (ignore_extra_columns or self.all_columns_match())
            and self.all_rows_overlap()
            and self.intersect_rows_match()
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
        return (
            self.df2_unq_columns() == set()
            and self._df2_unq_rows_count == 0
            and self.intersect_rows_match()
        )

    def sample_mismatch(
        self, column: str, sample_count: int = 10, for_display: bool = False
    ) -> "pyspark.sql.DataFrame":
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
        pyspark.sql.DataFrame
            A sample of the intersection dataframe, containing only the
            "pertinent" columns, for rows that don't match on the provided
            column.
        """
        F = get_spark_functions(self.intersect_rows)
        if not self.only_join_columns() and column not in self.join_columns:
            mismatch_cols = [
                *[F.col(f"{c}_{self.df1_name}").alias(c) for c in self.join_columns],
                f"{column}_{self.df1_name}",
                f"{column}_{self.df2_name}",
            ]
            mismatch_df = self.intersect_rows.where(
                F.col(f"{column}_match") == False  # noqa: E712
            ).select(mismatch_cols)

            if for_display:
                mismatch_df = mismatch_df.withColumnsRenamed(
                    {
                        f"{column}_{self.df1_name}": f"{column} ({self.df1_name})",
                        f"{column}_{self.df2_name}": f"{column} ({self.df2_name})",
                    }
                )
        else:
            mismatch_df = self.df1_unq_rows[[column]].union(self.df2_unq_rows[[column]])

        return mismatch_df.limit(sample_count)

    def all_mismatch(
        self, ignore_matching_cols: bool = False
    ) -> "pyspark.sql.DataFrame":
        """Get all rows with any columns that have a mismatch.

        Returns all df1 and df2 versions of the columns and join
        columns.

        Parameters
        ----------
        ignore_matching_cols : bool, optional
            Whether showing the matching columns in the output or not. The default is False.

        Returns
        -------
        pyspark.sql.DataFrame
            All rows of the intersection dataframe, containing any columns, that don't match.
        """
        F = get_spark_functions(self.intersect_rows)
        match_list = []
        return_list = []
        if self.only_join_columns():
            LOG.info("Only join keys in data, returning mismatches based on unq_rows")
            to_return = self.df1_unq_rows[self.join_columns].union(
                self.df2_unq_rows[self.join_columns]
            )
            return to_return

        # get the match cols to aggregate
        match_cols = [c for c in self.intersect_rows.columns if c.endswith("_match")]

        if match_cols:
            agg_exprs = [
                F.sum(F.when(F.col(c) == False, 1).otherwise(0)).alias(f"{c}_count")  # noqa: E712
                for c in match_cols
            ]
            mismatch_counts = self.intersect_rows.agg(*agg_exprs).first()
        else:
            mismatch_counts = {}

        for c in self.intersect_rows.columns:
            if c.endswith("_match"):
                orig_col_name = c[:-6]

                # SUM over zero rows is NULL, so default to 0 the way
                # _intersect_compare does: with an empty intersection every
                # count comes back None and the comparison would raise.
                if not ignore_matching_cols or (
                    ignore_matching_cols and (mismatch_counts[f"{c}_count"] or 0) > 0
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
            to_return = self.df1_unq_rows[self.join_columns].union(
                self.df2_unq_rows[self.join_columns]
            )
            return to_return

        mm_rows = self.intersect_rows.withColumn(
            "match_array", F.array(match_list)
        ).where(F.array_contains("match_array", False))

        mm_rows = mm_rows.withColumnsRenamed(
            {f"{c}_{self.df1_name}": c for c in self.join_columns}
        )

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
    dataframe: "pyspark.sql.DataFrame",
    col_1: str,
    col_2: str,
    rel_tol: float = 0,
    abs_tol: float = 0,
    ignore_spaces: bool = False,
    ignore_case: bool = False,
    comparators: List[BaseComparator] | None = None,
    symmetric_tolerance: bool = False,
    **kwargs,
) -> "pyspark.sql.Column":
    """Compare if two columns are considered equal, returns a boolean Spark Column to be used in a `.withColumn(...)` statement.

    Returns a True/False series with the same index as column 1.

    - Two nulls (np.nan) will evaluate to True.
    - A null and a non-null value will evaluate to False.
    - Numeric values will use the relative and absolute tolerances.
    - Decimal values (decimal.Decimal) will attempt to be converted to floats
      before comparing
    - Non-numeric values (i.e. where np.isclose can't be used) will just
      trigger True on two nulls or exact matches.

    Parameters
    ----------
    dataframe: pyspark.sql.DataFrame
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
    pyspark.sql.Column
        Boolean Spark Column: True if values match according to the rules above, False otherwise.

    Example
    -------
    >>> from pyspark.sql import SparkSession
    >>> spark = SparkSession.builder.getOrCreate()
    >>> df = spark.createDataFrame([
    ...     (1, 1.1, "ABC", None),
    ...     (2, 2.0, "DEF ", 4.0),
    ...     (3, None, "ghi", 5.0)
    ... ], ["id", "col1", "col2", "col3"])
    >>> # Compare numeric columns with tolerance
    >>> df = df.withColumn("col1_equals_col3", columns_equal(df, "col1", "col3", rel_tol=0.1))
    >>> # Compare string columns ignoring case and spaces
    >>> df = df.withColumn("col2_normalized", columns_equal(df, "col2", "col2", ignore_spaces=True, ignore_case=True))

    Note
    ----
    Starting in version 0.18.0, the behavior of this function was changed so rather than returning
    a DataFrame a Column expression is returned.
    """
    comparators_ = comparators

    if not comparators_:
        # If no comparators are passed, behave as before.
        comparators_ = _SPARK_DEFAULT_COMPARATORS

    # only pass symmetric when it is set, so custom comparators that override
    # compare() with the older signature keep working
    symmetric_kwargs = {"symmetric": True} if symmetric_tolerance else {}
    for comparator in comparators_:
        if isinstance(comparator, SparkBooleanComparator):
            compare = comparator.compare(dataframe, col_1, col_2)
        elif isinstance(comparator, SparkNumericComparator):
            compare = comparator.compare(
                dataframe,
                col_1,
                col_2,
                rtol=rel_tol,
                atol=abs_tol,
                **symmetric_kwargs,
            )
        elif isinstance(comparator, SparkStringComparator):
            compare = comparator.compare(
                dataframe,
                col_1,
                col_2,
                ignore_space=ignore_spaces,
                ignore_case=ignore_case,
            )
        elif isinstance(comparator, SparkArrayLikeComparator):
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
    F = get_spark_functions(dataframe)
    return F.col(col_1).isNull() & F.col(col_2).isNull()


def get_merged_columns(
    original_df: "pyspark.sql.DataFrame",
    merged_df: "pyspark.sql.DataFrame",
    suffix: str,
) -> List[str]:
    """Get the columns from an original dataframe, in the new merged dataframe.

    Parameters
    ----------
    original_df : pyspark.sql.DataFrame
        The original, pre-merge dataframe
    merged_df : pyspark.sql.DataFrame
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
    for c in original_df.columns:
        if c in merged_df.columns:
            columns.append(c)
        elif c + "_" + suffix in merged_df.columns:
            columns.append(c + "_" + suffix)
        else:
            raise ValueError("Column not found: %s", c)
    return columns


def _max_diff_agg(
    dataframe: "pyspark.sql.DataFrame", col_1: str, col_2: str
) -> "pyspark.sql.Column | None":
    """Build the aggregate expression for the max absolute difference of two columns.

    Values are cast to double with ``TRY_CAST``, so non-numeric strings become
    null instead of raising under ANSI mode, and ``NaN`` differences are
    ignored. Returns ``None`` when either column is a type that ``TRY_CAST``
    cannot turn into a double: ``ARRAY``, ``MAP``, ``STRUCT``, ``BINARY``,
    ``INTERVAL``, ``TIMESTAMP_NTZ`` and ``DATE``. Both Spark 3.5 and 4 reject
    ``TRY_CAST(<type> AS DOUBLE)`` for these at analysis time (``TRY_CAST``
    uses ``canTryCast``/``canAnsiCast``, which disallows e.g.
    ``DateType -> NumericType``), and any one of them would abort the whole
    aggregation, so this is a crash fix on both major versions rather than
    preservation of 3.5 behavior. The legacy ``CAST`` returns NULL for
    ``DATE`` on 3.5, but this path uses ``TRY_CAST``.

    Parameters
    ----------
    dataframe : pyspark.sql.DataFrame
        DataFrame containing the two columns.
    col_1 : str
        Name of the first column.
    col_2 : str
        Name of the second column.

    Returns
    -------
    pyspark.sql.Column or None
        Aggregate expression for the maximum absolute difference, or ``None``
        when the column type has no numeric max diff.
    """
    F = get_spark_functions(dataframe)
    dtype1, dtype2 = get_spark_column_dtypes(dataframe, col_1, col_2)
    uncastable = (
        "array",
        "date",
        "map",
        "struct",
        "binary",
        "interval",
        "timestamp_ntz",
    )
    if dtype1.startswith(uncastable) or dtype2.startswith(uncastable):
        LOG.warning(
            f"Cannot calculate max_diff for non-castable columns: "
            f"{col_1}, {col_2}, defaulting to 0."
        )
        return None
    abs_diff = F.abs(
        F.expr(f"TRY_CAST(`{col_1}` AS DOUBLE)")
        - F.expr(f"TRY_CAST(`{col_2}` AS DOUBLE)")
    )
    # abs_diff is null when either side is null (or the TRY_CAST fails); that
    # null flows through the WHEN result (the condition itself is True), and
    # MAX ignores it. NaN differences take the other branch.
    max_diff: pyspark.sql.Column = F.max(F.when(~F.isnan(abs_diff), abs_diff))
    return max_diff


def _max_diff_result(max_diff: Any) -> float:
    """Normalise the collected max diff, mapping no comparable values to 0.

    Parameters
    ----------
    max_diff : Any
        Value returned by the max-diff aggregation; may be ``None`` or ``NaN``.

    Returns
    -------
    float
        The max diff, or 0 when there is no comparable value.
    """
    if max_diff is None or pd.isna(max_diff):
        return 0
    return max_diff  # type: ignore[no-any-return]


def _null_diff_agg(
    dataframe: "pyspark.sql.DataFrame", col_1: str, col_2: str
) -> "pyspark.sql.Column":
    """Build the aggregate expression counting rows where exactly one side is null.

    Parameters
    ----------
    dataframe : pyspark.sql.DataFrame
        DataFrame containing the two columns.
    col_1 : str
        Name of the first column.
    col_2 : str
        Name of the second column.

    Returns
    -------
    pyspark.sql.Column
        Aggregate expression counting rows where exactly one of the two
        columns is null.
    """
    F = get_spark_functions(dataframe)
    col_1_null = F.col(col_1).isNull()
    col_2_null = F.col(col_2).isNull()
    # COUNT ignores the NULLs produced by an unmatched WHEN, and is 0 (never
    # NULL) on an empty frame.
    null_diff: pyspark.sql.Column = F.count(
        F.when((~col_1_null & col_2_null) | (col_1_null & ~col_2_null), 1)
    )
    return null_diff


def calculate_max_diff(
    dataframe: "pyspark.sql.DataFrame", col_1: str, col_2: str
) -> float:
    """Get a maximum difference between two columns.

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
    float
        max diff
    """
    max_diff_agg = _max_diff_agg(dataframe, col_1, col_2)
    if max_diff_agg is None:
        return 0
    return _max_diff_result(dataframe.agg(max_diff_agg).collect()[0][0])


def calculate_null_diff(
    dataframe: "pyspark.sql.DataFrame", col_1: str, col_2: str
) -> int:
    """Get the null differences between two columns.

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
    int
        null diff
    """
    null_diff: int = (
        dataframe.agg(_null_diff_agg(dataframe, col_1, col_2)).collect()[0][0] or 0
    )
    return null_diff


def _generate_id_within_group(
    dataframe: "pyspark.sql.DataFrame", join_columns: List[str], order_column_name: str
) -> "pyspark.sql.DataFrame":
    """Generate an ID column that can be used to deduplicate identical rows.

    The series generated
    is the order within a unique group, and it handles nulls. Requires a ``__index`` column.

    Parameters
    ----------
    dataframe : pyspark.sql.DataFrame
        The dataframe to operate on
    join_columns : list
        List of strings which are the join columns
    order_column_name: str
        The name of the ``row_number`` column name

    Returns
    -------
    pyspark.sql.DataFrame
        Original dataframe with the ID column that's unique in each group
    """
    F = get_spark_functions(dataframe)
    Window = get_spark_window(dataframe)
    default_value = "DATACOMPY_NULL"
    null_cols = [f"any(isnull({c}))" for c in join_columns]
    default_cols = [
        f"any(CAST({c} AS STRING) == '{default_value}')" for c in join_columns
    ]

    null_check = any(list(dataframe.selectExpr(null_cols).first()))
    default_check = any(list(dataframe.selectExpr(default_cols).first()))

    if null_check:
        if default_check:
            raise ValueError(f"{default_value} was found in your join columns")

        return (
            dataframe.select(
                *(F.col(c).cast("string").alias(c) for c in [*join_columns, "__index"])
            )
            .fillna(default_value)
            .withColumn(
                order_column_name,
                F.row_number().over(Window.orderBy("__index").partitionBy(join_columns))
                - 1,
            )
            .select(["__index", order_column_name])
        )
    else:
        return (
            dataframe.select([*join_columns, "__index"])
            .withColumn(
                order_column_name,
                F.row_number().over(Window.orderBy("__index").partitionBy(join_columns))
                - 1,
            )
            .select(["__index", order_column_name])
        )


def _get_column_dtypes(
    dataframe: "pyspark.sql.DataFrame", col_1: "str", col_2: "str"
) -> Tuple[str, str]:
    """Get the dtypes of two columns.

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
    Tuple(str, str)
        Tuple of base and compare datatype
    """
    base_dtype = next(d[1] for d in dataframe.dtypes if d[0] == col_1)
    compare_dtype = next(d[1] for d in dataframe.dtypes if d[0] == col_2)
    return base_dtype, compare_dtype


def _is_comparable(type1: str, type2: str) -> bool:
    """Check if two Spark data types can be safely compared.

    Two data types are considered comparable if any of the following apply:
        1. Both data types are the same
        2. Both data types are numeric

    Parameters
    ----------
    type1 : str
        A string representation of a Spark data type
    type2 : str
        A string representation of a Spark data type

    Returns
    -------
    bool
        True if both data types are comparable
    """
    return (
        type1 == type2
        or (type1 in NUMERIC_SPARK_TYPES and type2 in NUMERIC_SPARK_TYPES)
        or ({type1, type2} == {"string", "timestamp"})
        or ({type1, type2} == {"string", "date"})
    )
