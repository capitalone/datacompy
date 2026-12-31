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
Compare two Pandas DataFrames.

Originally this package was meant to provide similar functionality to
PROC COMPARE in SAS - i.e. human-readable reporting on the difference between
two dataframes.
"""

import logging
from typing import Any, Dict, List, cast

import numpy as np
import pandas as pd
from ordered_set import OrderedSet

from datacompy.base import (
    BaseCompare,
    ColumnStat,
    get_column_tolerance,
    temp_column_name,
    validate_tolerance_parameter,
)
from datacompy.comparator import (
    PandasArrayLikeComparator,
    PandasBooleanComparator,
    PandasNumericComparator,
    PandasStringComparator,
)
from datacompy.comparator.base import BaseComparator
from datacompy.comparator.string import pandas_normalize_string_column

LOG = logging.getLogger(__name__)


_PANDAS_DEFAULT_COMPARATORS = [
    PandasArrayLikeComparator(),
    PandasBooleanComparator(),
    PandasNumericComparator(),
    PandasStringComparator(),
]


# The nullable dtype that holds the same integers as each 64-bit numpy dtype.
_NULLABLE_INTEGER = {"int64": "Int64", "uint64": "UInt64"}


class PandasCompare(BaseCompare):
    """Comparison class to be used to compare whether two dataframes as equal.

    Both df1 and df2 should be dataframes containing all of the join_columns,
    with unique column names. Differences between values are compared to
    abs_tol + rel_tol * abs(df2['value']).

    Parameters
    ----------
    df1 : pandas ``DataFrame``
        First dataframe to check
    df2 : pandas ``DataFrame``
        Second dataframe to check
    join_columns : list or str, optional
        Column(s) to join dataframes on. If a string is passed in, that one
        column will be used. ``join_columns`` or ``on_index`` must be set, but not both.
    on_index : bool, optional
        If True, the index will be used to join the two dataframes. If both
        ``join_columns`` and ``on_index`` are provided, an exception will be
        raised.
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
        columns). Excludes categoricals.
    ignore_case : bool, optional
        Flag to ignore the case of string columns. Excludes categoricals.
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
    """

    def __init__(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        join_columns: List[str] | str | None = None,
        on_index: bool = False,
        abs_tol: float | Dict[str, float] = 0,
        rel_tol: float | Dict[str, float] = 0,
        df1_name: str = "df1",
        df2_name: str = "df2",
        ignore_spaces: bool = False,
        ignore_case: bool = False,
        cast_column_names_lower: bool = True,
        custom_comparators: List[BaseComparator] | None = None,
        symmetric_tolerance: bool = False,
    ) -> None:
        self.cast_column_names_lower = cast_column_names_lower
        self.custom_comparators = custom_comparators or []
        self.symmetric_tolerance = symmetric_tolerance
        self._sensitive_columns: List[str] | None = None

        # Validate tolerance parameters first
        self._abs_tol_dict = validate_tolerance_parameter(
            abs_tol, "abs_tol", "lower" if cast_column_names_lower else "preserve"
        )
        self._rel_tol_dict = validate_tolerance_parameter(
            rel_tol, "rel_tol", "lower" if cast_column_names_lower else "preserve"
        )

        if on_index and join_columns is not None:
            raise ValueError("Only provide on_index or join_columns")
        elif not on_index and join_columns is None:
            raise ValueError(
                "Either join_columns must be provide or on_index must be True"
            )
        elif on_index:
            self.on_index = True
            self.join_columns = []
        elif isinstance(join_columns, str | int | float):
            self.join_columns = [
                str(join_columns).lower()
                if self.cast_column_names_lower
                else str(join_columns)
            ]
            self.on_index = False
        else:
            self.join_columns = [
                str(col).lower() if self.cast_column_names_lower else str(col)
                for col in cast(List[str], join_columns)
            ]
            self.on_index = False

        self._any_dupes: bool = False
        self.df1 = df1
        self.df2 = df2
        self.df1_name = df1_name
        self.df2_name = df2_name
        self.abs_tol = abs_tol
        self.rel_tol = rel_tol
        self.ignore_spaces = ignore_spaces
        self.ignore_case = ignore_case
        self.df1_unq_rows: pd.DataFrame
        self.df2_unq_rows: pd.DataFrame
        self.intersect_rows: pd.DataFrame
        self._matching_rows_count = 0
        self.column_stats: List[ColumnStat] = []
        self._compare(ignore_spaces=ignore_spaces, ignore_case=ignore_case)

    def _get_comparators(self) -> List[BaseComparator]:
        """Build and return the list of comparators to be used.

        Custom comparators are placed first, followed by the default ones.
        """
        return self.custom_comparators + _PANDAS_DEFAULT_COMPARATORS

    @property
    def df1(self) -> pd.DataFrame:
        """The first dataframe."""
        return self._df1

    @df1.setter
    def df1(self, df1: pd.DataFrame) -> None:
        """Set df1 and then validate it."""
        self._df1 = df1
        self._validate_dataframe(
            "df1", cast_column_names_lower=self.cast_column_names_lower
        )

    @property
    def df2(self) -> pd.DataFrame:
        """The second dataframe."""
        return self._df2

    @df2.setter
    def df2(self, df2: pd.DataFrame) -> None:
        """Set df2 and then validate it."""
        self._df2 = df2
        self._validate_dataframe(
            "df2", cast_column_names_lower=self.cast_column_names_lower
        )

    def hide_sensitive_columns(self, sensitive_columns: List[str]) -> None:
        """Hides sensitive columns of df1 or df2 if applicable in the compare."""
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
            cols_to_hide = [col for col in df.columns if col in sensitive]
            for col in cols_to_hide:
                df[col] = "*******"

        # Hide columns in intersect_rows
        LOG.debug("Hiding sensitive columns in intersect_rows")
        cols_to_hide = [
            col for col in self.intersect_rows.columns if col in sensitive_with_suffixes
        ]
        for col in cols_to_hide:
            self.intersect_rows[col] = "*******"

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
        """
        dataframe = getattr(self, index)
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"{index} must be a pandas DataFrame")

        if cast_column_names_lower:
            dataframe.columns = pd.Index(
                [str(col).lower() for col in dataframe.columns]
            )
        else:
            dataframe.columns = pd.Index([str(col) for col in dataframe.columns])

        # Check if join_columns are present in the dataframe
        if not set(self.join_columns).issubset(set(dataframe.columns)):
            missing_cols = set(self.join_columns) - set(dataframe.columns)
            raise ValueError(
                f"{index} must have all columns from join_columns: {missing_cols}"
            )

        if len(set(dataframe.columns)) < len(dataframe.columns):
            raise ValueError(f"{index} must have unique column names")

        if self.on_index:
            if dataframe.index.duplicated().sum() > 0:
                self._any_dupes = True
        else:
            if len(dataframe.drop_duplicates(subset=self.join_columns)) < len(
                dataframe
            ):
                self._any_dupes = True

    def _compare(self, ignore_spaces: bool, ignore_case: bool) -> None:
        """Run the comparison.

        This tries to run df1.equals(df2)
        first so that if they're truly equal we can tell.

        This method will log out information about what is different between
        the two dataframes, and will also return a boolean.
        """
        LOG.debug("Checking equality")
        if self.df1.equals(self.df2):
            LOG.info("df1 Pandas.DataFrame.equals df2")
        else:
            LOG.info("df1 does not Pandas.DataFrame.equals df2")
        LOG.info(f"Number of columns in common: {len(self.intersect_columns())}")
        LOG.debug("Checking column overlap")
        for col in self.df1_unq_columns():
            LOG.info(f"Column in df1 and not in df2: {col}")
        LOG.info(
            f"Number of columns in df1 and not in df2: {len(self.df1_unq_columns())}"
        )
        for col in self.df2_unq_columns():
            LOG.info(f"Column in df2 and not in df1: {col}")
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

        To get df1 - df2, df2 - df1
        and df1 & df2.

        If ``on_index`` is True, this will join on index values, otherwise it
        will join on the ``join_columns``.

        Notes
        -----
        The caller's frames are not modified. The normalized join keys and the
        temporary duplicate/order columns go on shallow copies. ``deep=False`` is
        enough because only whole columns are assigned to the copies; an in-place
        write to a shared array would leak back on pandas 2.x, where copy-on-write
        is not the default.
        """
        params: Dict[str, Any]
        index_column: str
        df1 = self.df1.copy(deep=False)
        df2 = self.df2.copy(deep=False)
        LOG.debug("Outer joining")
        # Skip normalization for empty frames: str.strip() on an empty
        # Arrow-backed column drops its chunks to zero, which causes pandas
        # merge to call pa.chunked_array([]) and raise ArrowInvalid when
        # multiple join columns are present. See issue #514.
        if len(df1) > 0 or len(df2) > 0:
            for column in self.join_columns:
                df1[column] = pandas_normalize_string_column(
                    df1[column], ignore_spaces=ignore_spaces, ignore_case=False
                )
                df2[column] = pandas_normalize_string_column(
                    df2[column], ignore_spaces=ignore_spaces, ignore_case=False
                )

        # Stripping spaces can make distinct join keys equal, so look for
        # duplicates again on the normalized keys.
        if ignore_spaces and not self.on_index and not self._any_dupes:
            self._any_dupes = bool(
                df1.duplicated(subset=self.join_columns).any()
                or df2.duplicated(subset=self.join_columns).any()
            )

        if self._any_dupes:
            LOG.debug("Duplicate rows found, deduping by order of remaining fields")
            # Bring index into a column
            if self.on_index:
                index_column = temp_column_name(df1, df2)
                df1[index_column] = df1.index
                df2[index_column] = df2.index
                temp_join_columns = [index_column]
            else:
                temp_join_columns = list(self.join_columns)

            # Create order column for uniqueness of match
            order_column = temp_column_name(df1, df2)
            df1[order_column] = generate_id_within_group(df1, temp_join_columns)
            df2[order_column] = generate_id_within_group(df2, temp_join_columns)
            temp_join_columns.append(order_column)

            params = {"on": temp_join_columns}
        elif self.on_index:
            params = {"left_index": True, "right_index": True}
        else:
            params = {"on": self.join_columns}

        # Rows found in only one frame make the outer merge turn numpy integer
        # columns into float64, which rounds values above 2**53. Merge those
        # columns as nullable integers, then restore their dtype below.
        df1_large_ints = _large_integer_dtypes(self.df1, self.join_columns)
        df2_large_ints = _large_integer_dtypes(self.df2, self.join_columns)
        if df1_large_ints:
            df1 = df1.astype(
                {col: _NULLABLE_INTEGER[name] for col, name in df1_large_ints.items()}
            )
        if df2_large_ints:
            df2 = df2.astype(
                {col: _NULLABLE_INTEGER[name] for col, name in df2_large_ints.items()}
            )

        outer_join = df1.merge(
            df2,
            how="outer",
            suffixes=("_" + self.df1_name, "_" + self.df2_name),
            indicator=True,
            **params,
        )

        # Clean up temp columns for duplicate row matching
        if self._any_dupes:
            if self.on_index:
                outer_join.set_index(keys=index_column, drop=True, inplace=True)
            outer_join.drop(labels=order_column, axis=1, inplace=True)

        df1_cols = get_merged_columns(self.df1, outer_join, self.df1_name)
        df2_cols = get_merged_columns(self.df2, outer_join, self.df2_name)

        LOG.debug("Selecting df1 unique rows")
        self.df1_unq_rows = outer_join[outer_join["_merge"] == "left_only"][
            df1_cols
        ].copy()
        self.df1_unq_rows.columns = self.df1.columns
        if df1_large_ints:
            self.df1_unq_rows = self.df1_unq_rows.astype(df1_large_ints)

        LOG.debug("Selecting df2 unique rows")
        self.df2_unq_rows = outer_join[outer_join["_merge"] == "right_only"][
            df2_cols
        ].copy()
        self.df2_unq_rows.columns = self.df2.columns
        if df2_large_ints:
            self.df2_unq_rows = self.df2_unq_rows.astype(df2_large_ints)
        LOG.info(f"Number of rows in df1 and not in df2: {len(self.df1_unq_rows)}")
        LOG.info(f"Number of rows in df2 and not in df1: {len(self.df2_unq_rows)}")

        LOG.debug("Selecting intersecting rows")
        self.intersect_rows = outer_join[outer_join["_merge"] == "both"].copy()
        if df1_large_ints or df2_large_ints:
            merged_names1 = dict(zip(self.df1.columns, df1_cols, strict=True))
            merged_names2 = dict(zip(self.df2.columns, df2_cols, strict=True))
            self.intersect_rows = self.intersect_rows.astype(
                {merged_names1[col]: name for col, name in df1_large_ints.items()}
                | {merged_names2[col]: name for col, name in df2_large_ints.items()}
            )
        LOG.info(
            f"Number of rows in df1 and df2 (not necessarily equal): {len(self.intersect_rows)}"
        )

    def _intersect_compare(self, ignore_spaces: bool, ignore_case: bool) -> None:
        """Run the comparison on the intersect dataframe.

        This loops through all columns that are shared between df1 and df2, and
        creates a column column_match which is True for matches, False
        otherwise.
        """
        LOG.debug("Comparing intersection")

        match_columns: Dict[str, pd.Series] = {}

        for column in self.intersect_columns():
            if column in self.join_columns:
                col_match = f"{column}_match"
                match_cnt = len(self.intersect_rows)
                if not self.only_join_columns():
                    row_cnt = len(self.intersect_rows)
                else:
                    row_cnt = (
                        len(self.intersect_rows)
                        + len(self.df1_unq_rows)
                        + len(self.df2_unq_rows)
                    )
                max_diff = 0.0
                null_diff = 0
            else:
                row_cnt = len(self.intersect_rows)
                col_1 = f"{column}_{self.df1_name}"
                col_2 = f"{column}_{self.df2_name}"
                col_match = f"{column}_match"
                match_series = columns_equal(
                    col_1=self.intersect_rows[col_1],
                    col_2=self.intersect_rows[col_2],
                    rel_tol=get_column_tolerance(column, self._rel_tol_dict),
                    abs_tol=get_column_tolerance(column, self._abs_tol_dict),
                    ignore_spaces=ignore_spaces,
                    ignore_case=ignore_case,
                    comparators=self._get_comparators(),
                    symmetric_tolerance=self.symmetric_tolerance,
                )
                match_columns[col_match] = match_series
                match_cnt = match_series.sum()
                max_diff = calculate_max_diff(
                    self.intersect_rows[col_1], self.intersect_rows[col_2]
                )
                null_diff = (
                    (self.intersect_rows[col_1].isnull())
                    ^ (self.intersect_rows[col_2].isnull())
                ).sum()

            if row_cnt > 0:
                match_rate = float(match_cnt) / row_cnt
            else:
                match_rate = 0
            LOG.info(f"{column}: {match_cnt} / {row_cnt} ({match_rate:.2%}) match")

            self.column_stats.append(
                {
                    "column": column,
                    "match_column": col_match,
                    "match_cnt": match_cnt,
                    "unequal_cnt": row_cnt - match_cnt,
                    "dtype1": str(self.df1[column].dtype.__repr__())
                    if str(self.df1[column].dtype) == "string"
                    else str(self.df1[column].dtype),
                    "dtype2": str(self.df2[column].dtype.__repr__())
                    if str(self.df2[column].dtype) == "string"
                    else str(self.df2[column].dtype),
                    "all_match": all(
                        (
                            self.df1[column].dtype == self.df2[column].dtype,
                            row_cnt == match_cnt,
                        )
                    ),
                    "max_diff": max_diff,
                    "null_diff": null_diff,
                    "rel_tol": get_column_tolerance(column, self._rel_tol_dict),
                    "abs_tol": get_column_tolerance(column, self._abs_tol_dict),
                }
            )

        if match_columns:
            match_df = pd.DataFrame(match_columns)
            self._matching_rows_count = int(match_df.all(axis=1).sum())
            self.intersect_rows = pd.concat([self.intersect_rows, match_df], axis=1)
        else:
            self._matching_rows_count = len(self.intersect_rows)

    def all_columns_match(self) -> bool:
        """Whether the columns all match in the dataframes."""
        return self.df1_unq_columns() == self.df2_unq_columns() == set()

    def all_rows_overlap(self) -> bool:
        """Whether the rows are all present in both dataframes.

        Returns
        -------
        bool
            True if all rows in df1 are in df2 and vice versa (based on
            existence for join option)
        """
        return len(self.df1_unq_rows) == len(self.df2_unq_rows) == 0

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
        if self.intersect_rows.empty:
            return False
        actual_length = self.intersect_rows.shape[0]
        return self.count_matching_rows() == actual_length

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
            and len(self.df2_unq_rows) == 0
            and self.intersect_rows_match()
        )

    def sample_mismatch(
        self, column: str, sample_count: int = 10, for_display: bool = False
    ) -> pd.DataFrame | None:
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
        Pandas.DataFrame
            A sample of the intersection dataframe, containing only the
            "pertinent" columns, for rows that don't match on the provided
            column.
        None
            When the column being requested is not an intersecting column between dataframes.
        """
        if not self.only_join_columns() and column not in self.join_columns:
            try:
                col_match = self.intersect_rows[f"{column}_match"]
            except KeyError:
                LOG.error(
                    f"Column: {column} is not an intersecting column. No mismatches can be generated."
                )
                return None

            # Index-first sample: avoid materializing all mismatch rows on a wide frame.
            mismatch_idx = np.flatnonzero(~col_match.to_numpy(dtype=bool, copy=False))
            sample_count = min(sample_count, mismatch_idx.size)
            chosen = np.random.default_rng().choice(
                mismatch_idx, size=sample_count, replace=False
            )
            mismatch_cols = [
                *self.join_columns,
                f"{column}_{self.df1_name}",
                f"{column}_{self.df2_name}",
            ]
            mismatch_cols_pos = [
                self.intersect_rows.columns.get_loc(col) for col in mismatch_cols
            ]
            mismatch_df = self.intersect_rows.iloc[chosen, mismatch_cols_pos]
            if for_display:
                mismatch_df = mismatch_df.rename(
                    columns={
                        f"{column}_{self.df1_name}": f"{column} ({self.df1_name})",
                        f"{column}_{self.df2_name}": f"{column} ({self.df2_name})",
                    }
                )
            return mismatch_df

        mismatch_df = pd.concat(
            [self.df1_unq_rows[[column]], self.df2_unq_rows[[column]]]
        )
        sample_count = min(sample_count, mismatch_df.shape[0])
        return mismatch_df.sample(sample_count)

    def all_mismatch(self, ignore_matching_cols: bool = False) -> pd.DataFrame:
        """Get all rows with any columns that have a mismatch.

        Returns all df1 and df2 versions of the columns and join
        columns.

        Parameters
        ----------
        ignore_matching_cols : bool, optional
            Whether showing the matching columns in the output or not. The default is False.

        Returns
        -------
        Pandas.DataFrame
            All rows of the intersection dataframe, containing any columns, that don't match.
        """
        match_list = []
        return_list = []
        if self.only_join_columns():
            LOG.info("Only join keys in data, returning mismatches based on unq_rows")
            return pd.concat([self.df1_unq_rows, self.df2_unq_rows])

        # Walk the compared columns rather than every intersect_rows column
        # ending in "_match": join columns and columns unique to one frame can
        # have that suffix too, and are not compared.
        for orig_col_name in self.intersect_columns():
            if orig_col_name not in self.join_columns:
                col = orig_col_name + "_match"

                col_comparison = columns_equal(
                    col_1=self.intersect_rows[orig_col_name + "_" + self.df1_name],
                    col_2=self.intersect_rows[orig_col_name + "_" + self.df2_name],
                    rel_tol=get_column_tolerance(orig_col_name, self._rel_tol_dict),
                    abs_tol=get_column_tolerance(orig_col_name, self._abs_tol_dict),
                    ignore_spaces=self.ignore_spaces,
                    ignore_case=self.ignore_case,
                    comparators=self._get_comparators(),
                    symmetric_tolerance=self.symmetric_tolerance,
                )

                if not ignore_matching_cols or (
                    ignore_matching_cols and not col_comparison.all()
                ):
                    LOG.debug(f"Adding column {orig_col_name} to the result.")
                    match_list.append(col)
                    return_list.extend(
                        [
                            orig_col_name + "_" + self.df1_name,
                            orig_col_name + "_" + self.df2_name,
                        ]
                    )
                elif ignore_matching_cols:
                    LOG.debug(
                        f"Column {orig_col_name} is equal in df1 and df2. It will not be added to the result."
                    )
        if len(match_list) == 0:
            LOG.info("No match columns found, returning mismatches based on unq_rows")
            return pd.concat(
                [
                    self.df1_unq_rows[self.join_columns],
                    self.df2_unq_rows[self.join_columns],
                ]
            )

        mm_bool = self.intersect_rows[match_list].all(axis="columns")
        return self.intersect_rows[~mm_bool][self.join_columns + return_list]

    def _select_first_n_columns(self, df: Any, n: int) -> Any:
        return df.iloc[:, :n]

    def _column_names(self, df: Any) -> List[str]:
        return list(df.columns)


def columns_equal(
    col_1: "pd.Series[Any]",
    col_2: "pd.Series[Any]",
    rel_tol: float = 0,
    abs_tol: float = 0,
    ignore_spaces: bool = False,
    ignore_case: bool = False,
    comparators: List[BaseComparator] | None = None,
    symmetric_tolerance: bool = False,
    **kwargs,
) -> "pd.Series[bool]":
    """Compare two columns from a dataframe.

    Returns a ``True```/``/False`` series, with the same index as column 1.

    - Two nulls (``np.nan``) will evaluate to ``True``.
    - A null and a non-null value will evaluate to ``False``.
    - Numeric values will use the relative and absolute tolerances.
    - Decimal values (``decimal.Decimal``) will attempt to be converted
      to floats before comparing.
    - Non-numeric values (i.e. where np.isclose can't be used) will just trigger
      ``True`` on two nulls or exact matches.

    Parameters
    ----------
    col_1 : Pandas.Series
        The first column to look at
    col_2 : Pandas.Series
        The second column
    rel_tol : float, optional
        Relative tolerance
    abs_tol : float, optional
        Absolute tolerance
    ignore_spaces : bool, optional
        Flag to strip whitespace (including newlines) from string columns
    ignore_case : bool, optional
        Flag to ignore the case of string columns
    comparators : list of ``BaseComparator``, optional
        A list of custom comparator classes to use to compare columns.
    symmetric_tolerance : bool, optional
        If True, compare numeric columns with symmetric ``math.isclose``
        semantics instead of ``np.isclose`` semantics. Default is False.
    **kwargs
        Additional keyword arguments to pass to custom comparators.

    Returns
    -------
    pandas.Series
        A series of Boolean values.  True == the values match, False == the
        values don't match.

    Notes
    -----
    - ``list`` and ``np.array`` types will be compared row wise using ``np.array_equal``.
      Depending on the size of your data this might lead to performance issues.
    - If a column is of a mixed data type and no comparator handles the pair,
      the compare will return ``False``, except where both values are null,
      which evaluate to ``True``.
    """
    compare: pd.Series[bool] | None

    comparators_ = comparators
    if not comparators_:
        # If no comparators are passed, behave as before.
        comparators_ = _PANDAS_DEFAULT_COMPARATORS

    # Comparison is positional: the result is stamped with col_1's index below.
    # Most Pandas operations align on labels instead, so a column whose index
    # differs from col_1's would be compared row-by-label (or reindexed to a
    # different length). Put col_2 on col_1's labels first so every comparator
    # sees the same positional pairing. Length mismatches are left alone; the
    # comparators' own shape guards handle those.
    if len(col_1) == len(col_2) and not col_1.index.equals(col_2.index):
        col_2 = col_2.set_axis(col_1.index)

    # only pass symmetric when it is set, so custom comparators that override
    # compare() with the older signature keep working
    symmetric_kwargs = {"symmetric": True} if symmetric_tolerance else {}
    for comparator in comparators_:
        if isinstance(comparator, PandasBooleanComparator):
            compare = comparator.compare(col_1, col_2)
        elif isinstance(comparator, PandasNumericComparator):
            compare = comparator.compare(
                col_1,
                col_2,
                rtol=rel_tol,
                atol=abs_tol,
                **symmetric_kwargs,
            )
        elif isinstance(comparator, PandasStringComparator):
            compare = comparator.compare(
                col_1, col_2, ignore_space=ignore_spaces, ignore_case=ignore_case
            )
        elif isinstance(comparator, PandasArrayLikeComparator):
            compare = comparator.compare(col_1, col_2)
        else:
            # for custom comparators pass all the available parameters
            # custom comparators can ignore what they don't need.
            compare = comparator.compare(col_1, col_2, **kwargs)

        if compare is not None:
            compare.index = col_1.index
            LOG.info(
                f"Using comparator: {comparator.__class__.__name__} for column ({col_1.name}, {col_2.name}) comparison."
            )
            return compare

    # No comparator claimed the pair. Fallback to two nulls compare equal,
    # everything else is a mismatch.
    return pd.Series(col_1.isnull() & col_2.isnull(), index=col_1.index)


def get_merged_columns(
    original_df: pd.DataFrame, merged_df: pd.DataFrame, suffix: str
) -> List[str]:
    """Get the columns from an original dataframe, in the new merged dataframe.

    Parameters
    ----------
    original_df : Pandas.DataFrame
        The original, pre-merge dataframe
    merged_df : Pandas.DataFrame
        Post-merge with another dataframe, with suffixes added in.
    suffix : str
        What suffix was used to distinguish when the original dataframe was
        overlapping with the other merged dataframe.
    """
    columns = []
    for col in original_df.columns:
        if col in merged_df.columns:
            columns.append(col)
        elif col + "_" + suffix in merged_df.columns:
            columns.append(col + "_" + suffix)
        else:
            raise ValueError("Column not found: %s", col)
    return columns


def _large_integer_dtypes(
    dataframe: pd.DataFrame, join_columns: List[str]
) -> Dict[str, str]:
    """Find the numpy integer columns with values that float64 may round.

    Parameters
    ----------
    dataframe : Pandas.DataFrame
        The dataframe to look at
    join_columns : list
        Columns to leave out, because a merge keeps the dtype of its join columns.

    Returns
    -------
    dict
        Maps each column holding a value of 2**53 or more in size to its dtype name.
    """
    limit = 2**53
    return {
        str(column): str(dtype)
        for column, dtype in dataframe.dtypes.items()
        if column not in join_columns
        and str(dtype) in _NULLABLE_INTEGER
        and (dataframe[column].max() >= limit or dataframe[column].min() <= -limit)
    }


def calculate_max_diff(col_1: "pd.Series[Any]", col_2: "pd.Series[Any]") -> float:
    """Get a maximum difference between two columns.

    Parameters
    ----------
    col_1 : Pandas.Series
        The first column
    col_2 : Pandas.Series
        The second column

    Returns
    -------
    Numeric
        Numeric field, or zero.
    """
    try:
        return cast(float, (col_1.astype(float) - col_2.astype(float)).abs().max())
    except Exception:
        return 0.0


def generate_id_within_group(
    dataframe: pd.DataFrame, join_columns: List[str]
) -> "pd.Series[int]":
    """Generate an ID column that can be used to deduplicate identical rows.

    The series generated
    is the order within a unique group, and it handles nulls.

    Parameters
    ----------
    dataframe : Pandas.DataFrame
        The dataframe to operate on
    join_columns : list
        List of strings which are the join columns

    Returns
    -------
    Pandas.Series
        The ID column that's unique in each group.
    """
    default_value = "DATACOMPY_NULL"
    if dataframe[join_columns].isnull().any().any():
        if (dataframe[join_columns] == default_value).any().any():
            raise ValueError(f"{default_value} was found in your join columns")
        return (
            dataframe[join_columns]
            .astype(str)
            .fillna(default_value)
            .groupby(join_columns)
            .cumcount()
        )
    else:
        return dataframe[join_columns].groupby(join_columns).cumcount()
