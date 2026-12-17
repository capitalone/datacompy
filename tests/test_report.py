"""Unit tests for datacompy.report dataclasses and Report class."""

import dataclasses
import json
import os
from html import unescape

import pandas as pd
import polars as pl
import pytest
from datacompy import (
    ColumnComparison,
    ColumnSummary,
    MismatchStat,
    MismatchStats,
    PandasCompare,
    PolarsCompare,
    ReportData,
    RowSummary,
    UniqueRowsData,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_report_data(
    df1_name: str = "df1",
    df2_name: str = "df2",
    unequal_rows: int = 0,
    mismatch: bool = False,
) -> ReportData:
    stat = (
        (
            MismatchStat(
                column="val",
                dtype1="int64",
                dtype2="int64",
                unequal_cnt=1,
                max_diff=1.0,
                null_diff=0,
                rel_tol=0.0,
                abs_tol=0.0,
            ),
        )
        if mismatch
        else ()
    )

    return ReportData(
        df1_name=df1_name,
        df2_name=df2_name,
        df1_shape=(3, 2),
        df2_shape=(3, 2),
        column_count=10,
        column_summary=ColumnSummary(
            common_columns=2,
            df1_unique=0,
            df1_unique_columns=(),
            df2_unique=0,
            df2_unique_columns=(),
            df1_name=df1_name,
            df2_name=df2_name,
        ),
        row_summary=RowSummary(
            match_columns=("id",),
            on_index=False,
            has_duplicates=False,
            abs_tol=0,
            rel_tol=0,
            common_rows=3,
            df1_unique=0,
            df2_unique=0,
            unequal_rows=unequal_rows,
            equal_rows=3 - unequal_rows,
            df1_name=df1_name,
            df2_name=df2_name,
        ),
        column_comparison=ColumnComparison(
            unequal_columns=1 if mismatch else 0,
            equal_columns=1 if not mismatch else 0,
            unequal_values=1 if mismatch else 0,
        ),
        mismatch_stats=MismatchStats(
            has_mismatches=mismatch,
            has_samples=mismatch,
            stats=stat,
            samples=("col  df1  df2\n  0    1    2",) if mismatch else (),
            df1_name=df1_name,
            df2_name=df2_name,
        ),
        df1_unique_rows=UniqueRowsData(has_rows=False),
        df2_unique_rows=UniqueRowsData(has_rows=False),
    )


# ---------------------------------------------------------------------------
# Dataclass tests
# ---------------------------------------------------------------------------


def test_report_data_is_frozen():
    data = _minimal_report_data()
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        data.df1_name = "changed"  # type: ignore[misc]


def test_mismatch_stat_frozen():
    stat = MismatchStat("col", "int64", "int64", 1, 1.0, 0, 0.0, 0.0)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        stat.column = "other"  # type: ignore[misc]


def test_mismatch_stats_defaults():
    ms = MismatchStats(has_mismatches=False, has_samples=False)
    assert ms.stats == ()
    assert ms.samples == ()
    assert ms.df1_name == ""


def test_unique_rows_data_defaults():
    u = UniqueRowsData(has_rows=False)
    assert u.rows == ""


# ---------------------------------------------------------------------------
# Template rendering formatting tests
# (formatting previously done in to_template_context, now done in the template)
# ---------------------------------------------------------------------------


def test_render_match_columns_joined():
    assert "Matched on: id" in _minimal_report_data().render()


def test_render_match_columns_on_index():
    data = dataclasses.replace(
        _minimal_report_data(),
        row_summary=dataclasses.replace(
            _minimal_report_data().row_summary, on_index=True
        ),
    )
    assert "Matched on: index" in data.render()


def test_render_match_columns_multi_column():
    data = dataclasses.replace(
        _minimal_report_data(),
        row_summary=dataclasses.replace(
            _minimal_report_data().row_summary,
            match_columns=("id", "name"),
            on_index=False,
        ),
    )
    assert "Matched on: id, name" in data.render()


def test_render_has_duplicates_yes():
    data = dataclasses.replace(
        _minimal_report_data(),
        row_summary=dataclasses.replace(
            _minimal_report_data().row_summary, has_duplicates=True
        ),
    )
    assert "Any duplicates on match values: Yes" in data.render()


def test_render_has_duplicates_no():
    assert "Any duplicates on match values: No" in _minimal_report_data().render()


def test_render_unique_columns_formatted_with_names():
    data = dataclasses.replace(
        _minimal_report_data(),
        column_summary=dataclasses.replace(
            _minimal_report_data().column_summary,
            df1_unique=2,
            df1_unique_columns=("col_a", "col_b"),
        ),
    )
    assert "2 ['col_a', 'col_b']" in data.render()


def test_render_unique_columns_plain_zero_when_none():
    assert "but not in df2: 0\n" in _minimal_report_data().render()


def test_render_mismatch_stats_column_name_present():
    assert "val" in _minimal_report_data(mismatch=True).render()


# ---------------------------------------------------------------------------
# ReportData rendering / export tests
# ---------------------------------------------------------------------------


def test_render_returns_string():
    text = _minimal_report_data().render()
    assert isinstance(text, str)
    assert "DataComPy" in text


def test_str_equals_render():
    data = _minimal_report_data()
    assert str(data) == data.render()


def test_repr():
    r = repr(_minimal_report_data("left", "right"))
    assert "left" in r
    assert "right" in r


def test_to_html_contains_pre():
    html = _minimal_report_data().to_html()
    assert "<pre>" in html
    assert "<html>" in html.lower()


def test_save_writes_html_file(tmp_path):
    dest = tmp_path / "report.html"
    _minimal_report_data().save(dest)
    assert dest.exists()
    assert "<pre>" in dest.read_text()


def test_save_writes_the_same_page_as_to_html(tmp_path):
    """``save()`` and ``to_html()`` build the same page, charset included."""
    data = _minimal_report_data("café", "日本")
    dest = tmp_path / "report.html"
    data.save(dest)
    assert dest.read_text(encoding="utf-8") == data.to_html()


def test_to_dict_json_serializable():
    d = _minimal_report_data(mismatch=True).to_dict()
    assert "df1_name" in json.dumps(d)


def test_to_dict_roundtrip_fields():
    d = _minimal_report_data(mismatch=True).to_dict()
    assert d["row_summary"]["common_rows"] == 3
    assert d["mismatch_stats"]["stats"][0]["column"] == "val"


def test_render_with_custom_template(tmp_path):
    tmpl = tmp_path / "custom.j2"
    tmpl.write_text("{{ df1_name }} vs {{ df2_name }}")
    assert (
        _minimal_report_data("left", "right").render(template_path=str(tmpl))
        == "left vs right"
    )


def test_render_with_mismatches():
    text = _minimal_report_data(mismatch=True).render()
    assert "Columns with Unequal" in text
    assert "val" in text


def test_render_no_mismatches():
    assert "Columns with Unequal" not in _minimal_report_data(mismatch=False).render()


# ---------------------------------------------------------------------------
# Integration: build_report_data roundtrip via pandas and polars
# ---------------------------------------------------------------------------


def test_pandas_returns_report_data():
    df1 = pd.DataFrame({"id": [1, 2, 3], "val": [1, 2, 3]})
    df2 = pd.DataFrame({"id": [1, 2, 3], "val": [1, 9, 3]})
    data = PandasCompare(df1, df2, "id").build_report_data()
    assert isinstance(data, ReportData)
    assert data.df1_shape == (3, 2)
    assert data.row_summary.common_rows == 3
    assert data.row_summary.unequal_rows == 1
    assert data.mismatch_stats.has_mismatches is True
    assert data.mismatch_stats.stats[0].column == "val"


def test_pandas_mismatch_stats_sorted():
    df1 = pd.DataFrame({"id": [1, 2], "b": [1, 2], "a": [10, 20]})
    df2 = pd.DataFrame({"id": [1, 2], "b": [9, 9], "a": [99, 99]})
    data = PandasCompare(df1, df2, "id").build_report_data()
    cols = [s.column for s in data.mismatch_stats.stats]
    assert cols == sorted(cols)


def test_pandas_no_mismatches():
    df1 = pd.DataFrame({"id": [1, 2], "val": [1, 2]})
    df2 = pd.DataFrame({"id": [1, 2], "val": [1, 2]})
    data = PandasCompare(df1, df2, "id").build_report_data()
    assert data.mismatch_stats.has_mismatches is False
    assert data.mismatch_stats.stats == ()


def test_pandas_unique_columns():
    df1 = pd.DataFrame({"id": [1], "only_in_1": [9]})
    df2 = pd.DataFrame({"id": [1], "only_in_2": [9]})
    data = PandasCompare(df1, df2, "id").build_report_data()
    assert data.column_summary.df1_unique_columns == ("only_in_1",)
    assert data.column_summary.df2_unique_columns == ("only_in_2",)


def test_pandas_unique_rows():
    df1 = pd.DataFrame({"id": [1, 2, 3], "val": [1, 2, 3]})
    df2 = pd.DataFrame({"id": [1, 2], "val": [1, 2]})
    data = PandasCompare(df1, df2, "id").build_report_data()
    assert data.df1_unique_rows.has_rows is True
    assert "3" in data.df1_unique_rows.rows
    assert data.df2_unique_rows.has_rows is False


def test_pandas_on_index():
    df1 = pd.DataFrame({"val": [1, 2]}, index=[0, 1])
    df2 = pd.DataFrame({"val": [1, 9]}, index=[0, 1])
    data = PandasCompare(df1, df2, on_index=True).build_report_data()
    assert data.row_summary.on_index is True
    assert "Matched on: index" in data.render()


def _row_labels(table: str) -> list[str]:
    """Return the first token of each data row of a ``to_string`` table."""
    return [line.split()[0] for line in table.splitlines()[1:]]


def test_pandas_on_index_mismatch_samples_keep_index_labels():
    df1 = pd.DataFrame({"val": [1, 2, 3]}, index=["a", "b", "c"])
    df2 = pd.DataFrame({"val": [1, 9, 3]}, index=["a", "b", "c"])
    data = PandasCompare(df1, df2, on_index=True).build_report_data()
    assert len(data.mismatch_stats.samples) == 1
    assert _row_labels(data.mismatch_stats.samples[0]) == ["b"]


def test_pandas_on_index_unique_rows_keep_index_labels():
    df1 = pd.DataFrame({"val": [1, 2]}, index=["a", "only_1"])
    df2 = pd.DataFrame({"val": [1, 3]}, index=["a", "only_2"])
    data = PandasCompare(df1, df2, on_index=True).build_report_data()
    assert _row_labels(data.df1_unique_rows.rows) == ["only_1"]
    assert _row_labels(data.df2_unique_rows.rows) == ["only_2"]


def test_pandas_join_columns_samples_drop_index_labels():
    df1 = pd.DataFrame({"id": [1, 2, 3], "val": [1, 2, 3]}, index=["a", "b", "c"])
    df2 = pd.DataFrame({"id": [1, 2, 4], "val": [1, 9, 4]}, index=["a", "b", "d"])
    data = PandasCompare(df1, df2, "id").build_report_data()
    assert _row_labels(data.mismatch_stats.samples[0]) == ["0"]
    assert _row_labels(data.df1_unique_rows.rows) == ["0"]
    assert _row_labels(data.df2_unique_rows.rows) == ["0"]


def test_pandas_html_file(tmp_path):
    df1 = pd.DataFrame({"id": [1], "val": [1]})
    df2 = pd.DataFrame({"id": [1], "val": [1]})
    html_path = str(tmp_path / "report.html")
    text = PandasCompare(df1, df2, "id").report(html_file=html_path)
    assert isinstance(text, str)
    assert os.path.exists(html_path)


@pytest.mark.parametrize(
    "compare_class", [PandasCompare, PolarsCompare], ids=["pandas", "polars"]
)
def test_html_file_declares_utf8(compare_class, tmp_path):
    """``report(html_file=...)`` declares UTF-8 and keeps non-ASCII text intact."""
    df1 = pd.DataFrame({"id": [1, 2], "café": ["日本", "東京"]})
    df2 = pd.DataFrame({"id": [1, 2], "café": ["日本", "大阪"]})
    if compare_class is PolarsCompare:
        df1, df2 = pl.from_pandas(df1), pl.from_pandas(df2)
    html_path = tmp_path / "report.html"

    text = compare_class(df1, df2, "id").report(html_file=str(html_path))

    html = html_path.read_text(encoding="utf-8")
    assert "<meta charset='UTF-8'/>" in html
    assert "大阪" in text
    assert text in html


@pytest.mark.parametrize(
    "compare_class", [PandasCompare, PolarsCompare], ids=["pandas", "polars"]
)
def test_html_file_shows_markup_characters_as_text(compare_class, tmp_path):
    """Values holding ``<``, ``>`` or ``&`` show in a browser as the text report has them."""
    df1 = pd.DataFrame(
        {"id": [1, 2, 3], "val": pd.array(["a<b", "<i>k</i>", None], dtype="string")}
    )
    df2 = pd.DataFrame(
        {"id": [1, 2, 3], "val": pd.array(["a & b", "k", "x"], dtype="string")}
    )
    if compare_class is PolarsCompare:
        df1, df2 = pl.from_pandas(df1), pl.from_pandas(df2)
    html_path = tmp_path / "report.html"
    compare = compare_class(df1, df2, "id")

    text = compare.report(html_file=str(html_path))

    page = html_path.read_text(encoding="utf-8")
    body = page.split("<pre>")[1].split("</pre>")[0]
    assert "<" not in body
    assert unescape(body) == text

    data = compare.build_report_data()
    body = data.to_html().split("<pre>")[1].split("</pre>")[0]
    assert "<" not in body
    assert unescape(body) == data.render()


def test_polars_returns_report_data():
    df1 = pl.DataFrame({"id": [1, 2], "val": [10, 20]})
    df2 = pl.DataFrame({"id": [1, 2], "val": [10, 99]})
    data = PolarsCompare(df1, df2, "id").build_report_data()
    assert isinstance(data, ReportData)
    assert data.mismatch_stats.has_mismatches is True


def test_polars_mismatch_stats_sorted():
    df1 = pl.DataFrame({"id": [1], "z_col": [1], "a_col": [10]})
    df2 = pl.DataFrame({"id": [1], "z_col": [9], "a_col": [99]})
    data = PolarsCompare(df1, df2, "id").build_report_data()
    cols = [s.column for s in data.mismatch_stats.stats]
    assert cols == sorted(cols)


def test_report_method_returns_string():
    df1 = pd.DataFrame({"id": [1, 2], "val": [1, 2]})
    df2 = pd.DataFrame({"id": [1, 2], "val": [1, 9]})
    rpt = PandasCompare(df1, df2, "id").report()
    assert isinstance(rpt, str)
    assert "DataComPy" in rpt


# ---------------------------------------------------------------------------
# Table alignment
# ---------------------------------------------------------------------------


def _dash_spans(separator: str) -> list[tuple[int, int]]:
    """Return the (start, end) offset of each run of dashes in *separator*."""
    spans, start = [], None
    for index, char in enumerate(separator):
        if char == "-" and start is None:
            start = index
        elif char != "-" and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(separator)))
    return spans


def _assert_table_aligned(report: str, heading_prefix: str) -> None:
    """Assert every cell of a report table sits inside its own column.

    The separator row of dashes defines the column boundaries. A cell that
    overflows its field, which is what a hard coded width does as soon as a name
    grows past it, lands in a gutter and fails here.
    """
    lines = report.splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith(heading_prefix))
    spans = _dash_spans(lines[head + 1])
    assert len(spans) > 1, (
        f"expected per column dashes under {lines[head]!r}, got {lines[head + 1]!r}"
    )

    rows = [lines[head]]
    for line in lines[head + 2 :]:
        if not line.strip():
            break
        rows.append(line)

    for row in rows:
        occupied = {index for index, char in enumerate(row) if char != " "}
        inside = {index for start, end in spans for index in range(start, end)}
        assert occupied <= inside, (
            f"row {row!r} spills outside its columns "
            f"(offsets {sorted(occupied - inside)}) under heading {lines[head]!r}"
        )

    # Within a column, every cell shares an edge: all flush left or all flush
    # right. This is what keeps a heading sitting over its own numbers.
    for start, end in spans:
        cells = [row[start:end] for row in rows if row[start:end].strip()]
        flush_left = not any(cell.startswith(" ") for cell in cells)
        flush_right = not any(cell.endswith(" ") for cell in cells)
        assert flush_left or flush_right, (
            f"column at {start}:{end} mixes alignment: {cells!r}"
        )


@pytest.mark.parametrize(
    ("df1_name", "df2_name", "column"),
    [
        ("left", "right", "val"),
        ("warehouse_prod_snapshot", "stg", "val"),
        ("a", "b", "a_column_name_far_longer_than_the_old_twenty_char_field"),
    ],
    ids=["short", "long_dataset_name", "long_column_name"],
)
def test_report_tables_stay_aligned(df1_name, df2_name, column):
    """Long dataset and column names must not knock the tables out of line.

    Column widths used to be hard coded, so a name wider than its field pushed
    every column to its right and left the body out of step with the heading.
    """
    df1 = pd.DataFrame({"id": [1, 2], column: [1.0, 2.0]})
    df2 = pd.DataFrame({"id": [1, 2], column: [1.0, 9.0]})
    report = PandasCompare(
        df1, df2, "id", df1_name=df1_name, df2_name=df2_name
    ).report()

    _assert_table_aligned(report, "DataFrame  ")
    _assert_table_aligned(report, "Column  ")


def test_report_truncates_overlong_column_names():
    """A very long column name is truncated to a fixed display width."""
    column = "a_column_name_far_longer_than_the_old_twenty_char_field"
    df1 = pd.DataFrame({"id": [1, 2], column: [1.0, 2.0]})
    df2 = pd.DataFrame({"id": [1, 2], column: [1.0, 9.0]})
    report = PandasCompare(df1, df2, "id").report()

    assert f"{column[:17]}..." in report
    assert column not in report.split("Sample Rows")[0]


@pytest.mark.parametrize(
    "compare_class", [PandasCompare, PolarsCompare], ids=["pandas", "polars"]
)
def test_report_tables_align_non_ascii_names(compare_class):
    """Dataset names line up by printed width, not by character count.

    Each CJK character prints two columns wide, and a separately stored accent
    prints none, so padding by ``len()`` pushed these rows out of line.
    """
    decomposed = "cafe\u0301"  # "e" followed by COMBINING ACUTE ACCENT
    df1 = pd.DataFrame({"id": [1, 2], "val": [1.0, 2.0]})
    df2 = pd.DataFrame({"id": [1, 2], "val": [1.0, 9.0]})
    if compare_class is PolarsCompare:
        df1, df2 = pl.from_pandas(df1), pl.from_pandas(df2)

    report = compare_class(
        df1, df2, "id", df1_name="旧表", df2_name=decomposed
    ).report()

    lines = report.splitlines()
    head = lines.index("DataFrame  Columns  Rows")
    assert lines[head : head + 4] == [
        "DataFrame  Columns  Rows",
        "---------  -------  ----",
        "旧表             2     2",
        f"{decomposed}             2     2",
    ]


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_comparison_report_to_dict_json_serializable(backend):
    left = {"id": [1, 2], "val": [10, 20]}
    right = {"id": [1, 2], "val": [10, 21]}
    if backend == "pandas":
        compare = PandasCompare(
            pd.DataFrame(left), pd.DataFrame(right), join_columns="id"
        )
    else:
        compare = PolarsCompare(
            pl.DataFrame(left), pl.DataFrame(right), join_columns="id"
        )
    result = json.loads(json.dumps(compare.build_report_data().to_dict()))
    assert result["row_summary"]["unequal_rows"] == 1
    assert result["column_comparison"]["unequal_values"] == 1


def test_report_to_dict_preserves_native_types_for_numpy_scalars():
    import numpy as np

    original = _minimal_report_data()
    nested = {
        "integer": np.int64(42),
        "unsigned": np.uint64(2**63 + 1),
        "float": np.float32(0.5),
        "boolean": np.bool_(True),
        "nested": [np.int32(2), {"value": np.float64(1.5), "null": None}],
    }
    data = dataclasses.replace(
        original,
        row_summary=dataclasses.replace(original.row_summary, abs_tol=nested),
    )
    result = data.to_dict()
    value = result["row_summary"]["abs_tol"]
    assert type(value["integer"]) is int
    assert type(value["unsigned"]) is int
    assert type(value["float"]) is float
    assert type(value["boolean"]) is bool
    assert type(value["nested"][0]) is int
    assert value["nested"][1]["null"] is None
    assert json.loads(json.dumps(value)) == {
        "integer": 42,
        "unsigned": 2**63 + 1,
        "float": 0.5,
        "boolean": True,
        "nested": [2, {"value": 1.5, "null": None}],
    }
    assert isinstance(data.row_summary.abs_tol["integer"], np.int64)
    assert isinstance(result["row_summary"]["match_columns"], tuple)


@pytest.mark.parametrize(
    "scalar_name, native_type",
    [
        (name, int)
        for name in (
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
        )
    ]
    + [(name, float) for name in ("float16", "float32", "float64")]
    + [("bool_", bool)],
)
def test_report_to_dict_numpy_numeric_scalar_types(scalar_name, native_type):
    import numpy as np

    original = _minimal_report_data()
    data = dataclasses.replace(
        original,
        row_summary=dataclasses.replace(
            original.row_summary, abs_tol={"val": getattr(np, scalar_name)(1)}
        ),
    )
    result = data.to_dict()
    assert type(result["row_summary"]["abs_tol"]["val"]) is native_type
    json.dumps(result)
