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
Tests for base.py
"""

import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pytest
from jinja2 import TemplateNotFound

# Add parent directory to path to allow importing from datacompy
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Dict

from datacompy.base import (
    BaseCompare,
    _resolve_template_path,
    df_to_str,
    fixed_width_table,
    get_column_tolerance,
    render,
    save_html_report,
    temp_column_name,
    validate_tolerance_parameter,
)


def test_temp_column_name_no_dataframes():
    """Test with no dataframes provided."""
    result = temp_column_name()
    assert result.startswith("_temp_")
    assert result == "_temp_0"  # First call should be _temp_0


def test_temp_column_name_with_columns():
    """Test with dataframes that have columns."""
    df1 = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
    df2 = pd.DataFrame({"col3": [5, 6], "_temp_0": [7, 8]})

    # Should skip _temp_0 since it's in df2
    result = temp_column_name(df1, df2)
    assert result == "_temp_1"


def test_temp_column_name_multiple_calls():
    """Test multiple calls to temp_column_name."""
    # First call
    result1 = temp_column_name()
    assert result1 == "_temp_0"

    # Second call with a dataframe that has _temp_0
    df = pd.DataFrame({"_temp_0": [1, 2]})
    result2 = temp_column_name(df)
    assert result2 == "_temp_1"


def test_df_to_str_pandas_dataframe():
    """Test with pandas DataFrame."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    result = df_to_str(df)
    expected = df.to_string()
    assert result == expected


def test_df_to_str_pandas_dataframe_with_index():
    """Test with pandas DataFrame with index."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["x", "y"])
    result = df_to_str(df, on_index=True)
    expected = df.to_string()
    assert result == expected


def test_df_to_str_pandas_dataframe_without_index():
    """Test with pandas DataFrame without index."""
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["x", "y"])
    result = df_to_str(df, on_index=False)
    expected = df.reset_index(drop=True).to_string()
    assert result == expected


def test_df_to_str_pandas_dataframe_with_spark_named_columns():
    """A pandas column named after a Spark method must not pick the Spark branch.

    ``df.toPandas`` on such a frame is a Series, not a method, so the branch is
    selected on ``callable`` rather than on the attribute merely existing.
    """
    df = pd.DataFrame({"toPandas": [1, 2], "reset_index": [3, 4]})
    result = df_to_str(df)
    expected = df.to_string()
    assert result == expected


def test_df_to_str_polars_dataframe_is_not_shortened():
    """Every row and column is printed, and long strings are kept whole."""
    prefix = "reference-trade-id-000000000000-"
    df = pl.DataFrame(
        {f"column_{i}": [f"{prefix}{i}-{row}" for row in range(30)] for i in range(12)}
    )
    result = df_to_str(df)
    assert "\u2026" not in result
    for i in range(12):
        for row in range(30):
            assert f"{prefix}{i}-{row} " in result


def test_df_to_str_other_type():
    """Test with a non-DataFrame type."""
    result = df_to_str([1, 2, 3])
    assert result == "[1, 2, 3]"


def test_render_template(tmp_path):
    """Test rendering a simple template."""
    # Create a test template file
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    template_file = template_dir / "test_template.j2"

    # Simple template with variables and a loop
    template_content = """Hello {{ name }}!

{% for item in items %}- {{ item }}
{% endfor %}

{% if show_message %}
Message: {{ message }}
{% endif %}"""

    template_file.write_text(template_content)

    # Test rendering with context
    context = {
        "name": "World",
        "items": ["Apple", "Banana", "Cherry"],
        "show_message": True,
        "message": "This is a test message",
    }

    # Render the template
    result = render(str(template_file), **context)

    # Verify the output
    expected_output = """Hello World!

- Apple
- Banana
- Cherry

Message: This is a test message"""

    # Normalize line endings for cross-platform compatibility
    assert (
        result.replace("\r\n", "\n").strip()
        == expected_output.replace("\r\n", "\n").strip()
    )

    # Test with a template in the specified templates directory
    default_template = template_dir / "default_test.j2"
    default_template.write_text("Default template: {{ value }}")

    # Use the full path to the template file
    result = render(str(default_template), value=42)
    assert result == "Default template: 42"


def test_save_html_report(tmp_path):
    """Test saving an HTML report."""
    temp_file = tmp_path / "report.html"

    # Call the function
    report_text = "Test report content"
    save_html_report(report_text, temp_file)

    # Check if file exists
    assert temp_file.exists()

    # Check file content
    content = temp_file.read_text()
    assert "Test report content" in content
    assert "<html>" in content
    assert "</html>" in content


def test_save_html_report_nonexistent_dir(tmp_path):
    """Test saving to a non-existent directory."""
    temp_path = tmp_path / "nonexistent" / "report.html"

    # This should create the directory and save the file
    save_html_report("Test report", temp_path)

    # Check if file exists
    assert temp_path.exists()


def test_save_html_report_declares_utf8(tmp_path):
    """The page declares UTF-8, the encoding it is written in.

    Without the declaration a browser may guess a legacy encoding and show
    ``café`` as ``cafÃ©``.
    """
    temp_file = tmp_path / "report.html"
    save_html_report("café 日本語", temp_file)

    raw = temp_file.read_bytes()
    # Browsers only look for a charset declaration in the first 1024 bytes.
    assert b"<meta charset='UTF-8'/>" in raw[:1024]
    assert "café 日本語" in raw.decode("utf-8")


def test_save_html_report_escapes_markup_characters(tmp_path):
    """``<``, ``>`` and ``&`` in the report reach the page as text."""
    temp_file = tmp_path / "report.html"
    save_html_report("1 <NA> a<b x & y", temp_file)

    content = temp_file.read_text(encoding="utf-8")
    assert "<pre>1 &lt;NA&gt; a&lt;b x &amp; y</pre>" in content


class TestCompareImplementation(BaseCompare):
    """Test implementation of BaseCompare for testing."""

    def __init__(self):
        self._df1 = None
        self._df2 = None
        self.join_columns = []

    @property
    def df1(self):
        return self._df1

    @df1.setter
    def df1(self, df1):
        self._df1 = df1

    @property
    def df2(self):
        return self._df2

    @df2.setter
    def df2(self, df2):
        self._df2 = df2

    def _validate_dataframe(self, index, cast_column_names_lower=True):
        pass

    def _compare(self, ignore_spaces, ignore_case):
        pass

    def df1_unq_columns(self):
        return set()

    def df2_unq_columns(self):
        return set()

    def intersect_columns(self):
        return set()

    def _dataframe_merge(self, ignore_spaces):
        pass

    def _intersect_compare(self, ignore_spaces, ignore_case):
        pass

    def all_columns_match(self):
        return True

    def all_rows_overlap(self):
        return True

    def count_matching_rows(self):
        return 0

    def intersect_rows_match(self):
        return True

    def matches(self, ignore_extra_columns=False):
        return True

    def subset(self):
        return True

    def sample_mismatch(self, column, sample_count=10, for_display=False):
        return None

    def all_mismatch(self, ignore_matching_cols=False):
        return None

    def hide_sensitive_columns(self, sensitive_columns):
        pass

    def report(self, sample_count=10, column_count=10, html_file=None):
        return ""


def test_base_compare_implementation():
    """Test that BaseCompare can be properly implemented and used."""
    test = TestCompareImplementation()
    assert isinstance(test, BaseCompare)

    # Test only_join_columns method
    test.join_columns = ["id"]
    test.df1 = pd.DataFrame({"id": [1, 2]})
    test.df2 = pd.DataFrame({"id": [1, 2]})
    assert test.only_join_columns()

    test.df2 = pd.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    assert not test.only_join_columns()


def test_resolve_absolute_path(tmp_path):
    """Test resolving an absolute path to a template file."""
    # Create a test template file
    template_file = tmp_path / "test_template.txt"
    template_file.write_text("Test template")

    # Test resolving the absolute path
    template_dir, resolved_name = _resolve_template_path(str(template_file))

    assert template_dir == str(template_file.parent)
    assert resolved_name == template_file.name


def test_resolve_relative_path(tmp_path, monkeypatch):
    """Test resolving a relative path to a template file."""
    # Create a test templates directory and file
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir()
    template_file = templates_dir / "test_template.j2"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving the relative path
    template_dir, resolved_name = _resolve_template_path("test_template.j2")

    assert template_dir == str(templates_dir)
    assert resolved_name == "test_template.j2"


def test_resolve_with_j2_extension(tmp_path, monkeypatch):
    """Test resolving a template without .j2 extension."""
    # Create a test templates directory and file with .j2 extension
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir()
    template_file = templates_dir / "test_template.j2"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving without .j2 extension
    template_dir, resolved_name = _resolve_template_path("test_template")

    assert template_dir == str(templates_dir)
    assert resolved_name == "test_template.j2"


def test_resolve_without_j2_extension(tmp_path, monkeypatch):
    """Test resolving a template that doesn't have .j2 extension."""
    # Create a test templates directory and file without .j2 extension
    templates_dir = tmp_path / "templates"
    templates_dir.mkdir()
    template_file = templates_dir / "test_template"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving with .j2 extension
    template_dir, resolved_name = _resolve_template_path("test_template.j2")

    assert template_dir == str(templates_dir)
    assert resolved_name == "test_template"


def test_resolve_nonexistent_file(tmp_path, monkeypatch):
    """Test resolving a non-existent template file raises FileNotFoundError."""
    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test with a non-existent file
    with pytest.raises(FileNotFoundError) as excinfo:
        _resolve_template_path("nonexistent_template.j2")

    # Check that the error message contains the expected paths
    error_msg = str(excinfo.value)
    assert "nonexistent_template.j2" in error_msg
    assert "tried:" in error_msg


def test_resolve_with_subdirectories(tmp_path, monkeypatch):
    """Test resolving a template in a subdirectory."""
    # Create a test templates directory with subdirectories
    templates_dir = tmp_path / "templates"
    sub_dir = templates_dir / "subdir"
    sub_dir.mkdir(parents=True)

    template_file = sub_dir / "test_template.j2"
    template_file.write_text("Test template")

    # Mock the __file__ to point to our test directory
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Test resolving with a relative path
    template_dir, resolved_name = _resolve_template_path("subdir/test_template.j2")

    assert template_dir == str(templates_dir)
    assert resolved_name == "subdir/test_template.j2"


@pytest.mark.parametrize(
    ("requested", "filename"),
    [
        ("report.j2", "report.j2"),
        ("report", "report.j2"),
        ("report.txt", "report.j2"),
        ("report.j2", "report"),
    ],
)
def test_render_nested_relative_template(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    filename: str,
) -> None:
    """Keep nested paths through resolution and Jinja template loading."""
    templates_dir = tmp_path / "templates"
    nested_dir = templates_dir / "custom" / "summary"
    nested_dir.mkdir(parents=True)
    (nested_dir / filename).write_text(
        '{% include "shared.j2" %}: {{ value }}', encoding="utf-8"
    )
    # A same-named root template must not hide a lost subdirectory.
    (templates_dir / filename).write_text("Wrong template", encoding="utf-8")
    (templates_dir / "shared.j2").write_text("Nested report", encoding="utf-8")
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    # Native separators are accepted by Path; Jinja names always use slashes.
    requested_path = str(Path("custom") / "summary" / requested)
    assert render(requested_path, value=42) == "Nested report: 42"


@pytest.mark.parametrize("requested", ["report", "report.j2"])
def test_render_nested_template_prefers_exact_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    """An existing exact path takes precedence over extension fallbacks."""
    templates_dir = tmp_path / "templates"
    nested_dir = templates_dir / "custom"
    nested_dir.mkdir(parents=True)
    (nested_dir / "report").write_text("Plain report", encoding="utf-8")
    (nested_dir / "report.j2").write_text("Jinja report", encoding="utf-8")
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    expected = "Plain report" if requested == "report" else "Jinja report"
    assert render(f"custom/{requested}") == expected


def test_render_template_next_to_same_named_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory of partials does not hide the template it is named after."""
    templates_dir = tmp_path / "templates"
    partials_dir = templates_dir / "summary"
    partials_dir.mkdir(parents=True)
    (partials_dir / "header.j2").write_text("Header", encoding="utf-8")
    (templates_dir / "summary.j2").write_text(
        '{% include "summary/header.j2" %}: {{ value }}', encoding="utf-8"
    )
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    assert render("summary", value=42) == "Header: 42"


def test_render_relative_template_rejects_parent_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep Jinja's rejection of paths outside the relative template root."""
    (tmp_path / "templates").mkdir()
    (tmp_path / "outside.j2").write_text("Outside report", encoding="utf-8")
    monkeypatch.setattr("datacompy.base.__file__", str(tmp_path / "base.py"))

    with pytest.raises(TemplateNotFound):
        render("../outside.j2")


def test_validate_tolerance_float() -> None:
    """Test validation of float tolerance values."""
    assert validate_tolerance_parameter(0.1, "abs_tol") == {"default": 0.1}
    assert validate_tolerance_parameter(0, "abs_tol") == {"default": 0.0}
    with pytest.raises(ValueError, match="abs_tol cannot be negative"):
        validate_tolerance_parameter(-0.1, "abs_tol")


def test_validate_tolerance_dict() -> None:
    """Test validation of dictionary tolerance values."""
    tol_dict: Dict[str, float] = {"col1": 0.1, "col2": 0.2, "default": 0.05}
    result = validate_tolerance_parameter(tol_dict, "abs_tol")
    assert result == {"col1": 0.1, "col2": 0.2, "default": 0.05}

    # Test dictionary without default value
    tol_dict = {"col1": 0.1, "col2": 0.2}
    result = validate_tolerance_parameter(tol_dict, "abs_tol")
    assert result == {"col1": 0.1, "col2": 0.2, "default": 0.0}

    # Test invalid values
    with pytest.raises(ValueError, match="must be numeric"):
        validate_tolerance_parameter({"col1": "invalid"}, "abs_tol")  # type: ignore
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_tolerance_parameter({"col1": -0.1}, "abs_tol")


def test_case_sensitivity() -> None:
    """Test case sensitivity handling."""
    tol_dict = {"COL1": 0.1, "Col2": 0.2}

    # Test with case sensitivity lower
    result = validate_tolerance_parameter(tol_dict, "abs_tol", case_mode="lower")
    assert result == {"col1": 0.1, "col2": 0.2, "default": 0.0}

    # Test with case sensitivity disabled
    result = validate_tolerance_parameter(tol_dict, "abs_tol", case_mode="preserve")
    assert result == {"COL1": 0.1, "Col2": 0.2, "default": 0.0}

    # Test with case sensitivity upper
    result = validate_tolerance_parameter(tol_dict, "abs_tol", case_mode="upper")
    assert result == {"COL1": 0.1, "COL2": 0.2, "default": 0.0}

    # The special "default" key is kept as is when upper casing
    result = validate_tolerance_parameter(
        {"col1": 0.1, "default": 0.5}, "abs_tol", case_mode="upper"
    )
    assert result == {"COL1": 0.1, "default": 0.5}


def test_get_column_tolerance_exact_match():
    """Test get_column_tolerance returns the value for an exact column match."""
    tol_dict = {"col1": 0.1, "col2": 0.2, "default": 0.05}
    assert get_column_tolerance("col1", tol_dict) == pytest.approx(0.1)
    assert get_column_tolerance("col2", tol_dict) == pytest.approx(0.2)


def test_get_column_tolerance_default():
    """Test get_column_tolerance returns the default value if column not found."""
    tol_dict = {"col1": 0.1, "default": 0.05}
    assert get_column_tolerance("colX", tol_dict) == pytest.approx(0.05)


def test_get_column_tolerance_no_default():
    """Test get_column_tolerance returns 0.0 if column and default not found."""
    tol_dict = {"col1": 0.1}
    assert get_column_tolerance("colX", tol_dict) == pytest.approx(0.0)


def test_get_column_tolerance_empty_dict():
    """Test get_column_tolerance returns 0.0 if tol_dict is empty."""
    tol_dict = {}
    assert get_column_tolerance("col1", tol_dict) == pytest.approx(0.0)


def test_get_column_tolerance_column_is_default():
    """Test get_column_tolerance returns the value for 'default' if column is literally 'default'."""
    tol_dict = {"default": 0.07}
    assert get_column_tolerance("default", tol_dict) == pytest.approx(0.07)


def test_fixed_width_table_sizes_columns_to_content():
    """Every column is as wide as its widest cell, heading included."""
    table = fixed_width_table(["Name", "N"], [["ab", 1], ["cdefg", 22]], "lr")
    assert table == "Name    N\n-----  --\nab      1\ncdefg  22"


def test_fixed_width_table_defaults_to_left_alignment():
    """An omitted or short align string leaves the remaining columns left aligned."""
    assert fixed_width_table(["Name", "N"], [["ab", 1]]) == "Name  N\n----  -\nab    1"


def test_fixed_width_table_no_rows():
    """A table with no body rows still emits the heading and the separator."""
    assert fixed_width_table(["A", "B"], []) == "A  B\n-  -"


def test_fixed_width_table_rejects_ragged_rows():
    """A row whose cell count disagrees with the headings is a programming error."""
    with pytest.raises(ValueError, match="row 1 has 1 cells but there are 2 headers"):
        fixed_width_table(["A", "B"], [["x", "y"], ["z"]])


def test_fixed_width_table_has_no_trailing_whitespace():
    """Trailing padding is stripped so snapshots stay diff friendly."""
    table = fixed_width_table(["Name", "Note"], [["a", "x"], ["bbbb", "y"]], "ll")
    assert all(line == line.rstrip() for line in table.splitlines())


def test_fixed_width_table_wide_characters_take_two_columns():
    """CJK characters print two columns wide, so their column is sized to match."""
    table = fixed_width_table(["Name", "N"], [["日本語", 1], ["ab", 22]], "lr")
    assert table.splitlines() == [
        "Name     N",
        "------  --",
        "日本語   1",
        "ab      22",
    ]


def test_fixed_width_table_combining_marks_take_no_columns():
    """An accent stored as its own code point adds no width to its letter."""
    decomposed = "cafe\u0301"  # "e" followed by COMBINING ACUTE ACCENT
    table = fixed_width_table(["Name", "N"], [[decomposed, 1], ["abcdef", 2]], "lr")
    assert table.splitlines() == [
        "Name    N",
        "------  -",
        f"{decomposed}    1",
        "abcdef  2",
    ]


@pytest.mark.parametrize(
    ("cell", "width"),
    [
        pytest.param("café", 4, id="precomposed_accent"),
        pytest.param("cafe\u0301", 4, id="combining_accent"),
        pytest.param("日本語", 6, id="cjk"),
        pytest.param("\uff83\uff7d\uff84", 3, id="halfwidth_katakana"),
        pytest.param("\uff21\uff22", 4, id="fullwidth_latin"),
        pytest.param("\u0e01\u0e34\u0e19", 2, id="thai_vowel_sign"),
        # "한국" decomposed (NFD): six jamo that print as two syllables.
        pytest.param("\u1112\u1161\u11ab\u1100\u116e\u11a8", 4, id="decomposed_hangul"),
        pytest.param("\ufeffid", 2, id="byte_order_mark"),
        pytest.param("\U0001f642", 2, id="emoji"),
    ],
)
def test_fixed_width_table_measures_printed_width(cell, width):
    """The separator under a column is as long as its widest cell prints."""
    assert fixed_width_table(["X"], [[cell]]).splitlines()[1] == "-" * width


def test_fixed_width_table_right_aligns_non_ascii_cells_and_headers():
    """Right alignment accounts for both wide characters and combining marks."""
    table = fixed_width_table(
        ["旧表", "N"], [["ab", "日本"], ["cafe\u0301", "x"]], "rr"
    )
    assert table.splitlines() == [
        "旧表     N",
        "----  ----",
        "  ab  日本",
        "cafe\u0301     x",
    ]


def test_fixed_width_table_sizes_non_ascii_headers_without_rows():
    """The header's display width still controls an empty table's separator."""
    assert fixed_width_table(["日本", "N"], []).splitlines() == [
        "日本  N",
        "----  -",
    ]
