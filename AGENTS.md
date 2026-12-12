# AGENTS.md

Instructions for AI coding agents (and human contributors) working in this
repository. This file is the single source of truth for repo guidance;
`CLAUDE.md` redirects here.

## Project overview

DataComPy compares two DataFrames or tables across multiple backends: Pandas,
Polars, Spark (classic and Connect), and Snowflake. It originated as a
replacement for SAS's `PROC COMPARE`. v1 is released; `__version__` in
`datacompy/__init__.py` is the source of truth for the current version.

- Python >= 3.10; backends beyond pandas/polars are optional installs
  (`pip install "datacompy[spark]"`, `[snowflake]`)
- `datacompy/__init__.py` defines the public API surface

## Commands

```bash
# setup
pip install -e ".[dev]"
pre-commit install

# test
pytest                                        # all tests except Spark Connect / live Snowflake
pytest tests/test_pandas.py                   # single backend
pytest tests/test_pandas.py::test_name        # single test
pytest --cov=datacompy --cov-report=term-missing
pytest -c pytest-connect.ini tests/test_spark.py tests/comparator/
pytest -m spark_connect tests/test_spark_connect.py   # each Connect command in its own process
pytest -m snowflake                           # live Snowflake; needs SF_ACCOUNT and SF_UID

# lint and format (CI gate)
ruff check .
ruff format --check .
mypy .                                        # not run by CI; run explicitly

# docs
make sphinx

# local CI matrix (mirrors .github/workflows/test-package.yml mode for mode)
pip install "tox<4" tox-conda
tox -e lint
tox -e py312-nospark                          # fast, no Spark
tox -e py312-spark4-pandas3                   # the one env covering Spark Connect
```

The Makefile wraps test targets (`make test`, `test-ansi`, `test-connect`,
`test-snowflake`, `test-cov`, `test-all`). Human-facing contributor docs live in
`docs/source/developer_instructions.rst`.

### Test gotchas that cost real time

- Three pytest configs exist (`pytest.ini`, `pytest-ansi.ini`,
  `pytest-connect.ini`) and `-c` replaces rather than layers config. A change
  touching Spark casting or null handling must pass both the default and ANSI
  runs.
- Always pass `--cov=datacompy`. A dotted submodule (`--cov=datacompy.cli`)
  triggers a numpy double-import and fails ~100 tests with a confusing
  `_NoValueType` `TypeError`.
- Spark tests need Java 17 and the `spark` extra; newer JDKs fail with
  `py4j.protocol` errors. Session-backed Snowflake tests are marked
  `snowflake` and deselected by default; opt in with `pytest -m snowflake`
  (needs `SF_ACCOUNT` and `SF_UID`). CLI Snowflake stubs in
  `tests/cli/test_snowflake.py` always run.
- A classic Spark session and a Spark Connect session cannot coexist in one
  pytest process, so the two Connect commands never share a run.
- Keep git worktrees outside the repo checkout: a nested `tests/conftest.py`
  makes pytest abort the entire run with `ImportPathMismatchError`.

## Architecture

Strategy pattern throughout. Before changing behavior, read the module you are
touching; the notes below are only the traps that are invisible from any single
file.

- `datacompy/base.py` defines the `BaseCompare` ABC; each backend implements it
  in `pandas.py`, `polars.py`, `spark.py`, `snowflake.py`.
- `datacompy/comparator/` holds per-type column comparators (numeric, string,
  boolean, array) per backend. Dispatch protocol: `compare()` returning `None`
  means "not my type, try the next comparator"; raising instead of returning
  `None` breaks the chain. There is no `can_compare()`. Return types are
  backend-specific: Pandas returns a boolean `Series`, Polars a boolean `Expr`,
  Spark/Snowflake a boolean Column expression (Snowflake used to mutate via
  `col_match` and return a DataFrame; that is gone); Polars comparators and
  `columns_equal` take explicit `dtype1`/`dtype2` next to the `pl.Expr`s, since
  an `Expr` has no `.dtype`. Custom comparators run before the built-ins and
  receive that backend's column args (for Polars: `col1, col2, dtype1, dtype2`;
  for Spark/Snowflake: `dataframe, col1, col2`) plus all kwargs, so they must
  tolerate extras. Snowflake `_intersect_compare` batches match columns with
  one `with_columns` call; do not reintroduce per-column `withColumn`. If every comparator returns
  `None` the column compares `False` rather than erroring, except two nulls
  compare `True` (Pandas, Polars, Spark, and Snowflake all implement that
  null-safe fallback).
- Spark Connect: never import `pyspark.sql.functions` or `pyspark.sql.Window`
  at module scope; resolve them from the object being operated on with
  `get_spark_functions(df)` / `get_spark_window(df)`
  (`datacompy/comparator/utility.py`). Never import `pyspark.sql.connect.*` at
  module scope either: it needs the optional `grpcio`, and the optional-import
  `try/except` in `__init__.py` would silently drop `SparkSQLCompare`.
- `build_report_data()` returns a typed `ReportData` (`datacompy/report.py`)
  and is public API: shape changes are breaking changes.
  `tests/test_report_snapshots.py` asserts rendered output against the exact
  bytes of fixtures in `tests/snapshots/`.
- CLI (`datacompy/cli/`): `parser.py`'s `OPTIONS` tuple is the single source of
  truth for the argument surface. Adding a library kwarg to the CLI is one new
  `Opt` row, never a hand-written duplicate. Exit codes are a contract: `0`
  match, `1` mismatch, `2` error, `130` interrupt.

## Code conventions

Style is decided by tools, not by debate: ruff (lint + format) runs as a
pre-commit hook and in CI. If `ruff format` disagrees with your layout, ruff
wins. What the tools cannot check:

- All code fully type-hinted; `mypy --strict` clean.
- NumPy-style docstrings.
- Absolute imports only (ruff TID252).
- Plain `def test_*()` functions at module level, not `class Test*` suites,
  unless the file already uses classes.
- No em dashes or emojis in docs, docstrings, commit messages, or PR text.

## Making changes (humans and agents)

Keep it focused. One PR does one thing: one bug fix, one feature, one docs
correction, one dependency bump. Small, focused PRs are easy to review and get
merged; sprawling PRs that bundle unrelated work stall. When proposing work:

- Split unrelated changes into separate PRs. A bug fix and a dependency bump
  never share a branch. Refactors do not ride along with behavior changes.
- No drive-by edits: do not rename, reorganize, or reformat code outside the
  scope of the change. Format only the files you touched.
- Every behavior change ships with a test that fails without the change.
- API or behavior changes update the docs in the same PR (`docs/source/`,
  docstrings, README as applicable).
- Changes to the public API surface (`datacompy/__init__.py`, `ReportData`,
  constructor signatures) are breaking: say so explicitly in the PR
  description.
- Run the gates locally before opening a PR: `ruff check .`,
  `ruff format --check .`, and `pytest` for the affected backends. Spark
  changes should also pass the matching tox env.
- Do not bump the package version in a PR; releases are cut from `main` by
  tagging and the release workflow owns the version.
- Agents: propose changes for a human to review. Do not push to upstream,
  open PRs, or comment on issues without explicit approval from a maintainer.

## Pull requests

- PR description covers: what changed, why, and how it was tested. Link the
  issue it closes.
- Commits follow Conventional Commits v1.0.0: `type(scope): description`,
  single line, terse. Types: feat, fix, docs, refactor, perf, test, build, ci,
  chore, revert; `!` suffix for breaking changes.
- Branch from `main`. It is the default branch and where all work lands
  (squash-merged). `support/0.19.x` is archived: critical security fixes only.
- CI must be green before review. Note that Snowflake validation against a
  live session does not happen in CI; Snowflake changes need it by hand.

## Boundaries

- Always: run pre-commit hooks (never `--no-verify` to skip them), follow the
  patterns already present in the file you are editing, run tests before
  claiming a change works.
- Ask a maintainer first: adding or changing dependencies, editing
  `.github/workflows/` or `tox.ini` (the header of each records deliberate
  matrix decisions and their costs), changing public API signatures,
  regenerating snapshot fixtures.
- Never: commit secrets or credentials; hand-edit files under
  `tests/snapshots/` (their exact bytes are the assertion; regenerate with
  `DATACOMPY_REGEN_SNAPSHOTS=1 pytest tests/test_report_snapshots.py`);
  loosen the `openjdk>=17.0.8,<18` floor in the
  tox Spark envs (conda-forge ships GraalVM builds below it that replace
  CPython with GraalPy and break pip); import `pyspark` or
  `pyspark.sql.connect` at module scope; delete or skip a failing test instead
  of fixing it.
