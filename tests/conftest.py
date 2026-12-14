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

"""Shared pytest fixtures.

Snowflake session fixtures build a live Snowpark session when the opt-in
``snowflake`` marker suite is selected. Session-backed tests are deselected by
default; see ``pytest.ini``.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest

try:
    from snowflake.snowpark.session import Session
except ModuleNotFoundError:
    Session = None  # type: ignore

REQUIRED_SNOWFLAKE_ENV = ("SF_ACCOUNT", "SF_UID")
OPTIONAL_SNOWFLAKE_ENV = {
    "warehouse": "SF_WAREHOUSE",
    "database": "SF_DATABASE",
    "schema": "SF_SCHEMA",
}
SNOWFLAKE_CONNECTION_CONFIG_ENV = "SF_CONNECTION_CONFIG"


def _snowflake_connection_parameters() -> dict[str, Any]:
    """Build Snowpark connection parameters from a JSON file or the environment.

    When ``SF_CONNECTION_CONFIG`` is set, that JSON object is returned as-is
    (full control over connector kwargs). Otherwise the env-based path requires
    ``SF_ACCOUNT`` and ``SF_UID`` and always uses ``externalbrowser`` SSO.
    ``SF_WAREHOUSE``, ``SF_DATABASE``, and ``SF_SCHEMA`` are optional; if
    omitted, any defaults configured on the Snowflake user
    (``DEFAULT_WAREHOUSE`` / ``DEFAULT_NAMESPACE``) apply.
    """
    config_path = os.environ.get(SNOWFLAKE_CONNECTION_CONFIG_ENV)
    if config_path:
        path = Path(config_path)
        try:
            raw = json.loads(path.read_text())
        except FileNotFoundError:
            pytest.skip(
                f"live Snowflake session: {SNOWFLAKE_CONNECTION_CONFIG_ENV} "
                f"file not found: {path}"
            )
        except (OSError, json.JSONDecodeError) as exc:
            pytest.skip(
                f"live Snowflake session: {SNOWFLAKE_CONNECTION_CONFIG_ENV} "
                f"{path}: {exc}"
            )
        if not isinstance(raw, dict):
            pytest.skip(
                f"live Snowflake session: {SNOWFLAKE_CONNECTION_CONFIG_ENV} "
                "must contain a JSON object of connection parameters, got "
                f"{type(raw).__name__}."
            )
        return raw

    missing = [name for name in REQUIRED_SNOWFLAKE_ENV if not os.environ.get(name)]
    if missing:
        pytest.skip(
            "live Snowflake session requires "
            + ", ".join(REQUIRED_SNOWFLAKE_ENV)
            + f"; missing: {', '.join(missing)}"
        )

    params: dict[str, Any] = {
        "account": os.environ["SF_ACCOUNT"],
        "user": os.environ["SF_UID"],
        "authenticator": "externalbrowser",
    }
    for key, env_name in OPTIONAL_SNOWFLAKE_ENV.items():
        value = os.environ.get(env_name)
        if value:
            params[key] = value
    return params


@pytest.fixture(scope="module")
def snowflake_session() -> Session:  # type: ignore
    if Session is None:
        pytest.skip("snowflake.snowpark is not installed")
    return Session.builder.configs(_snowflake_connection_parameters()).create()
