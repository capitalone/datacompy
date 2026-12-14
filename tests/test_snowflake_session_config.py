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

"""Unit tests for live Snowflake session connection parameter resolution.

These cover ``_snowflake_connection_parameters`` only. No Snowpark session is
created.
"""

import json

import pytest

from tests.conftest import (
    REQUIRED_SNOWFLAKE_ENV,
    SNOWFLAKE_CONNECTION_CONFIG_ENV,
    _snowflake_connection_parameters,
)

SNOWFLAKE_TEST_ENV = (
    SNOWFLAKE_CONNECTION_CONFIG_ENV,
    *REQUIRED_SNOWFLAKE_ENV,
    "SF_WAREHOUSE",
    "SF_DATABASE",
    "SF_SCHEMA",
)


@pytest.fixture
def clean_env(monkeypatch):
    """Remove every Snowflake test environment variable."""
    for name in SNOWFLAKE_TEST_ENV:
        monkeypatch.delenv(name, raising=False)


def test_env_path_defaults_to_externalbrowser(monkeypatch, clean_env):
    monkeypatch.setenv("SF_ACCOUNT", "acct")
    monkeypatch.setenv("SF_UID", "user")

    assert _snowflake_connection_parameters() == {
        "account": "acct",
        "user": "user",
        "authenticator": "externalbrowser",
    }


def test_env_path_applies_optional_session_context(monkeypatch, clean_env):
    monkeypatch.setenv("SF_ACCOUNT", "acct")
    monkeypatch.setenv("SF_UID", "user")
    monkeypatch.setenv("SF_WAREHOUSE", "wh")
    monkeypatch.setenv("SF_DATABASE", "db")
    monkeypatch.setenv("SF_SCHEMA", "sch")

    assert _snowflake_connection_parameters() == {
        "account": "acct",
        "user": "user",
        "authenticator": "externalbrowser",
        "warehouse": "wh",
        "database": "db",
        "schema": "sch",
    }


def test_env_path_skips_when_required_variables_are_missing(monkeypatch, clean_env):
    monkeypatch.setenv("SF_ACCOUNT", "acct")

    with pytest.raises(pytest.skip.Exception, match="SF_UID"):
        _snowflake_connection_parameters()


def test_config_file_is_returned_as_is(monkeypatch, clean_env, tmp_path):
    config = tmp_path / "connection.json"
    payload = {
        "account": "acct",
        "user": "svc",
        "private_key_file": "/secrets/key.p8",
        "password": "unused-with-key",
        "warehouse": "wh",
    }
    config.write_text(json.dumps(payload))
    monkeypatch.setenv(SNOWFLAKE_CONNECTION_CONFIG_ENV, str(config))

    assert _snowflake_connection_parameters() == payload


def test_config_file_does_not_require_account_env(monkeypatch, clean_env, tmp_path):
    config = tmp_path / "connection.json"
    config.write_text(json.dumps({"account": "acct", "user": "svc", "password": "pw"}))
    monkeypatch.setenv(SNOWFLAKE_CONNECTION_CONFIG_ENV, str(config))

    assert _snowflake_connection_parameters()["password"] == "pw"


def test_config_file_missing_skips(monkeypatch, clean_env, tmp_path):
    missing = tmp_path / "missing.json"
    monkeypatch.setenv(SNOWFLAKE_CONNECTION_CONFIG_ENV, str(missing))

    with pytest.raises(pytest.skip.Exception, match="file not found"):
        _snowflake_connection_parameters()


def test_config_file_invalid_json_skips(monkeypatch, clean_env, tmp_path):
    config = tmp_path / "bad.json"
    config.write_text("{not-json")
    monkeypatch.setenv(SNOWFLAKE_CONNECTION_CONFIG_ENV, str(config))

    with pytest.raises(pytest.skip.Exception, match="SF_CONNECTION_CONFIG"):
        _snowflake_connection_parameters()


def test_config_file_non_object_skips(monkeypatch, clean_env, tmp_path):
    config = tmp_path / "list.json"
    config.write_text(json.dumps(["account", "user"]))
    monkeypatch.setenv(SNOWFLAKE_CONNECTION_CONFIG_ENV, str(config))

    with pytest.raises(pytest.skip.Exception, match="JSON object"):
        _snowflake_connection_parameters()
