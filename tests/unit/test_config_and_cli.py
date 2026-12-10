from __future__ import annotations

import pytest
from typer.testing import CliRunner

from logsage import __version__
from logsage.cli import app
from logsage.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "LOGSAGE_ANTHROPIC_MODEL"):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.anthropic_api_key is None
    assert s.enable_write_tools is False
    assert 0 <= s.confidence_threshold <= 1


def test_model_and_key_read_from_standard_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    s = Settings(_env_file=None)
    assert s.anthropic_model == "claude-haiku-5-5"
    assert s.anthropic_api_key is not None
    assert s.anthropic_api_key.get_secret_value() == "sk-test-secret"
    assert "sk-test-secret" not in repr(s)


def test_prefixed_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGSAGE_TOP_K", "8")
    monkeypatch.setenv("LOGSAGE_ENABLE_WRITE_TOOLS", "true")
    s = Settings(_env_file=None)
    assert s.top_k == 8
    assert s.enable_write_tools is True


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_cli_config_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    result = CliRunner().invoke(app, ["config"])
    assert result.exit_code == 0
    assert "sk-test-secret" not in result.output
