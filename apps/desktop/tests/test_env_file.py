"""machine.env 加载器测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

DESKTOP_ROOT = Path(__file__).resolve().parents[1]
if str(DESKTOP_ROOT) not in sys.path:
    sys.path.insert(0, str(DESKTOP_ROOT))

import env_file  # noqa: E402


SAMPLE = """
# 注释行
VIGORYSYNC_CAMERA_INDEX=2
export VIGORYSYNC_CAMERA_BACKEND="msmf"
VIGORYSYNC_WEATHER_LOCATION='深圳'
EMPTY_VALUE=
INVALID_LINE
"""


def test_parse_env_file_supports_comments_quotes_and_chinese(tmp_path: Path) -> None:
    path = tmp_path / "machine.env"
    path.write_text(SAMPLE, encoding="utf-8")

    settings = env_file.parse_env_file(path)

    assert settings["VIGORYSYNC_CAMERA_INDEX"] == "2"
    assert settings["VIGORYSYNC_CAMERA_BACKEND"] == "msmf"
    assert settings["VIGORYSYNC_WEATHER_LOCATION"] == "深圳"
    assert settings["EMPTY_VALUE"] == ""
    assert "INVALID_LINE" not in settings


def test_load_env_files_keeps_existing_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "machine.env"
    path.write_text(SAMPLE, encoding="utf-8")
    monkeypatch.setenv("VIGORYSYNC_CAMERA_INDEX", "1")
    monkeypatch.delenv("VIGORYSYNC_WEATHER_LOCATION", raising=False)

    results = env_file.load_env_files([path])

    assert results[0].applied == 3
    assert results[0].skipped == 1
    import os

    assert os.environ["VIGORYSYNC_CAMERA_INDEX"] == "1"
    assert os.environ["VIGORYSYNC_WEATHER_LOCATION"] == "深圳"


def test_load_env_files_override_replaces_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "machine.env"
    path.write_text(SAMPLE, encoding="utf-8")
    monkeypatch.setenv("VIGORYSYNC_CAMERA_INDEX", "1")

    env_file.load_env_files([path], override=True)

    import os

    assert os.environ["VIGORYSYNC_CAMERA_INDEX"] == "2"


def test_missing_file_is_skipped_silently(tmp_path: Path) -> None:
    results = env_file.load_env_files([tmp_path / "missing.env"])
    assert results == []


def test_default_env_paths_prefers_explicit_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = tmp_path / "custom.env"
    monkeypatch.setenv(env_file.ENV_FILE_ENV_VAR, str(explicit))

    paths = env_file.default_env_paths(tmp_path, tmp_path, tmp_path)

    assert paths == [explicit]
