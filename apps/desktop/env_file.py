"""读取 config/machine.env，把本机配置注入进程环境变量。

优先级：已存在的进程/系统环境变量 > machine.env > 代码默认值。
加载器只补齐缺失的键，不覆盖已有环境变量。
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

ENV_FILE_NAME = "machine.env"
ENV_FILE_ENV_VAR = "VIGORYSYNC_ENV_FILE"

_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QUOTES = ("'", '"')


@dataclass(frozen=True, slots=True)
class EnvFileLoad:
    """一次 machine.env 加载结果，用于启动日志。"""

    path: Path
    applied: int
    skipped: int


def parse_env_file(path: Path) -> dict[str, str]:
    """解析 KEY=VALUE 文件，支持注释、空行、export 前缀和引号值。"""
    text = path.read_text(encoding="utf-8-sig")
    settings: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not _KEY_PATTERN.match(key):
            LOGGER.warning("忽略 %s 第 %s 行：不是合法的 KEY=VALUE", path, lineno)
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in _QUOTES:
            value = value[1:-1]
        settings[key] = value
    return settings


def default_env_paths(app_dir: Path, source_root: Path, data_root: Path) -> list[Path]:
    """按优先级返回候选 machine.env 路径。"""
    explicit = os.getenv(ENV_FILE_ENV_VAR)
    if explicit:
        return [Path(explicit).expanduser()]
    candidates = [
        app_dir / "config" / ENV_FILE_NAME,
        source_root / "config" / ENV_FILE_NAME,
        data_root / "config" / ENV_FILE_NAME,
    ]
    unique: list[Path] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


def load_env_files(
    paths: list[Path],
    *,
    override: bool = False,
) -> list[EnvFileLoad]:
    """依次加载候选文件；默认只补齐缺失键。"""
    results: list[EnvFileLoad] = []
    explicit = bool(os.getenv(ENV_FILE_ENV_VAR))
    for path in paths:
        if not path.is_file():
            if explicit:
                LOGGER.warning("指定的 machine.env 不存在：%s", path)
            continue
        try:
            settings = parse_env_file(path)
        except OSError:
            LOGGER.exception("读取 machine.env 失败：%s", path)
            continue
        applied = 0
        skipped = 0
        for key, value in settings.items():
            if not override and key in os.environ:
                skipped += 1
                continue
            os.environ[key] = value
            applied += 1
        results.append(EnvFileLoad(path=path, applied=applied, skipped=skipped))
    return results


def describe_loads(results: list[EnvFileLoad]) -> list[str]:
    """生成不含配置值的日志行，避免密钥写入日志。"""
    return [
        f"{item.path}：注入 {item.applied} 项，保留已有环境变量 {item.skipped} 项"
        for item in results
    ]
