"""Runtime configuration for the VigorSync Live Engine."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path


def _environment_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    return (
        Path(value).expanduser().resolve()
        if value
        else default.expanduser().resolve()
    )


def _default_project_root() -> Path:
    if getattr(sys, "frozen", False):
        data_root = Path(os.getenv("LOCALAPPDATA") or Path.home()).resolve()
        return data_root / "VigorSync"
    return Path(__file__).resolve().parents[4]


PROJECT_ROOT = _default_project_root()
_MACHINE_ENV_VALUES: dict[str, str] = {}


def _load_machine_env(project_root: Path) -> Path | None:
    """Load local machine settings when the parent shell did not pass them."""
    _MACHINE_ENV_VALUES.clear()
    explicit = os.getenv("VIGORSYNC_ENV_FILE", "").strip()
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = [project_root / "config" / "machine.env"]
        if os.getenv("LOCALAPPDATA"):
            candidates.append(
                Path(os.environ["LOCALAPPDATA"])
                / "VigorSync"
                / "config"
                / "machine.env"
            )

    for path in candidates:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            key, separator, value = line.partition("=")
            key = key.strip()
            if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            _MACHINE_ENV_VALUES[key] = value
            os.environ.setdefault(key, value)
        return path
    return None


_load_machine_env(PROJECT_ROOT)
if not os.getenv("VIGORSYNC_PROJECT_ROOT", "").strip():
    os.environ["VIGORSYNC_PROJECT_ROOT"] = str(PROJECT_ROOT)
DEFAULT_CAMERA_INDEX = 1


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_value(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = _env_value(name)
    return default if raw is None else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = _env_value(name)
    return default if raw is None else float(raw)


def _env_value(name: str) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        raw = _MACHINE_ENV_VALUES.get(name)
    return raw


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    session_root: Path
    host: str
    port: int
    camera_index: int
    camera_width: int
    camera_height: int
    camera_fps: int
    camera_backend: str
    jpeg_quality: int
    pose_model_complexity: int
    min_visibility: float
    metric_hz: float
    internal_token: str | None
    enable_dev_api: bool
    allowed_origins: tuple[str, ...]
    inference_fps: float = 20.0
    preview_fps: float = 15.0
    core_url: str | None = None
    core_internal_token: str | None = None
    tts_enabled: bool = False
    tts_voice: str | None = None
    tts_rate: int = 170
    tts_volume: float = 1.0
    tts_queue_size: int = 4
    tts_min_confidence: float = 0.75
    tts_code_cooldown_ms: int = 5000
    tts_global_cooldown_ms: int = 3000
    camera_first_frame_timeout_s: float = 3.0
    camera_backend_fallback: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = Path(
            _env_value("VIGORSYNC_PROJECT_ROOT") or str(PROJECT_ROOT)
        ).resolve()
        session_root = Path(
            _env_value("VIGORSYNC_SESSION_ROOT")
            or str(project_root / "webdata" / "sessions")
        ).resolve()
        origins = tuple(
            item.strip()
            for item in (
                _env_value("VIGORSYNC_ALLOWED_ORIGINS")
                or "http://127.0.0.1:8080,http://localhost:8080"
            ).split(",")
            if item.strip()
        )
        return cls(
            project_root=project_root,
            session_root=session_root,
            host=_env_value("VIGORSYNC_LIVE_HOST") or "127.0.0.1",
            port=_env_int("VIGORSYNC_LIVE_PORT", 8020),
            camera_index=_env_int(
                "VIGORSYNC_CAMERA_INDEX",
                DEFAULT_CAMERA_INDEX,
            ),
            camera_width=_env_int("VIGORSYNC_CAMERA_WIDTH", 640),
            camera_height=_env_int("VIGORSYNC_CAMERA_HEIGHT", 480),
            camera_fps=_env_int("VIGORSYNC_CAMERA_FPS", 30),
            camera_backend=(
                _env_value("VIGORSYNC_CAMERA_BACKEND")
                or ("dshow" if os.name == "nt" else "auto")
            ).lower(),
            jpeg_quality=max(
                30, min(95, _env_int("VIGORSYNC_JPEG_QUALITY", 80))
            ),
            pose_model_complexity=max(
                0,
                min(
                    2,
                    _env_int("VIGORSYNC_POSE_MODEL_COMPLEXITY", 0),
                ),
            ),
            min_visibility=max(
                0.1,
                min(
                    0.99,
                    float(
                        _env_value("VIGORSYNC_MIN_VISIBILITY") or "0.5"
                    ),
                ),
            ),
            metric_hz=max(
                1.0,
                min(
                    10.0,
                    float(_env_value("VIGORSYNC_METRIC_HZ") or "5"),
                ),
            ),
            internal_token=_env_value("VIGORSYNC_INTERNAL_TOKEN") or None,
            enable_dev_api=_env_bool("VIGORSYNC_ENABLE_DEV_API", True),
            allowed_origins=origins,
            inference_fps=max(
                5.0,
                min(
                    60.0,
                    float(_env_value("VIGORSYNC_INFERENCE_FPS") or "20"),
                ),
            ),
            preview_fps=max(
                5.0,
                min(
                    30.0,
                    float(_env_value("VIGORSYNC_PREVIEW_FPS") or "15"),
                ),
            ),
            core_url=_env_value("VIGORSYNC_CORE_URL") or None,
            core_internal_token=(
                _env_value("VIGORSYNC_CORE_INTERNAL_TOKEN") or None
            ),
            tts_enabled=_env_bool(
                "VIGORSYNC_TTS_ENABLED",
                os.name == "nt",
            ),
            tts_voice=_env_value("VIGORSYNC_TTS_VOICE") or None,
            tts_rate=max(
                80,
                min(320, _env_int("VIGORSYNC_TTS_RATE", 170)),
            ),
            tts_volume=max(
                0.0,
                min(
                    1.0,
                    float(_env_value("VIGORSYNC_TTS_VOLUME") or "1.0"),
                ),
            ),
            tts_queue_size=max(
                1,
                min(16, _env_int("VIGORSYNC_TTS_QUEUE_SIZE", 4)),
            ),
            tts_min_confidence=max(
                0.0,
                min(
                    1.0,
                    float(
                        _env_value("VIGORSYNC_TTS_MIN_CONFIDENCE") or "0.75"
                    ),
                ),
            ),
            tts_code_cooldown_ms=max(
                0,
                _env_int("VIGORSYNC_TTS_CODE_COOLDOWN_MS", 5000),
            ),
            tts_global_cooldown_ms=max(
                0,
                _env_int("VIGORSYNC_TTS_GLOBAL_COOLDOWN_MS", 3000),
            ),
            camera_first_frame_timeout_s=max(
                0.0,
                min(
                    30.0,
                    _env_float("VIGORSYNC_CAMERA_FIRST_FRAME_TIMEOUT_S", 3.0),
                ),
            ),
            camera_backend_fallback=_env_bool(
                "VIGORSYNC_CAMERA_BACKEND_FALLBACK",
                False,
            ),
        )

    def ensure_directories(self) -> None:
        self.session_root.mkdir(parents=True, exist_ok=True)
