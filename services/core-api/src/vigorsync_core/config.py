"""Configuration for the VigorSync Core API."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def _environment_path(
    name: str,
    default: Path,
    *,
    legacy: str | None = None,
) -> Path:
    value = os.getenv(name, "").strip()
    if not value and legacy:
        value = os.getenv(legacy, "").strip()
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
if not os.getenv("VIGORYSYNC_PROJECT_ROOT", "").strip():
    os.environ["VIGORYSYNC_PROJECT_ROOT"] = str(PROJECT_ROOT)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    return float(raw)


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    db_path: Path
    session_root: Path
    host: str = "0.0.0.0"
    port: int = 8011
    live_url: str = "http://127.0.0.1:8020"
    live_internal_token: str | None = None
    offline_url: str = "http://127.0.0.1:8030"
    offline_internal_token: str = "vigorsync-offline-dev"
    offline_data_root: Path | None = None
    offline_analysis_enabled: bool = True
    mirror_token: str = "vigorsync-mirror-dev"
    pairing_code: str = "482913"
    weather_latitude: float | None = 22.5431
    weather_longitude: float | None = 114.0579
    weather_location: str | None = "深圳"
    weather_ip_geolocation: bool = True
    discovery_enabled: bool = True
    discovery_port: int = 8765
    mirror_name: str = "VigorSync Mirror"
    reconcile_enabled: bool = True
    reconcile_interval_s: float = 600.0
    reconcile_settle_s: float = 300.0
    reconcile_delete_orphans: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        project_root = _environment_path(
            "VIGORSYNC_PROJECT_ROOT",
            PROJECT_ROOT,
        )
        webdata = _environment_path(
            "VIGORYSYNC_WEBDATA_ROOT",
            project_root / "webdata",
            legacy="VIGORSYNC_WEBDATA_ROOT",
        )
        return cls(
            project_root=project_root,
            db_path=_environment_path(
                "VIGORYSYNC_CORE_DB",
                webdata / "core" / "core.db",
                legacy="VIGORSYNC_CORE_DB",
            ),
            session_root=_environment_path(
                "VIGORYSYNC_SESSION_ROOT",
                webdata / "sessions",
                legacy="VIGORSYNC_SESSION_ROOT",
            ),
            host=os.getenv("VIGORSYNC_CORE_HOST", "0.0.0.0"),
            port=int(os.getenv("VIGORSYNC_CORE_PORT", "8011")),
            live_url=os.getenv(
                "VIGORSYNC_LIVE_URL",
                "http://127.0.0.1:8020",
            ).rstrip("/"),
            live_internal_token=(
                os.getenv("VIGORSYNC_LIVE_INTERNAL_TOKEN") or None
            ),
            offline_url=os.getenv(
                "VIGORSYNC_OFFLINE_URL",
                "http://127.0.0.1:8030",
            ).rstrip("/"),
            offline_internal_token=os.getenv(
                "VIGORYSYNC_OFFLINE_INTERNAL_TOKEN",
                "vigorsync-offline-dev",
            ),
            offline_data_root=Path(
                os.getenv(
                    "VIGORYSYNC_OFFLINE_DATA_ROOT",
                    str(webdata / "offline"),
                )
            ).resolve(),
            offline_analysis_enabled=_env_bool(
                "VIGORYSYNC_OFFLINE_ANALYSIS_ENABLED",
                True,
            ),
            mirror_token=os.getenv(
                "VIGORSYNC_MIRROR_TOKEN",
                "vigorsync-mirror-dev",
            ),
            pairing_code=os.getenv("VIGORSYNC_PAIRING_CODE", "482913"),
            weather_latitude=(
                _env_optional_float("VIGORSYNC_WEATHER_LATITUDE")
                or 22.5431
            ),
            weather_longitude=(
                _env_optional_float("VIGORSYNC_WEATHER_LONGITUDE")
                or 114.0579
            ),
            weather_location=(
                os.getenv("VIGORSYNC_WEATHER_LOCATION") or "深圳"
            ),
            weather_ip_geolocation=_env_bool(
                "VIGORYSYNC_WEATHER_IP_GEOLOCATION",
                True,
            ),
            discovery_enabled=os.getenv(
                "VIGORYSYNC_DISCOVERY_ENABLED",
                "1",
            ).strip().lower()
            not in {"0", "false", "no", "off"},
            discovery_port=int(
                os.getenv("VIGORYSYNC_DISCOVERY_PORT")
                or os.getenv("VIGORSYNC_DISCOVERY_PORT")
                or "8765"
            ),
            mirror_name=os.getenv("VIGORYSYNC_MIRROR_NAME", "VigorSync Mirror"),
            reconcile_enabled=_env_bool("VIGORSYNC_RECONCILE_ENABLED", True),
            reconcile_interval_s=float(
                os.getenv("VIGORSYNC_RECONCILE_INTERVAL_S", "600")
            ),
            reconcile_settle_s=float(
                os.getenv("VIGORSYNC_RECONCILE_SETTLE_S", "300")
            ),
            reconcile_delete_orphans=_env_bool(
                "VIGORSYNC_RECONCILE_DELETE_ORPHANS",
                False,
            ),
        )

    def ensure_directories(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_root.mkdir(parents=True, exist_ok=True)
        if self.offline_data_root is not None:
            self.offline_data_root.mkdir(parents=True, exist_ok=True)
