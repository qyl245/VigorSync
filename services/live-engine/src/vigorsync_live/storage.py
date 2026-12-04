"""Thread-safe JSONL and session output helpers."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CALIBRATION_SCHEMA_VERSION = "vigorsync-calibration-v1"
CALIBRATION_VIEWS = frozenset(
    {
        "front",
        "rear",
        "oblique_left",
        "oblique_right",
        "side_left",
        "side_right",
    }
)


def load_calibration_profile(path: Path) -> dict[str, Any] | None:
    """Return the stored calibration profile when it is usable.

    Missing, truncated, unknown-version or view-less profiles all return
    ``None`` so callers treat the machine as uncalibrated instead of
    silently skipping calibration forever.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        return None
    if not payload.get("calibrated_at"):
        return None
    if payload.get("recommended_view") not in CALIBRATION_VIEWS:
        return None
    return payload


def write_calibration_profile(path: Path, payload: dict[str, Any]) -> None:
    """Persist the profile atomically so readers never see partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open(
            "w",
            encoding="utf-8",
            buffering=64 * 1024,
        )
        self._lock = threading.Lock()
        self._last_flush = time.monotonic()

    def write(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            if not self._handle.closed:
                self._handle.write(line + "\n")
                now = time.monotonic()
                if now - self._last_flush >= 1.0:
                    self._handle.flush()
                    self._last_flush = now

    def close(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.flush()
                self._handle.close()
