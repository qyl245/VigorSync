"""Camera and fixed-video frame sources."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from .config import Settings


LOGGER = logging.getLogger(__name__)

# Windows 的 DirectShow 索引取决于设备枚举顺序，会在插拔/重启后变化。
# 优先使用配置索引，失败时在下列范围内回退到第一个可打开的摄像头。
CAMERA_INDEX_FALLBACK_RANGE = 5

# auto 模式下的后端尝试顺序；显式配置 dshow/msmf 时只尝试该后端。
CAMERA_BACKEND_ORDER = ("dshow", "msmf", "default")


class FrameSourceError(RuntimeError):
    """Raised when a camera or video source cannot be opened."""


class FrameSource(Protocol):
    def open(self) -> None: ...

    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


@dataclass(slots=True)
class OpenCvCameraSource:
    settings: Settings
    cancel_event: threading.Event | None = None
    active_index: int | None = field(init=False, default=None)
    active_backend: str | None = field(init=False, default=None)
    actual_width: int = field(init=False, default=0)
    actual_height: int = field(init=False, default=0)
    actual_fps: float = field(init=False, default=0.0)
    first_frame_ms: float = field(init=False, default=0.0)
    attempts: list[dict[str, Any]] = field(init=False, default_factory=list)
    _capture: cv2.VideoCapture | None = field(init=False, default=None)
    _pending_frame: np.ndarray | None = field(init=False, default=None)

    def _backend_order(self) -> list[str]:
        backend = (self.settings.camera_backend or "auto").strip().lower()
        if backend not in {"dshow", "msmf"}:
            return list(CAMERA_BACKEND_ORDER)
        order = [backend]
        if self.settings.camera_backend_fallback:
            order.append("msmf" if backend == "dshow" else "dshow")
        return order

    def _open_capture(self, index: int, backend: str) -> cv2.VideoCapture:
        if backend == "dshow" and hasattr(cv2, "CAP_DSHOW"):
            return cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if backend == "msmf" and hasattr(cv2, "CAP_MSMF"):
            return cv2.VideoCapture(index, cv2.CAP_MSMF)
        return cv2.VideoCapture(index)

    def _apply_props(self, capture: cv2.VideoCapture) -> None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera_height)
        capture.set(cv2.CAP_PROP_FPS, self.settings.camera_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _read_first_frame(
        self,
        capture: cv2.VideoCapture,
        timeout_s: float,
    ) -> tuple[np.ndarray | None, float]:
        started = time.monotonic()
        deadline = started + timeout_s
        while time.monotonic() < deadline:
            if self._cancelled():
                raise FrameSourceError("camera open cancelled")
            ok, frame = capture.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                return frame, (time.monotonic() - started) * 1000
            time.sleep(0.02)
        return None, (time.monotonic() - started) * 1000

    def _cancelled(self) -> bool:
        return bool(self.cancel_event and self.cancel_event.is_set())

    def open(self) -> None:
        preferred = self.settings.camera_index
        index_candidates = [preferred] + [
            index
            for index in range(CAMERA_INDEX_FALLBACK_RANGE)
            if index != preferred
        ]
        first_frame_timeout = max(0.0, float(self.settings.camera_first_frame_timeout_s))

        backends = self._backend_order()
        for backend_index, backend in enumerate(backends):
            for index in index_candidates:
                if self._cancelled():
                    raise FrameSourceError("camera open cancelled")
                started = time.monotonic()
                capture = self._open_capture(index, backend)
                attempt: dict[str, Any] = {"index": index, "backend": backend}
                if not capture.isOpened():
                    capture.release()
                    attempt["result"] = "open_failed"
                    attempt["ms"] = round((time.monotonic() - started) * 1000, 1)
                    self.attempts.append(attempt)
                    continue

                self._apply_props(capture)
                frame: np.ndarray | None = None
                first_frame_ms = 0.0
                if first_frame_timeout > 0:
                    try:
                        frame, first_frame_ms = self._read_first_frame(
                            capture,
                            first_frame_timeout,
                        )
                    except Exception:
                        capture.release()
                        raise
                    if frame is None:
                        capture.release()
                        attempt["result"] = "no_frame"
                        attempt["ms"] = round(
                            (time.monotonic() - started) * 1000,
                            1,
                        )
                        self.attempts.append(attempt)
                        continue

                attempt["result"] = "ok"
                attempt["ms"] = round((time.monotonic() - started) * 1000, 1)
                self.attempts.append(attempt)
                configured_backend = (
                    self.settings.camera_backend or "auto"
                ).strip().lower()
                if index != preferred:
                    LOGGER.warning(
                        "camera index %s unavailable; falling back to index %s",
                        preferred,
                        index,
                    )
                if index != preferred or backend != configured_backend:
                    LOGGER.info(
                        "camera opened with index %s backend %s (configured %s/%s)",
                        index,
                        backend,
                        preferred,
                        configured_backend,
                    )
                self._capture = capture
                self._pending_frame = frame
                self.active_index = index
                self.active_backend = backend
                self.first_frame_ms = round(first_frame_ms, 1)
                self._read_back_actuals(capture)
                return

            if backend_index + 1 < len(backends):
                LOGGER.warning(
                    "camera backend %s produced no usable camera; trying next backend",
                    backend,
                )

        raise FrameSourceError(
            "cannot open camera: " + self._describe_attempts(preferred)
        )

    def _read_back_actuals(self, capture: cv2.VideoCapture) -> None:
        self.actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.actual_fps = round(float(capture.get(cv2.CAP_PROP_FPS) or 0.0), 3)
        if (
            self.actual_width != self.settings.camera_width
            or self.actual_height != self.settings.camera_height
        ):
            LOGGER.warning(
                "camera resolution %sx%s differs from requested %sx%s",
                self.actual_width,
                self.actual_height,
                self.settings.camera_width,
                self.settings.camera_height,
            )
        if self.actual_fps and abs(self.actual_fps - self.settings.camera_fps) > 0.5:
            LOGGER.warning(
                "camera fps %.2f differs from requested %s",
                self.actual_fps,
                self.settings.camera_fps,
            )

    def _describe_attempts(self, preferred: int) -> str:
        if not self.attempts:
            return f"index {preferred} (no attempt recorded)"
        recent = self.attempts[-6:]
        detail = ", ".join(
            f"{item['backend']}:{item['index']}={item['result']}"
            for item in recent
        )
        return f"index {preferred} (tried {detail})"

    def read(self) -> np.ndarray | None:
        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
            return frame
        if self._capture is None:
            raise FrameSourceError("camera is not open")
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        self._pending_frame = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def info(self) -> dict[str, Any]:
        return {
            "index": self.active_index,
            "backend": self.active_backend,
            "requested": {
                "index": self.settings.camera_index,
                "width": self.settings.camera_width,
                "height": self.settings.camera_height,
                "fps": self.settings.camera_fps,
            },
            "actual": {
                "width": self.actual_width,
                "height": self.actual_height,
                "fps": self.actual_fps,
            },
            "first_frame_ms": self.first_frame_ms,
            "attempts": list(self.attempts),
        }


@dataclass(slots=True)
class OpenCvVideoSource:
    path: Path
    realtime: bool = False
    _capture: cv2.VideoCapture | None = field(init=False, default=None)
    _delay_s: float = field(init=False, default=0.0)

    def open(self) -> None:
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            capture.release()
            raise FrameSourceError(f"cannot open video: {self.path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self._delay_s = 1.0 / fps if self.realtime and fps > 0 else 0.0
        self._capture = capture

    def read(self) -> np.ndarray | None:
        if self._capture is None:
            raise FrameSourceError("video is not open")
        ok, frame = self._capture.read()
        if not ok:
            return None
        if self._delay_s > 0:
            import time

            time.sleep(self._delay_s)
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
