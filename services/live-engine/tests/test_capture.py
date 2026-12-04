"""摄像头打开策略测试：索引回退、后端回退与参数读回。"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from vigorsync_live import capture as capture_mod
from vigorsync_live.capture import FrameSourceError, OpenCvCameraSource
from vigorsync_live.config import Settings

FRAME = np.zeros((4, 4, 3), dtype=np.uint8)


class FakeVideoCapture:
    """按 (index, backend) 计划模拟 OpenCV 摄像头。"""

    plan: dict[tuple[int, int | None], str] = {}
    calls: list[tuple[int, int | None]] = []

    def __init__(self, index: int, api: int | None = None) -> None:
        self.index = index
        self.api = api
        behavior = self.plan.get((index, api), "open_failed")
        self.pending_frames = 1 if behavior == "ok" else 0
        self.opened = behavior != "open_failed"
        self.released = False
        self.read_calls = 0
        self.props: dict[int, float] = {
            capture_mod.cv2.CAP_PROP_FRAME_WIDTH: 640.0,
            capture_mod.cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
            capture_mod.cv2.CAP_PROP_FPS: 30.0,
        }
        FakeVideoCapture.calls.append((index, api))

    def isOpened(self) -> bool:
        return self.opened

    def release(self) -> None:
        self.released = True

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = float(value)
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.read_calls += 1
        if self.pending_frames > 0:
            self.pending_frames -= 1
            return True, FRAME.copy()
        if self.plan.get((self.index, self.api)) == "no_frame_slow":
            time.sleep(0.01)
        return False, None


@pytest.fixture(autouse=True)
def fake_cv2(monkeypatch: pytest.MonkeyPatch) -> type[FakeVideoCapture]:
    FakeVideoCapture.plan = {}
    FakeVideoCapture.calls = []
    monkeypatch.setattr(capture_mod.cv2, "VideoCapture", FakeVideoCapture)
    return FakeVideoCapture


def _settings(**overrides: object) -> Settings:
    settings = Settings.from_env()
    defaults = {
        "camera_index": 1,
        "camera_backend": "auto",
        "camera_first_frame_timeout_s": 0.05,
        "camera_backend_fallback": False,
    }
    defaults.update(overrides)
    return replace(settings, **defaults)


def test_uses_configured_index_first() -> None:
    FakeVideoCapture.plan = {(1, capture_mod.cv2.CAP_DSHOW): "ok"}
    source = OpenCvCameraSource(_settings())
    source.open()

    assert source.active_index == 1
    assert source.active_backend == "dshow"
    assert source.attempts[0]["result"] == "ok"
    source.close()


def test_falls_back_to_next_index(caplog: pytest.LogCaptureFixture) -> None:
    FakeVideoCapture.plan = {(0, capture_mod.cv2.CAP_DSHOW): "ok"}
    source = OpenCvCameraSource(_settings())
    with caplog.at_level(logging.WARNING):
        source.open()

    assert source.active_index == 0
    assert any("falling back to index 0" in item.message for item in caplog.records)
    source.close()


def test_backend_falls_back_when_no_first_frame() -> None:
    FakeVideoCapture.plan = {
        (1, capture_mod.cv2.CAP_DSHOW): "no_frame",
        (1, capture_mod.cv2.CAP_MSMF): "ok",
    }
    source = OpenCvCameraSource(_settings())
    source.open()

    assert source.active_index == 1
    assert source.active_backend == "msmf"
    results = [(item["index"], item["backend"], item["result"]) for item in source.attempts]
    assert results[0] == (1, "dshow", "no_frame")
    assert results[-1] == (1, "msmf", "ok")
    source.close()


def test_explicit_backend_does_not_fall_back_by_default() -> None:
    FakeVideoCapture.plan = {(1, capture_mod.cv2.CAP_MSMF): "ok"}
    source = OpenCvCameraSource(_settings(camera_backend="dshow"))
    with pytest.raises(FrameSourceError):
        source.open()


def test_explicit_backend_can_opt_in_to_fallback() -> None:
    FakeVideoCapture.plan = {(1, capture_mod.cv2.CAP_MSMF): "ok"}
    settings = _settings(camera_backend="dshow", camera_backend_fallback=True)
    source = OpenCvCameraSource(settings)
    source.open()

    assert source.active_backend == "msmf"
    source.close()


def test_reads_back_actual_resolution_and_fps() -> None:
    FakeVideoCapture.plan = {(1, capture_mod.cv2.CAP_DSHOW): "ok"}
    source = OpenCvCameraSource(_settings())
    source.open()
    # 模拟驱动降级：请求 640x480，实际 1280x720。
    source.actual_width = 1280

    info = source.info()
    assert info["requested"]["width"] == 640
    assert info["requested"]["height"] == 480
    assert info["actual"]["width"] == 1280
    assert info["actual"]["height"] == 480
    assert info["actual"]["fps"] == 30.0
    source.close()


def test_first_probe_frame_is_not_dropped() -> None:
    FakeVideoCapture.plan = {(1, capture_mod.cv2.CAP_DSHOW): "ok"}
    source = OpenCvCameraSource(_settings())
    source.open()
    capture = source._capture

    first = source.read()

    assert first is not None
    assert capture is not None
    assert capture.read_calls == 1  # 首次 read 直接复用探测帧
    source.close()


def test_cancel_event_interrupts_first_frame_wait() -> None:
    FakeVideoCapture.plan = {
        (1, capture_mod.cv2.CAP_DSHOW): "no_frame_slow",
    }
    cancel = threading.Event()
    source = OpenCvCameraSource(
        _settings(camera_first_frame_timeout_s=5.0),
        cancel_event=cancel,
    )
    timer = threading.Timer(0.05, cancel.set)
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(FrameSourceError, match="cancelled"):
            source.open()
    finally:
        timer.cancel()
        source.close()

    assert time.monotonic() - started < 1.0


def test_all_attempts_fail_with_summary() -> None:
    source = OpenCvCameraSource(_settings())
    with pytest.raises(FrameSourceError) as excinfo:
        source.open()

    message = str(excinfo.value)
    assert "cannot open camera" in message
    assert "open_failed" in message
