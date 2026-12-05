from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np


SERVICE_ROOT = Path(__file__).resolve().parents[1]
SRC = SERVICE_ROOT / "src"
PROJECT_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import validate_contracts as contracts
from vigorsync_live.angle import AngleObservation, Landmark
from vigorsync_live.config import Settings
from vigorsync_live.pose import PoseFrame
from vigorsync_live.runtime import SessionRequest, SessionRuntime


class FakeSource:
    def __init__(self, count: int = 70) -> None:
        self.count = count
        self.index = 0

    def open(self) -> None:
        time.sleep(0.3)
        return None

    def read(self):
        if self.index >= self.count:
            return None
        self.index += 1
        time.sleep(0.02)
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def close(self) -> None:
        return None


class BurstSource(FakeSource):
    def read(self):
        if self.index >= self.count:
            return None
        self.index += 1
        time.sleep(0.005)
        return np.zeros((48, 64, 3), dtype=np.uint8)


class FakePose:
    def __init__(self) -> None:
        self.index = 0

    def process(self, frame, frame_index: int, t_ms: int) -> PoseFrame:
        del frame, frame_index, t_ms
        if self.index < 8:
            angle = 175.0
        elif self.index < 48:
            angle = 75.0
        else:
            angle = 175.0
        self.index += 1
        landmarks = [
            Landmark(
                id=index,
                x=0.5,
                y=0.5,
                z=0.0,
                visibility=0.95,
            )
            for index in range(33)
        ]
        landmarks[11] = Landmark(11, 0.72, 0.34, 0.0, 0.95)
        landmarks[12] = Landmark(12, 0.72, 0.36, 0.0, 0.95)
        landmarks[23] = Landmark(23, 0.48, 0.64, 0.0, 0.95)
        landmarks[24] = Landmark(24, 0.48, 0.66, 0.0, 0.95)
        landmarks[27] = Landmark(27, 0.48, 0.88, 0.0, 0.95)
        landmarks[28] = Landmark(28, 0.48, 0.88, 0.0, 0.95)
        return PoseFrame(
            detected=True,
            confidence=0.95,
            landmarks=tuple(landmarks),
            angle=AngleObservation(angle, 0.95, angle, angle),
        )

    def close(self) -> None:
        return None


class NoPersonPose:
    def process(self, frame, frame_index: int, t_ms: int) -> PoseFrame:
        del frame, frame_index, t_ms
        return PoseFrame(
            detected=False,
            confidence=0.0,
            landmarks=(),
            angle=AngleObservation(None, 0.0, None, None),
        )

    def close(self) -> None:
        return None


class PlankFakePose:
    def __init__(self, hold_after_ms: int = 800) -> None:
        self.hold_after_ms = hold_after_ms

    def process(self, frame, frame_index: int, t_ms: int) -> PoseFrame:
        del frame, frame_index
        holding = t_ms >= self.hold_after_ms
        landmarks = [
            Landmark(index, 0.5, 0.5, 0.0, 0.95)
            for index in range(33)
        ]
        if holding:
            landmarks[11] = Landmark(11, 0.60, 0.40, 0.0, 0.95)
            landmarks[13] = Landmark(13, 0.60, 0.60, 0.0, 0.95)
            landmarks[15] = Landmark(15, 0.80, 0.60, 0.0, 0.95)
            landmarks[27] = Landmark(27, 0.20, 0.48, 0.0, 0.95)
        else:
            landmarks[11] = Landmark(11, 0.50, 0.30, 0.0, 0.95)
            landmarks[13] = Landmark(13, 0.50, 0.50, 0.0, 0.95)
            landmarks[15] = Landmark(15, 0.50, 0.70, 0.0, 0.95)
            landmarks[27] = Landmark(27, 0.50, 0.90, 0.0, 0.95)
        return PoseFrame(
            detected=True,
            confidence=0.95,
            landmarks=tuple(landmarks),
            angle=AngleObservation(90.0, 0.95, 90.0, 90.0),
        )

    def close(self) -> None:
        return None


class RecordingSpeechBackend:
    name = "recording-test"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def speak(self, text: str) -> None:
        self.calls.append(text)

    def warm(self, texts: tuple[str, ...]) -> None:
        del texts

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None


class RuntimeTests(unittest.TestCase):
    def test_runtime_writes_contract_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                project_root=root,
                session_root=root / "sessions",
                host="127.0.0.1",
                port=8020,
                camera_index=0,
                camera_width=64,
                camera_height=48,
                camera_fps=30,
                camera_backend="auto",
                jpeg_quality=80,
                pose_model_complexity=0,
                min_visibility=0.5,
                metric_hz=5,
                internal_token=None,
                enable_dev_api=True,
                allowed_origins=(),
                inference_fps=120.0,
                preview_fps=15.0,
            )
            request = SessionRequest(
                session_id="s_runtime_test",
                exercise="squat",
                view="side_left",
                target_reps=3,
                session_dir=root / "sessions" / "s_runtime_test",
                source_kind="video",
            )
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: FakeSource(),
                estimator_factory=FakePose,
                recording_fps=30,
            )
            runtime.start()
            deadline = time.monotonic() + 3
            while runtime.status != "active" and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(1.85)
            result = runtime.stop()

            self.assertEqual("finalized", result["status"])
            self.assertGreaterEqual(runtime.latest_metrics["reps"], 1)
            self.assertTrue(
                {"camera_open_ms", "first_frame_ms", "pose_init_ms", "active_ms"}
                <= set(runtime.startup_timings)
            )
            for artifact in result["artifacts"].values():
                path = Path(artifact)
                self.assertTrue(path.is_file(), artifact)
                self.assertGreater(path.stat().st_size, 0, artifact)

            schemas = contracts.load_schemas()
            registry = contracts.build_registry(schemas)
            summary = json.loads(
                Path(result["artifacts"]["summary_path"]).read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                [],
                contracts.validate_payload(
                    summary,
                    schemas["session-summary.schema.json"],
                    registry,
                ),
            )
            capture = cv2.VideoCapture(result["artifacts"]["video_path"])
            video_duration = (
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
                / max(capture.get(cv2.CAP_PROP_FPS), 1.0)
            )
            capture.release()
            self.assertLess(
                abs(video_duration - summary["duration_s"]),
                0.75,
                "recording timeline must stay aligned with session duration",
            )

            landmark_lines = (
                Path(result["artifacts"]["landmarks_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            )
            self.assertGreater(len(landmark_lines), 0)
            first_landmark = json.loads(landmark_lines[0])
            self.assertLess(
                first_landmark["t_ms"],
                100,
                "landmark time must start at the first recording frame",
            )
            self.assertEqual(
                [],
                contracts.validate_payload(
                    json.loads(landmark_lines[0]),
                    schemas["landmark-frame.schema.json"],
                    registry,
                ),
            )

            event_lines = (
                Path(result["artifacts"]["events_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            )
            event_types = set()
            for line in event_lines:
                event = json.loads(line)
                event_types.add(event["type"])
                self.assertEqual(
                    [],
                    contracts.validate_payload(
                        event,
                        schemas["live-event.schema.json"],
                        registry,
                    ),
                )
            self.assertIn("rep.completed", event_types)
            self.assertIn("form.alert", event_types)
            self.assertIn("session.state", event_types)
            form_alerts = [
                json.loads(line)
                for line in event_lines
                if json.loads(line)["type"] == "form.alert"
            ]
            self.assertTrue(form_alerts)
            self.assertTrue(form_alerts[0]["payload"]["joints"])

    def test_runtime_stays_preparing_without_a_detected_person(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                project_root=root,
                session_root=root / "sessions",
                host="127.0.0.1",
                port=8020,
                camera_index=0,
                camera_width=64,
                camera_height=48,
                camera_fps=30,
                camera_backend="auto",
                jpeg_quality=80,
                pose_model_complexity=0,
                min_visibility=0.5,
                metric_hz=5,
                internal_token=None,
                enable_dev_api=True,
                allowed_origins=(),
                inference_fps=120.0,
                preview_fps=15.0,
            )
            request = SessionRequest(
                session_id="s_no_person_test",
                exercise="squat",
                view="front",
                target_reps=1,
                session_dir=root / "sessions" / "s_no_person_test",
                source_kind="video",
            )
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: BurstSource(count=1000),
                estimator_factory=NoPersonPose,
                recording_fps=30,
            )
            runtime.start()
            time.sleep(0.8)

            self.assertEqual("preparing", runtime.status)
            self.assertNotIn("active_ms", runtime.startup_timings)
            self.assertEqual(0, runtime.latest_metrics["reps"])
            runtime.stop()

    def test_runtime_caps_inference_frequency(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                project_root=root,
                session_root=root / "sessions",
                host="127.0.0.1",
                port=8020,
                camera_index=0,
                camera_width=64,
                camera_height=48,
                camera_fps=30,
                camera_backend="auto",
                jpeg_quality=80,
                pose_model_complexity=0,
                min_visibility=0.5,
                metric_hz=5,
                internal_token=None,
                enable_dev_api=True,
                allowed_origins=(),
                inference_fps=10.0,
                preview_fps=15.0,
            )
            request = SessionRequest(
                session_id="s_throttle_test",
                exercise="squat",
                view="front",
                target_reps=3,
                session_dir=root / "sessions" / "s_throttle_test",
                source_kind="video",
            )
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: BurstSource(count=1000),
                estimator_factory=FakePose,
                recording_fps=30,
            )
            runtime.start()
            time.sleep(0.55)
            counts = runtime.counts
            runtime.stop()

            self.assertGreater(counts["throttle_waits"], 0)
            self.assertLessEqual(counts["processed_frames"], 7)

    def test_training_timer_excludes_pause(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                project_root=root,
                session_root=root / "sessions",
                host="127.0.0.1",
                port=8020,
                camera_index=0,
                camera_width=64,
                camera_height=48,
                camera_fps=30,
                camera_backend="auto",
                jpeg_quality=80,
                pose_model_complexity=0,
                min_visibility=0.5,
                metric_hz=10,
                internal_token=None,
                enable_dev_api=True,
                allowed_origins=(),
                inference_fps=20.0,
                preview_fps=15.0,
            )
            request = SessionRequest(
                session_id="s_timer_test",
                exercise="squat",
                view="front",
                target_reps=3,
                session_dir=root / "sessions" / "s_timer_test",
                source_kind="video",
            )
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: BurstSource(count=1000),
                estimator_factory=FakePose,
                recording_fps=30,
            )
            runtime.start()
            deadline = time.monotonic() + 3
            while runtime.status != "active" and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(0.25)
            runtime.pause()
            time.sleep(0.15)
            paused_at = runtime.latest_metrics["elapsed_s"]
            time.sleep(0.15)
            paused_later = runtime.latest_metrics["elapsed_s"]
            self.assertLess(abs(paused_later - paused_at), 0.08)

            runtime.resume()
            time.sleep(0.2)
            result = runtime.stop()
            self.assertGreater(result["summary"]["elapsed_s"], paused_later + 0.1)

    def test_plank_timer_counts_only_hold_time(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                project_root=root,
                session_root=root / "sessions",
                host="127.0.0.1",
                port=8020,
                camera_index=0,
                camera_width=64,
                camera_height=48,
                camera_fps=30,
                camera_backend="auto",
                jpeg_quality=80,
                pose_model_complexity=0,
                min_visibility=0.5,
                metric_hz=5,
                internal_token=None,
                enable_dev_api=True,
                allowed_origins=(),
                inference_fps=120.0,
                preview_fps=15.0,
            )
            request = SessionRequest(
                session_id="s_plank_hold_test",
                exercise="plank",
                view="side_left",
                target_reps=60,
                session_dir=root / "sessions" / "s_plank_hold_test",
                source_kind="video",
            )
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: BurstSource(count=1000),
                estimator_factory=lambda: PlankFakePose(hold_after_ms=800),
                recording_fps=30,
            )
            runtime.start()
            deadline = time.monotonic() + 3
            while runtime.status != "active" and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(0.4)
            standing_elapsed = runtime.latest_metrics["elapsed_s"]
            self.assertLess(standing_elapsed, 0.2)

            time.sleep(1.2)
            result = runtime.stop()
            hold_elapsed = result["summary"]["elapsed_s"]
            self.assertGreater(hold_elapsed, 0.4)
            self.assertLess(hold_elapsed, 1.4)
            summary = json.loads(
                Path(result["artifacts"]["summary_path"]).read_text(
                    encoding="utf-8"
                )
            )
            self.assertAlmostEqual(summary["duration_s"], hold_elapsed, places=1)

    def test_runtime_speaks_target_milestone_and_disables_on_stop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = Settings(
                project_root=root,
                session_root=root / "sessions",
                host="127.0.0.1",
                port=8020,
                camera_index=0,
                camera_width=64,
                camera_height=48,
                camera_fps=30,
                camera_backend="auto",
                jpeg_quality=80,
                pose_model_complexity=0,
                min_visibility=0.5,
                metric_hz=5,
                internal_token=None,
                enable_dev_api=True,
                allowed_origins=(),
                inference_fps=120.0,
                preview_fps=15.0,
                tts_enabled=True,
            )
            request = SessionRequest(
                session_id="s_speech_test",
                exercise="squat",
                view="side_left",
                target_reps=1,
                session_dir=root / "sessions" / "s_speech_test",
                source_kind="video",
            )
            backend = RecordingSpeechBackend()
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: FakeSource(),
                estimator_factory=FakePose,
                speech_backend_factory=lambda: backend,
                recording_fps=30,
            )
            runtime.start()
            deadline = time.monotonic() + 3
            while (
                runtime.status != "active"
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            time.sleep(1.85)
            result = runtime.stop()

            self.assertEqual("finalized", result["status"])
            self.assertIn("目标完成", backend.calls)
            speech = runtime.speech_status
            self.assertGreaterEqual(speech["queued_total"], 1)
            self.assertGreaterEqual(speech["spoken_total"], 1)
            self.assertFalse(speech["enabled"])


if __name__ == "__main__":
    unittest.main()
