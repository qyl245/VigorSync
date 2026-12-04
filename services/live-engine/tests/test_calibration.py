from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np


SERVICE_ROOT = Path(__file__).resolve().parents[1]
SRC = SERVICE_ROOT / "src"
PROJECT_ROOT = SERVICE_ROOT.parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import validate_contracts as contracts
from vigorsync_live.angle import AngleObservation, Landmark
from vigorsync_live.calibration import CalibrationEvaluator, CalibrationStep
from vigorsync_live.config import Settings
from vigorsync_live.pose import PoseFrame
from vigorsync_live.runtime import SessionRequest, SessionRuntime


BASE_POINTS = {
    0: (0.50, 0.08),
    7: (0.44, 0.09),
    8: (0.56, 0.09),
    11: (0.38, 0.30),
    12: (0.62, 0.30),
    23: (0.42, 0.56),
    24: (0.58, 0.56),
    27: (0.44, 0.90),
    28: (0.56, 0.90),
    31: (0.44, 0.94),
    32: (0.56, 0.94),
}


def make_pose(
    overrides: dict[int, tuple[float, float, float, float]] | None = None,
    *,
    detected: bool = True,
) -> PoseFrame:
    landmarks = [
        Landmark(index, 0.5, 0.5, 0.0, 0.95) for index in range(33)
    ]
    points = {
        index: (x, y, 0.0, 0.95)
        for index, (x, y) in BASE_POINTS.items()
    }
    if overrides:
        points.update(overrides)
    for index, (x, y, z, visibility) in points.items():
        landmarks[index] = Landmark(index, x, y, z, visibility)
    return PoseFrame(
        detected=detected,
        confidence=0.95,
        landmarks=tuple(landmarks),
        angle=AngleObservation(180.0, 0.95, 180.0, 180.0),
    )


class CalibrationEvaluatorTests(unittest.TestCase):
    def test_waits_for_body_before_starting(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        state = evaluator.update(make_pose(detected=False), 640, 480)

        self.assertEqual(CalibrationStep.BODY, state.step)
        self.assertEqual("stand_in_frame", state.hint_code)
        self.assertFalse(state.completed)

    def test_missing_ankles_keeps_full_body_step(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        state = evaluator.update(
            make_pose(
                {
                    27: (0.44, 0.90, 0.0, 0.2),
                    28: (0.56, 0.90, 0.0, 0.2),
                }
            ),
            640,
            480,
        )

        self.assertEqual(CalibrationStep.BODY, state.step)
        self.assertEqual("show_full_body", state.hint_code)

    def test_full_flow_completes_with_front_recommendation(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        state = evaluator.update(make_pose(), 640, 480)
        for _ in range(30):
            state = evaluator.update(make_pose(), 640, 480)

        self.assertTrue(state.completed)
        self.assertEqual(CalibrationStep.COMPLETED, state.step)
        self.assertEqual(1.0, state.progress)
        self.assertEqual("front", state.recommended_view)

    def test_too_close_requests_step_back(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        pose = make_pose(
            {
                27: (0.44, 0.98, 0.0, 0.95),
                28: (0.56, 0.98, 0.0, 0.95),
                31: (0.44, 0.98, 0.0, 0.95),
                32: (0.56, 0.98, 0.0, 0.95),
            }
        )
        state = evaluator.update(pose, 640, 480)
        for _ in range(3):
            state = evaluator.update(pose, 640, 480)

        self.assertEqual(CalibrationStep.DISTANCE, state.step)
        self.assertEqual("move_backward", state.hint_code)

    def test_too_far_requests_step_forward(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        pose = make_pose(
            {
                0: (0.50, 0.35, 0.0, 0.95),
                7: (0.44, 0.36, 0.0, 0.95),
                8: (0.56, 0.36, 0.0, 0.95),
                27: (0.44, 0.75, 0.0, 0.95),
                28: (0.56, 0.75, 0.0, 0.95),
                31: (0.44, 0.77, 0.0, 0.95),
                32: (0.56, 0.77, 0.0, 0.95),
            }
        )
        state = evaluator.update(pose, 640, 480)
        for _ in range(3):
            state = evaluator.update(pose, 640, 480)

        self.assertEqual(CalibrationStep.DISTANCE, state.step)
        self.assertEqual("move_forward", state.hint_code)

    def test_center_hint_follows_mirrored_display(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        shifted = {
            index: (x + 0.15, y, z, visibility)
            for index, (x, y, z, visibility) in {
                index: (*point, 0.0, 0.95)
                for index, point in BASE_POINTS.items()
            }.items()
        }
        pose = make_pose(shifted)
        state = evaluator.update(pose, 640, 480)
        for _ in range(12):
            state = evaluator.update(pose, 640, 480)

        self.assertEqual(CalibrationStep.CENTERING, state.step)
        self.assertEqual("move_right", state.hint_code)

    def test_side_stance_recommends_camera_side(self) -> None:
        evaluator = CalibrationEvaluator(stable_frames=3)
        pose = make_pose(
            {
                11: (0.48, 0.30, -0.3, 0.95),
                12: (0.52, 0.30, 0.1, 0.95),
            }
        )
        state = evaluator.update(pose, 640, 480)
        for _ in range(30):
            state = evaluator.update(pose, 640, 480)

        self.assertTrue(state.completed)
        self.assertEqual("side_left", state.recommended_view)


class CalibrationSource:
    def __init__(self, count: int = 600) -> None:
        self.count = count
        self.index = 0

    def open(self) -> None:
        return None

    def read(self):
        if self.index >= self.count:
            return None
        self.index += 1
        time.sleep(0.003)
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def close(self) -> None:
        return None


class CalibrationPose:
    def process(self, frame, frame_index: int, t_ms: int) -> PoseFrame:
        del frame, frame_index, t_ms
        return make_pose()

    def close(self) -> None:
        return None


class CalibrationRuntimeTests(unittest.TestCase):
    def test_runtime_calibrates_before_going_active(self) -> None:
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
                calibration_stable_frames=3,
            )
            request = SessionRequest(
                session_id="s_calibration_test",
                exercise="squat",
                view="side_left",
                target_reps=3,
                session_dir=root / "sessions" / "s_calibration_test",
                source_kind="video",
                calibration_required=True,
            )
            runtime = SessionRuntime(
                request,
                settings,
                source_factory=lambda: CalibrationSource(),
                estimator_factory=CalibrationPose,
                recording_fps=30,
            )
            runtime.start()
            deadline = time.monotonic() + 5
            while (
                runtime.status != "active"
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)

            self.assertEqual("active", runtime.status, runtime.error)
            # 校准结果应立刻成为当前会话的机位。
            self.assertEqual("front", runtime.view)
            profile_path = settings.calibration_profile_path
            self.assertTrue(profile_path.is_file())
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            self.assertEqual(
                "vigorsync-calibration-v1",
                profile["schema_version"],
            )
            self.assertEqual("front", profile["recommended_view"])
            self.assertFalse(profile["applied"])

            events = runtime.events_after(0)
            self.assertIn(
                "calibration.state",
                {event["type"] for event in events},
            )
            schemas = contracts.load_schemas()
            registry = contracts.build_registry(schemas)
            for event in events:
                self.assertEqual(
                    [],
                    contracts.validate_payload(
                        event,
                        schemas["live-event.schema.json"],
                        registry,
                    ),
                )
            runtime.stop()


class CalibrationApiTests(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        import vigorsync_live.app as app_module

        self.app_module = app_module
        self.original_settings = app_module.settings
        self.temp = tempfile.TemporaryDirectory()
        self.settings = replace(
            self.original_settings,
            project_root=Path(self.temp.name),
        )
        app_module.settings = self.settings
        self.client = TestClient(app_module.app)

    def tearDown(self) -> None:
        self.app_module.settings = self.original_settings
        self.temp.cleanup()

    def test_profile_status_then_apply(self) -> None:
        path = self.settings.calibration_profile_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": "vigorsync-calibration-v1",
                    "calibrated_at": "2026-01-01T00:00:00Z",
                    "recommended_view": "side_left",
                    "applied": False,
                }
            ),
            encoding="utf-8",
        )
        status = self.client.get("/dev/v1/calibration")
        self.assertEqual(200, status.status_code)
        self.assertEqual("side_left", status.json()["recommended_view"])
        self.assertFalse(status.json()["applied"])
        payload = self.app_module.SessionStartPayload(
            exercise="squat",
            view="front",
            source_kind="camera",
        )
        # 存在历史 profile 也必须重新校准：每次相机启动都校准。
        self.assertTrue(self.app_module._needs_calibration(payload))

        applied = self.client.post("/dev/v1/calibration/apply")
        self.assertTrue(applied.json()["applied"])
        after = self.client.get("/dev/v1/calibration")
        self.assertTrue(after.json()["applied"])
        self.assertEqual("side_left", after.json()["recommended_view"])

    def test_unusable_profiles_do_not_block_recalibration(self) -> None:
        path = self.settings.calibration_profile_path
        path.parent.mkdir(parents=True, exist_ok=True)
        unusable = {
            "truncated": '{"calibrated_at": ',
            "missing_version": json.dumps(
                {
                    "calibrated_at": "2026-01-01T00:00:00Z",
                    "recommended_view": "side_left",
                    "applied": False,
                }
            ),
            "viewless": json.dumps(
                {
                    "schema_version": "vigorsync-calibration-v1",
                    "calibrated_at": "2026-01-01T00:00:00Z",
                    "recommended_view": None,
                    "applied": False,
                }
            ),
            "unknown_view": json.dumps(
                {
                    "schema_version": "vigorsync-calibration-v1",
                    "calibrated_at": "2026-01-01T00:00:00Z",
                    "recommended_view": "ceiling",
                    "applied": False,
                }
            ),
        }
        payload = self.app_module.SessionStartPayload(
            exercise="squat",
            view="front",
            source_kind="camera",
        )
        for name, text in unusable.items():
            with self.subTest(profile=name):
                path.write_text(text, encoding="utf-8")
                status = self.client.get("/dev/v1/calibration")
                self.assertEqual(200, status.status_code)
                self.assertFalse(status.json()["calibrated"])
                self.assertIsNone(status.json()["recommended_view"])
                self.assertTrue(status.json()["applied"])
                applied = self.client.post("/dev/v1/calibration/apply")
                self.assertFalse(applied.json()["applied"])
                self.assertTrue(self.app_module._needs_calibration(payload))

    def test_apply_preserves_profile_and_leaves_no_temp_files(self) -> None:
        path = self.settings.calibration_profile_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": "vigorsync-calibration-v1",
                    "calibrated_at": "2026-01-01T00:00:00Z",
                    "recommended_view": "side_left",
                    "applied": False,
                    "metrics": {"body_span": 0.5},
                }
            ),
            encoding="utf-8",
        )
        applied = self.client.post("/dev/v1/calibration/apply")
        self.assertTrue(applied.json()["applied"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(payload["applied"])
        self.assertIn("applied_at", payload)
        self.assertEqual({"body_span": 0.5}, payload["metrics"])
        self.assertEqual(
            [path.name],
            [item.name for item in path.parent.iterdir()],
        )

    def test_reset_removes_profile(self) -> None:
        path = self.settings.calibration_profile_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        reset = self.client.post("/dev/v1/calibration/reset")
        self.assertTrue(reset.json()["reset"])
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
