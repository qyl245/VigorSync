from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SRC))

from vigorsync_offline.plank_analysis import analyze_plank  # noqa: E402


BASE_POSITIONS: dict[int, tuple[float, float]] = {
    11: (0.60, 0.40),
    12: (0.60, 0.40),
    23: (0.40, 0.55),
    24: (0.40, 0.55),
    27: (0.20, 0.70),
    28: (0.20, 0.70),
    13: (0.60, 0.60),
    14: (0.60, 0.60),
    15: (0.80, 0.60),
    16: (0.80, 0.60),
    7: (0.64, 0.37),
    8: (0.64, 0.37),
}

# Upright stance with straight arms; used to mimic the frames recorded before
# the hold starts and after it ends.
STANDING_POSITIONS: dict[int, tuple[float, float]] = {
    11: (0.50, 0.20),
    12: (0.50, 0.20),
    13: (0.50, 0.40),
    14: (0.50, 0.40),
    15: (0.50, 0.60),
    16: (0.50, 0.60),
    23: (0.50, 0.50),
    24: (0.50, 0.50),
    25: (0.50, 0.65),
    26: (0.50, 0.65),
    27: (0.50, 0.80),
    28: (0.50, 0.80),
    7: (0.52, 0.18),
    8: (0.52, 0.18),
}


def make_frame(
    t_ms: int,
    positions: dict[int, tuple[float, float]],
    *,
    visibility: float = 0.9,
    width: int = 1000,
    height: int = 1000,
) -> dict:
    landmarks = [
        {"id": index, "x": 0.5, "y": 0.5, "z": 0.0, "visibility": visibility}
        for index in range(33)
    ]
    for index, (x, y) in positions.items():
        landmarks[index]["x"] = x
        landmarks[index]["y"] = y
    return {
        "t_ms": t_ms,
        "frame": t_ms // 33,
        "width": width,
        "height": height,
        "pose_confidence": visibility,
        "landmarks": landmarks,
    }


class PlankAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.landmarks = self.root / "landmarks.jsonl"
        self.summary = self.root / "summary.json"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def analyze(
        self,
        frames: list[dict],
        *,
        duration_s: float | None = 12.0,
        view: str = "side_left",
        target_seconds: int | None = 60,
    ) -> dict:
        self.landmarks.write_text(
            "\n".join(json.dumps(frame) for frame in frames) + "\n",
            encoding="utf-8",
        )
        summary: dict = {
            "exercise": "plank",
            "view": view,
            "mean_confidence": 0.9,
        }
        if duration_s is not None:
            summary["duration_s"] = duration_s
        self.summary.write_text(
            json.dumps(summary),
            encoding="utf-8",
        )
        return analyze_plank(
            self.landmarks,
            self.summary,
            view=view,
            target_seconds=target_seconds,
            project_root=PROJECT_ROOT,
        )

    def repeated(
        self,
        overrides: dict[int, tuple[float, float]] | None = None,
        *,
        count: int = 10,
        visibility: float = 0.9,
        start_ms: int = 0,
    ) -> list[dict]:
        positions = dict(BASE_POSITIONS)
        if overrides:
            positions.update(overrides)
        return [
            make_frame(
                start_ms + index * 100,
                positions,
                visibility=visibility,
            )
            for index in range(count)
        ]

    def standing(self, start_ms: int, *, count: int = 10) -> list[dict]:
        return [
            make_frame(start_ms + index * 100, STANDING_POSITIONS)
            for index in range(count)
        ]

    def codes(self, result: dict) -> set[str]:
        return {issue["issue_code"] for issue in result["issues"]}

    def test_normal_plank_has_no_issues(self) -> None:
        result = self.analyze(self.repeated(), duration_s=65.0)
        self.assertEqual("pass", result["sample"]["quality_status"])
        self.assertEqual(0, result["sample"]["active_issue_count"])
        self.assertEqual(0, result["sample"]["rep_count"])
        self.assertEqual(65.0, result["sample"]["hold_duration_s"])
        self.assertTrue(result["sample"]["target_reached"])
        self.assertEqual([], result["issues"])

    def test_hip_sag_is_detected(self) -> None:
        result = self.analyze(self.repeated({23: (0.40, 0.62), 24: (0.40, 0.62)}))
        codes = self.codes(result)
        self.assertIn("plank_hip_sag", codes)
        self.assertNotIn("plank_body_line_break", codes)

    def test_hip_pike_is_detected(self) -> None:
        result = self.analyze(self.repeated({23: (0.40, 0.46), 24: (0.40, 0.46)}))
        codes = self.codes(result)
        self.assertIn("plank_hip_pike", codes)
        self.assertNotIn("plank_body_line_break", codes)

    def test_head_lifted_is_detected(self) -> None:
        result = self.analyze(self.repeated({7: (0.60, 0.30), 8: (0.60, 0.30)}))
        self.assertIn("plank_head_lifted", self.codes(result))

    def test_head_dropped_is_detected(self) -> None:
        result = self.analyze(self.repeated({7: (0.60, 0.50), 8: (0.60, 0.50)}))
        self.assertIn("plank_head_dropped", self.codes(result))

    def test_shoulder_elbow_misalign_is_detected(self) -> None:
        result = self.analyze(
            self.repeated({13: (0.68, 0.60), 14: (0.68, 0.60), 15: (0.88, 0.52), 16: (0.88, 0.52)})
        )
        codes = self.codes(result)
        self.assertIn("plank_shoulder_elbow_misalign", codes)
        self.assertNotIn("plank_elbow_angle_off", codes)

    def test_elbow_angle_off_is_detected(self) -> None:
        result = self.analyze(
            self.repeated({15: (0.60, 0.80), 16: (0.60, 0.80)})
        )
        self.assertIn("plank_elbow_angle_off", self.codes(result))

    def test_insufficient_frames_skip_issues(self) -> None:
        result = self.analyze(self.repeated(visibility=0.1))
        self.assertEqual("insufficient", result["sample"]["quality_status"])
        self.assertEqual([], result["issues"])
        self.assertEqual(0, result["sample"]["active_issue_count"])

    def test_standing_frames_outside_hold_are_ignored(self) -> None:
        frames = (
            self.standing(0)
            + self.repeated(start_ms=5000)
            + self.standing(10000)
        )
        result = self.analyze(frames)
        self.assertEqual("pass", result["sample"]["quality_status"])
        self.assertEqual(0, result["sample"]["active_issue_count"])
        self.assertEqual([], result["issues"])
        self.assertEqual(1.0, result["sample"]["valid_frame_ratio"])

    def test_issues_inside_hold_use_hold_window_only(self) -> None:
        frames = (
            self.standing(0)
            + self.repeated(
                {23: (0.40, 0.62), 24: (0.40, 0.62)},
                start_ms=5000,
            )
            + self.standing(10000)
        )
        result = self.analyze(frames)
        self.assertIn("plank_hip_sag", self.codes(result))
        issue = next(
            item
            for item in result["issues"]
            if item["issue_code"] == "plank_hip_sag"
        )
        self.assertGreaterEqual(issue["anchor_s"], 5.0)
        self.assertLessEqual(issue["evidence_interval_s"][1], 5.9)

    def test_without_hold_window_is_insufficient(self) -> None:
        result = self.analyze(self.standing(0))
        self.assertEqual("insufficient", result["sample"]["status"])
        self.assertEqual("insufficient", result["sample"]["quality_status"])
        self.assertEqual(0.0, result["sample"]["hold_duration_s"])
        self.assertEqual([], result["issues"])

    def test_missing_summary_duration_uses_hold_window(self) -> None:
        frames = (
            self.standing(0)
            + self.repeated(start_ms=5000)
            + self.standing(10000)
        )
        result = self.analyze(frames, duration_s=None)
        self.assertEqual(0.9, result["sample"]["hold_duration_s"])
        self.assertFalse(result["sample"]["target_reached"])


if __name__ == "__main__":
    unittest.main()
