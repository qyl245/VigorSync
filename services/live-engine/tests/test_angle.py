from __future__ import annotations

import sys
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from vigorsync_live.angle import (
    Landmark,
    calculate_primary_angle,
    plank_posture_valid,
    pushup_posture_valid,
)


def landmarks_with_knees(
    left_ankle: tuple[float, float],
    right_ankle: tuple[float, float],
):
    values = [
        Landmark(index, 0.5, 0.5, 0.0, 0.99)
        for index in range(33)
    ]
    values[23] = Landmark(23, 0.4, 0.4, 0.0, 0.99)
    values[25] = Landmark(25, 0.5, 0.5, 0.0, 0.99)
    values[27] = Landmark(27, left_ankle[0], left_ankle[1], 0.0, 0.99)
    values[24] = Landmark(24, 0.4, 0.4, 0.0, 0.99)
    values[26] = Landmark(26, 0.5, 0.5, 0.0, 0.99)
    values[28] = Landmark(28, right_ankle[0], right_ankle[1], 0.0, 0.99)
    return values


class AngleTests(unittest.TestCase):
    def test_squat_straight_knee(self) -> None:
        landmarks = landmarks_with_knees(
            (0.6, 0.6),
            (0.6, 0.6),
        )
        observation = calculate_primary_angle(landmarks, "squat", "side_left")
        self.assertAlmostEqual(observation.angle_deg or 0, 180.0, places=5)

    def test_squat_bent_knee(self) -> None:
        landmarks = landmarks_with_knees(
            (0.6, 0.4),
            (0.6, 0.4),
        )
        observation = calculate_primary_angle(landmarks, "squat", "side_left")
        self.assertAlmostEqual(observation.angle_deg or 0, 90.0, places=5)

    def test_low_visibility_is_rejected(self) -> None:
        landmarks = landmarks_with_knees(
            (0.6, 0.6),
            (0.6, 0.6),
        )
        landmarks[25] = Landmark(25, 0.4, 0.5, 0.0, 0.1)
        observation = calculate_primary_angle(
            landmarks,
            "squat",
            "side_left",
            min_visibility=0.5,
        )
        self.assertIsNone(observation.left_deg)
        self.assertIsNotNone(observation.right_deg)

    def test_pushup_posture_rejects_vertical_torso(self) -> None:
        landmarks = [
            Landmark(index, 0.5, 0.5, 0.0, 0.99)
            for index in range(33)
        ]
        landmarks[11] = Landmark(11, 0.4, 0.5, 0.0, 0.99)
        landmarks[27] = Landmark(27, 0.6, 0.5, 0.0, 0.99)
        landmarks[12] = Landmark(12, 0.4, 0.5, 0.0, 0.99)
        landmarks[28] = Landmark(28, 0.6, 0.5, 0.0, 0.99)
        self.assertTrue(
            pushup_posture_valid(landmarks, "side_left", 640, 480)
        )

        landmarks[11] = Landmark(11, 0.5, 0.2, 0.0, 0.99)
        landmarks[27] = Landmark(27, 0.5, 0.7, 0.0, 0.99)
        landmarks[12] = Landmark(12, 0.5, 0.2, 0.0, 0.99)
        landmarks[28] = Landmark(28, 0.5, 0.7, 0.0, 0.99)
        self.assertFalse(
            pushup_posture_valid(landmarks, "side_left", 640, 480)
        )


class PlankPostureTests(unittest.TestCase):
    def _base(self) -> list[Landmark]:
        return [
            Landmark(index, 0.5, 0.5, 0.0, 0.99)
            for index in range(33)
        ]

    def test_plank_hold_accepts_horizontal_body_with_bent_elbow(self) -> None:
        landmarks = self._base()
        landmarks[11] = Landmark(11, 0.60, 0.40, 0.0, 0.99)
        landmarks[13] = Landmark(13, 0.60, 0.60, 0.0, 0.99)
        landmarks[15] = Landmark(15, 0.80, 0.60, 0.0, 0.99)
        landmarks[27] = Landmark(27, 0.20, 0.48, 0.0, 0.99)
        self.assertTrue(
            plank_posture_valid(landmarks, "side_left", 640, 480)
        )

    def test_plank_hold_rejects_standing_or_straight_arm(self) -> None:
        standing = self._base()
        standing[11] = Landmark(11, 0.50, 0.30, 0.0, 0.99)
        standing[13] = Landmark(13, 0.50, 0.50, 0.0, 0.99)
        standing[15] = Landmark(15, 0.50, 0.70, 0.0, 0.99)
        standing[27] = Landmark(27, 0.50, 0.90, 0.0, 0.99)
        self.assertFalse(
            plank_posture_valid(standing, "side_left", 640, 480)
        )

        straight_arm = self._base()
        straight_arm[11] = Landmark(11, 0.60, 0.40, 0.0, 0.99)
        straight_arm[13] = Landmark(13, 0.40, 0.40, 0.0, 0.99)
        straight_arm[15] = Landmark(15, 0.20, 0.40, 0.0, 0.99)
        straight_arm[27] = Landmark(27, 0.20, 0.48, 0.0, 0.99)
        self.assertFalse(
            plank_posture_valid(straight_arm, "side_left", 640, 480)
        )

    def test_plank_hold_rejects_non_side_view(self) -> None:
        landmarks = self._base()
        self.assertFalse(
            plank_posture_valid(landmarks, "front", 640, 480)
        )


if __name__ == "__main__":
    unittest.main()
