"""First-use camera position calibration.

Turns MediaPipe pose landmarks into a small four-step state machine:
full body -> distance -> centering -> orientation. Each step needs a run
of consecutive stable frames before it advances, which suppresses jitter
and keeps the mirror guidance from flickering.

All horizontal geometry is evaluated in mirror-display coordinates
(``x_display = 1 - x``) so the left/right hints match what the user sees
in the mirrored preview.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .pose import PoseFrame


HEAD_IDS = (0, 7, 8)
ANKLE_IDS = (27, 28)
SHOULDER_IDS = (11, 12)
HIP_IDS = (23, 24)
FRAME_MARGIN = 0.02
MIN_BODY_SPAN = 0.15

HINT_TEXTS = {
    "stand_in_frame": "请站到镜子前，完整展示头部与脚部",
    "show_full_body": "请后退，让头部和脚部都进入画面",
    "move_backward": "请后退一步，距离有点近",
    "move_forward": "请向前一步，距离有点远",
    "move_left": "请向左移动半步",
    "move_right": "请向右移动半步",
    "hold_still": "保持站姿，正在确认机位",
    "recognizing": "保持站姿，正在识别训练机位",
    "completed": "校准完成，开始训练",
}


class CalibrationStep(str, Enum):
    BODY = "body"
    DISTANCE = "distance"
    CENTERING = "centering"
    ORIENTATION = "orientation"
    COMPLETED = "completed"


STEP_INDEX = {
    CalibrationStep.BODY: 1,
    CalibrationStep.DISTANCE: 2,
    CalibrationStep.CENTERING: 3,
    CalibrationStep.ORIENTATION: 4,
    CalibrationStep.COMPLETED: 5,
}
TOTAL_STEPS = 4


@dataclass(frozen=True, slots=True)
class CalibrationState:
    step: CalibrationStep
    hint_code: str
    hint: str
    progress: float
    completed: bool
    recommended_view: str | None
    metrics: dict[str, float | None]

    def to_payload(self) -> dict[str, Any]:
        return {
            "step": self.step.value,
            "step_index": STEP_INDEX[self.step],
            "total_steps": TOTAL_STEPS,
            "hint": self.hint,
            "hint_code": self.hint_code,
            "progress": round(self.progress, 6),
            "completed": self.completed,
            "recommended_view": self.recommended_view,
            "metrics": dict(self.metrics),
        }


class CalibrationEvaluator:
    """Stateful evaluator fed one processed pose frame at a time."""

    def __init__(
        self,
        *,
        stable_frames: int = 12,
        distance_min: float = 0.45,
        distance_max: float = 0.88,
        center_tolerance: float = 0.10,
        front_ratio: float = 0.65,
        side_ratio: float = 0.45,
        min_visibility: float = 0.5,
    ) -> None:
        self.required_frames = max(1, int(stable_frames))
        self.distance_min = float(distance_min)
        self.distance_max = float(distance_max)
        self.center_tolerance = float(center_tolerance)
        self.front_ratio = float(front_ratio)
        self.side_ratio = float(side_ratio)
        self.min_visibility = float(min_visibility)
        self._step = CalibrationStep.BODY
        self._stable = 0
        self._recommended_view: str | None = None

    @property
    def step(self) -> CalibrationStep:
        return self._step

    @property
    def completed(self) -> bool:
        return self._step is CalibrationStep.COMPLETED

    def update(
        self,
        pose: PoseFrame,
        frame_width: int,
        frame_height: int,
    ) -> CalibrationState:
        points = (
            {landmark.id: landmark for landmark in pose.landmarks}
            if pose.detected
            else {}
        )
        metrics = self._metrics(points, frame_width, frame_height)

        if self.completed:
            return self._state("completed", metrics)

        body_ok, body_hint = self._body_ok(points)
        if not body_ok:
            self._step = CalibrationStep.BODY
            self._stable = 0
            return self._state(body_hint, metrics)

        recommendation = self._recommend_view(points, metrics)
        if recommendation is not None:
            self._recommended_view = recommendation

        hint_code = "hold_still"

        if self._step is CalibrationStep.BODY:
            if self._advance():
                self._step = CalibrationStep.DISTANCE
                self._stable = 0
            hint_code = "hold_still"

        if self._step is CalibrationStep.DISTANCE:
            span = metrics.get("body_span")
            if span is not None and span > self.distance_max:
                self._stable = 0
                hint_code = "move_backward"
            elif span is not None and span < self.distance_min:
                self._stable = 0
                hint_code = "move_forward"
            else:
                if self._advance():
                    self._step = CalibrationStep.CENTERING
                    self._stable = 0
                hint_code = "hold_still"

        if self._step is CalibrationStep.CENTERING:
            offset = metrics.get("center_offset")
            if offset is not None and offset > self.center_tolerance:
                self._stable = 0
                hint_code = self._center_hint(points)
            else:
                if self._advance():
                    self._step = CalibrationStep.ORIENTATION
                    self._stable = 0
                hint_code = "hold_still"

        if self._step is CalibrationStep.ORIENTATION:
            if self._advance():
                self._step = CalibrationStep.COMPLETED
                self._stable = 0
                hint_code = "completed"
            else:
                hint_code = "recognizing"

        return self._state(hint_code, metrics)

    def _advance(self) -> bool:
        self._stable += 1
        if self._stable >= self.required_frames:
            self._stable = 0
            return True
        return False

    def _progress(self) -> float:
        if self._step is CalibrationStep.COMPLETED:
            return 1.0
        base = (STEP_INDEX[self._step] - 1) / TOTAL_STEPS
        within_step = self._stable / self.required_frames / TOTAL_STEPS
        return min(1.0, base + within_step)

    def _state(
        self,
        hint_code: str,
        metrics: dict[str, float | None],
    ) -> CalibrationState:
        completed = self._step is CalibrationStep.COMPLETED
        return CalibrationState(
            step=self._step,
            hint_code=hint_code,
            hint=HINT_TEXTS[hint_code],
            progress=1.0 if completed else self._progress(),
            completed=completed,
            recommended_view=self._recommended_view,
            metrics=metrics,
        )

    def _body_ok(self, points: dict[int, Any]) -> tuple[bool, str]:
        if not points:
            return False, "stand_in_frame"
        if any(
            index not in points
            or points[index].visibility < self.min_visibility
            for index in (0, *ANKLE_IDS)
        ):
            return False, "show_full_body"

        head = self._visible(points, HEAD_IDS)
        feet = self._visible(points, (27, 28, 31, 32))
        sides = self._visible(points, (11, 12, 23, 24))
        top = min(point.y for point in head)
        bottom = max(point.y for point in feet)
        if top < FRAME_MARGIN or bottom > 1.0 - FRAME_MARGIN:
            return False, "show_full_body"
        if bottom - top < MIN_BODY_SPAN:
            return False, "show_full_body"
        if sides and (
            min(point.x for point in sides) < FRAME_MARGIN
            or max(point.x for point in sides) > 1.0 - FRAME_MARGIN
        ):
            return False, "show_full_body"
        return True, "hold_still"

    def _center_hint(self, points: dict[int, Any]) -> str:
        center = self._body_center(points)
        if center is None:
            return "hold_still"
        display_x = 1.0 - center[0]
        if display_x < 0.5 - self.center_tolerance:
            return "move_right"
        if display_x > 0.5 + self.center_tolerance:
            return "move_left"
        return "hold_still"

    def _body_center(
        self,
        points: dict[int, Any],
    ) -> tuple[float, float] | None:
        for ids in (HIP_IDS, SHOULDER_IDS):
            selected = [
                points[index]
                for index in ids
                if index in points
                and points[index].visibility >= self.min_visibility
            ]
            if len(selected) == 2:
                return (
                    (selected[0].x + selected[1].x) / 2.0,
                    (selected[0].y + selected[1].y) / 2.0,
                )
        return None

    def _metrics(
        self,
        points: dict[int, Any],
        frame_width: int,
        frame_height: int,
    ) -> dict[str, float | None]:
        metrics: dict[str, float | None] = {
            "body_span": None,
            "center_offset": None,
            "shoulder_ratio": None,
            "shoulder_depth_diff": None,
        }
        width = max(1, int(frame_width))
        height = max(1, int(frame_height))

        head = self._visible(points, HEAD_IDS)
        feet = self._visible(points, (27, 28, 31, 32))
        if head and feet:
            metrics["body_span"] = max(
                0.0,
                max(point.y for point in feet) - min(point.y for point in head),
            )

        center = self._body_center(points)
        if center is not None:
            metrics["center_offset"] = abs((1.0 - center[0]) - 0.5)

        shoulders = self._visible(points, SHOULDER_IDS)
        hips = self._visible(points, HIP_IDS)
        if len(shoulders) == 2 and len(hips) == 2:
            shoulder_mid_x = (shoulders[0].x + shoulders[1].x) / 2.0
            shoulder_mid_y = (shoulders[0].y + shoulders[1].y) / 2.0
            hip_mid_x = (hips[0].x + hips[1].x) / 2.0
            hip_mid_y = (hips[0].y + hips[1].y) / 2.0
            shoulder_width = abs(shoulders[0].x - shoulders[1].x) * width
            torso_length = math.hypot(
                (hip_mid_x - shoulder_mid_x) * width,
                (hip_mid_y - shoulder_mid_y) * height,
            )
            if torso_length > 1e-6:
                metrics["shoulder_ratio"] = shoulder_width / torso_length
            metrics["shoulder_depth_diff"] = (
                shoulders[0].z - shoulders[1].z
            )

        return {
            key: (round(value, 6) if value is not None else None)
            for key, value in metrics.items()
        }

    def _recommend_view(
        self,
        points: dict[int, Any],
        metrics: dict[str, float | None],
    ) -> str | None:
        ratio = metrics.get("shoulder_ratio")
        if ratio is None:
            return None
        if ratio >= self.front_ratio:
            return "front"
        if ratio <= self.side_ratio:
            left = points[11]
            right = points[12]
            return "side_left" if left.z <= right.z else "side_right"
        return None

    def _visible(
        self,
        points: dict[int, Any],
        ids: tuple[int, ...],
    ) -> list[Any]:
        return [
            points[index]
            for index in ids
            if index in points
            and points[index].visibility >= self.min_visibility
        ]
