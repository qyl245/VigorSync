"""Offline plank analysis built from recorded pose landmarks."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any


MIN_VISIBILITY = 0.5
JOINT_IDS = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

# Thresholds mirror the realtime detector in services/live-engine form_rules.
SHOULDER_ELBOW_RATIO = 0.18
ELBOW_MIN_DEG = 80.0
ELBOW_MAX_DEG = 100.0
HEAD_LIFTED_DEG = 15.0
HEAD_DROPPED_DEG = -20.0
HIP_SAG_RATIO = 0.065
HIP_PIKE_RATIO = -0.08
BODY_LINE_BREAK_RATIO = 0.08

RULE_FRAME_FRACTION = 0.30
BODY_LINE_FRAME_FRACTION = 0.50
MIN_VALID_FRAME_RATIO = 0.30
LIMITED_FRAME_RATIO = 0.60

# Hold-window detection mirrors the realtime detector in
# services/live-engine angle.plank_posture_valid so that pre-hold and post-hold
# frames (standing, walking away, resting) are excluded from issue aggregation.
PLANK_MAX_BODY_ANGLE_DEG = 40.0
PLANK_MIN_ELBOW_DEG = 60.0
PLANK_MAX_ELBOW_DEG = 130.0
PLANK_FALLBACK_BODY_ANGLE_DEG = 50.0


def _visible(
    points: dict[int, dict[str, Any]],
    name: str,
) -> dict[str, Any] | None:
    point = points.get(JOINT_IDS[name])
    if point is None:
        return None
    if float(point.get("visibility") or 0.0) < MIN_VISIBILITY:
        return None
    return point


def _average_point(
    points: dict[int, dict[str, Any]],
    first: str,
    second: str,
) -> tuple[float, float, float] | None:
    left = _visible(points, first)
    right = _visible(points, second)
    if left is None or right is None:
        return None
    return (
        (float(left["x"]) + float(right["x"])) / 2.0,
        (float(left["y"]) + float(right["y"])) / 2.0,
        min(
            float(left.get("visibility") or 0.0),
            float(right.get("visibility") or 0.0),
        ),
    )


def _angle_deg(
    first: dict[str, Any],
    center: dict[str, Any],
    last: dict[str, Any],
    width: int,
    height: int,
) -> float | None:
    ax = (float(first["x"]) - float(center["x"])) * width
    ay = (float(first["y"]) - float(center["y"])) * height
    bx = (float(last["x"]) - float(center["x"])) * width
    by = (float(last["y"]) - float(center["y"])) * height
    denominator = math.hypot(ax, ay) * math.hypot(bx, by)
    if denominator < 1e-8:
        return None
    cosine = (ax * bx + ay * by) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _head_signed(
    points: dict[int, dict[str, Any]],
    side: str,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    shoulder = _visible(points, f"{side}_shoulder")
    hip = _visible(points, f"{side}_hip")
    if shoulder is None or hip is None:
        return None
    ear = None
    for name in (
        f"{side}_ear",
        "left_ear" if side == "right" else "right_ear",
    ):
        candidate = _visible(points, name)
        if candidate is not None:
            ear = candidate
            break
    if ear is None:
        return None
    torso_x = (float(shoulder["x"]) - float(hip["x"])) * width
    torso_y = (float(shoulder["y"]) - float(hip["y"])) * height
    neck_x = (float(ear["x"]) - float(shoulder["x"])) * width
    neck_y = (float(ear["y"]) - float(shoulder["y"])) * height
    if (torso_x == 0.0 and torso_y == 0.0) or (
        neck_x == 0.0 and neck_y == 0.0
    ):
        return None
    signed = math.degrees(
        math.atan2(
            torso_x * neck_y - torso_y * neck_x,
            torso_x * neck_x + torso_y * neck_y,
        )
    )
    if torso_x > 0.0:
        signed = -signed
    confidence = min(
        float(shoulder.get("visibility") or 0.0),
        float(hip.get("visibility") or 0.0),
        float(ear.get("visibility") or 0.0),
    )
    return signed, confidence


def _body_line_ratio(
    points: dict[int, dict[str, Any]],
    width: int,
    height: int,
) -> tuple[float, float] | None:
    shoulder = _average_point(points, "left_shoulder", "right_shoulder")
    hip = _average_point(points, "left_hip", "right_hip")
    ankle = _average_point(points, "left_ankle", "right_ankle")
    if shoulder is None or hip is None or ankle is None:
        return None
    body_x = (ankle[0] - shoulder[0]) * width
    body_y = (ankle[1] - shoulder[1]) * height
    body_length = math.hypot(body_x, body_y)
    if body_length < max(1, height) * 0.15:
        return None
    span = body_x * body_x + body_y * body_y
    hip_dx = (hip[0] - shoulder[0]) * width
    hip_dy = (hip[1] - shoulder[1]) * height
    projection = (hip_dx * body_x + hip_dy * body_y) / span
    if not 0.12 <= projection <= 0.88:
        return None
    expected_y = shoulder[1] + projection * (ankle[1] - shoulder[1])
    vertical_ratio = (hip[1] - expected_y) * height / body_length
    confidence = min(shoulder[2], hip[2], ankle[2])
    return vertical_ratio, confidence


def _points_from_record(
    record: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    points: dict[int, dict[str, Any]] = {}
    for landmark in record.get("landmarks") or []:
        try:
            index = int(landmark["id"])
        except (KeyError, TypeError, ValueError):
            continue
        points[index] = landmark
    return points


def _orientation_deg(
    points: dict[int, dict[str, Any]],
    first: str,
    second: str,
    width: int,
    height: int,
) -> float | None:
    first_point = _visible(points, first)
    second_point = _visible(points, second)
    if first_point is None or second_point is None:
        return None
    horizontal = (
        abs(float(first_point["x"]) - float(second_point["x"]))
        * max(1, width)
    )
    vertical = (
        abs(float(first_point["y"]) - float(second_point["y"]))
        * max(1, height)
    )
    return math.degrees(math.atan2(vertical, max(horizontal, 1e-6)))


def _plank_hold_flags(
    points: dict[int, dict[str, Any]],
    side: str,
    width: int,
    height: int,
) -> tuple[bool, bool]:
    """Return (strict_hold, loose_hold) for one frame.

    ``strict_hold`` mirrors the realtime stance check (body roughly horizontal
    plus a forearm support around 90 degrees).  ``loose_hold`` only requires a
    horizontal body line and is used to locate the window when no frame passes
    the strict check (for example an arm-angle fault during the whole hold).
    """
    other = "right" if side == "left" else "left"
    strict = False
    loose = False
    for candidate in (side, other):
        body_angle = _orientation_deg(
            points,
            f"{candidate}_shoulder",
            f"{candidate}_ankle",
            width,
            height,
        )
        if body_angle is not None:
            if body_angle <= PLANK_FALLBACK_BODY_ANGLE_DEG:
                loose = True
                shoulder = _visible(points, f"{candidate}_shoulder")
                elbow = _visible(points, f"{candidate}_elbow")
                wrist = _visible(points, f"{candidate}_wrist")
                if (
                    body_angle <= PLANK_MAX_BODY_ANGLE_DEG
                    and shoulder is not None
                    and elbow is not None
                    and wrist is not None
                ):
                    elbow_angle = _angle_deg(
                        shoulder,
                        elbow,
                        wrist,
                        width,
                        height,
                    )
                    if elbow_angle is not None and (
                        PLANK_MIN_ELBOW_DEG
                        <= elbow_angle
                        <= PLANK_MAX_ELBOW_DEG
                    ):
                        strict = True
            continue
        knee_angle = _orientation_deg(
            points,
            f"{candidate}_shoulder",
            f"{candidate}_knee",
            width,
            height,
        )
        if knee_angle is not None:
            loose = loose or knee_angle <= PLANK_FALLBACK_BODY_ANGLE_DEG
            continue
        hip_angle = _orientation_deg(
            points,
            f"{candidate}_shoulder",
            f"{candidate}_hip",
            width,
            height,
        )
        if hip_angle is not None:
            loose = loose or hip_angle <= PLANK_FALLBACK_BODY_ANGLE_DEG
    return strict, loose


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _frame_time_ms(record: dict[str, Any]) -> int:
    try:
        return max(0, int(record.get("t_ms") or 0))
    except (TypeError, ValueError):
        return 0


def _detect_hold_window(
    path: Path,
    side: str,
) -> tuple[int, int] | None:
    """Locate the first and last plank-hold frame in the recording."""
    strict_first: int | None = None
    strict_last: int | None = None
    loose_first: int | None = None
    loose_last: int | None = None
    for record in _iter_records(path):
        try:
            width = int(record.get("width") or 0)
            height = int(record.get("height") or 0)
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        strict, loose = _plank_hold_flags(
            _points_from_record(record),
            side,
            width,
            height,
        )
        if not (strict or loose):
            continue
        t_ms = _frame_time_ms(record)
        if loose:
            loose_first = t_ms if loose_first is None else min(loose_first, t_ms)
            loose_last = t_ms if loose_last is None else max(loose_last, t_ms)
        if strict:
            strict_first = (
                t_ms if strict_first is None else min(strict_first, t_ms)
            )
            strict_last = (
                t_ms if strict_last is None else max(strict_last, t_ms)
            )
    if strict_first is not None and strict_last is not None:
        return strict_first, strict_last
    if loose_first is not None and loose_last is not None:
        return loose_first, loose_last
    return None


def _evaluate_frame(
    points: dict[int, dict[str, Any]],
    side: str,
    width: int,
    height: int,
) -> dict[str, dict[str, Any]]:
    evaluated: dict[str, dict[str, Any]] = {}
    shoulder = _visible(points, f"{side}_shoulder")
    elbow = _visible(points, f"{side}_elbow")
    wrist = _visible(points, f"{side}_wrist")
    if shoulder is not None and elbow is not None and wrist is not None:
        arm_confidence = min(
            float(shoulder.get("visibility") or 0.0),
            float(elbow.get("visibility") or 0.0),
            float(wrist.get("visibility") or 0.0),
        )
        upper_length = math.hypot(
            (float(shoulder["x"]) - float(elbow["x"])) * width,
            (float(shoulder["y"]) - float(elbow["y"])) * height,
        )
        if upper_length > 1e-6:
            horizontal_ratio = (
                abs(float(shoulder["x"]) - float(elbow["x"]))
                * width
                / upper_length
            )
            evaluated["plank_shoulder_elbow_misalign"] = {
                "violated": horizontal_ratio > SHOULDER_ELBOW_RATIO,
                "confidence": arm_confidence,
            }
        angle = _angle_deg(shoulder, elbow, wrist, width, height)
        if angle is not None:
            evaluated["plank_elbow_angle_off"] = {
                "violated": not ELBOW_MIN_DEG <= angle <= ELBOW_MAX_DEG,
                "confidence": arm_confidence,
            }

    head = _head_signed(points, side, width, height)
    if head is not None:
        signed, head_confidence = head
        evaluated["plank_head_lifted"] = {
            "violated": signed > HEAD_LIFTED_DEG,
            "confidence": head_confidence,
        }
        evaluated["plank_head_dropped"] = {
            "violated": signed < HEAD_DROPPED_DEG,
            "confidence": head_confidence,
        }

    body_line = _body_line_ratio(points, width, height)
    if body_line is not None:
        vertical_ratio, body_confidence = body_line
        evaluated["plank_hip_sag"] = {
            "violated": vertical_ratio > HIP_SAG_RATIO,
            "confidence": body_confidence,
        }
        evaluated["plank_hip_pike"] = {
            "violated": vertical_ratio < HIP_PIKE_RATIO,
            "confidence": body_confidence,
        }
        evaluated["plank_body_line_break"] = {
            "violated": abs(vertical_ratio) > BODY_LINE_BREAK_RATIO,
            "confidence": body_confidence,
        }

    return evaluated


def _load_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _numeric(summary: dict[str, Any], key: str) -> float | None:
    value = summary.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _load_catalog(project_root: Path | None) -> dict[str, dict[str, Any]]:
    if project_root is None:
        return {}
    path = Path(project_root) / "configs" / "issues" / "plank.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        str(item["code"]): item
        for item in payload.get("issues") or []
        if item.get("code")
    }


def analyze_plank(
    landmarks_path: Path,
    summary_path: Path | None = None,
    *,
    view: str = "side_left",
    target_seconds: int | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    summary = _load_summary(summary_path)
    if view not in {"side_left", "side_right"}:
        view = str(summary.get("view") or "side_left")
    side = "left" if view == "side_left" else "right"
    catalog = _load_catalog(project_root)
    hold_window = _detect_hold_window(landmarks_path, side)

    total_frames = 0
    valid_frames = 0
    confidence_sum = 0.0
    confidence_count = 0
    stats: dict[str, dict[str, Any]] = {}

    with landmarks_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                t_ms = max(0, int(record.get("t_ms") or 0))
            except (TypeError, ValueError):
                t_ms = 0
            width = int(record.get("width") or 0)
            height = int(record.get("height") or 0)
            if width <= 0 or height <= 0:
                continue
            if hold_window is None or not (
                hold_window[0] <= t_ms <= hold_window[1]
            ):
                continue
            total_frames += 1
            points = _points_from_record(record)
            evaluated = _evaluate_frame(points, side, width, height)
            if not evaluated:
                continue
            frame_confidence = float(record.get("pose_confidence") or 0.0)
            if frame_confidence <= 0.0:
                frame_confidence = min(
                    item["confidence"] for item in evaluated.values()
                )
            valid_frames += 1
            confidence_sum += frame_confidence
            confidence_count += 1
            for code, outcome in evaluated.items():
                stat = stats.setdefault(
                    code,
                    {
                        "frames": 0,
                        "hits": 0,
                        "times": [],
                        "confidences": [],
                    },
                )
                stat["frames"] += 1
                if outcome["violated"]:
                    stat["hits"] += 1
                    stat["times"].append(t_ms)
                    stat["confidences"].append(outcome["confidence"])

    if hold_window is None:
        duration_s = 0.0
    else:
        duration_s = _numeric(summary, "duration_s")
        if duration_s is None:
            duration_s = (hold_window[1] - hold_window[0]) / 1000.0
    valid_ratio = valid_frames / total_frames if total_frames else 0.0

    if (
        total_frames == 0
        or valid_frames == 0
        or valid_ratio < MIN_VALID_FRAME_RATIO
    ):
        quality = "insufficient"
    elif valid_ratio < LIMITED_FRAME_RATIO:
        quality = "limited"
    else:
        quality = "pass"

    issues: list[dict[str, Any]] = []
    if quality != "insufficient":
        candidates: list[tuple[str, dict[str, Any], float]] = []
        for code, stat in stats.items():
            if stat["frames"] == 0 or not stat["times"]:
                continue
            fraction = stat["hits"] / stat["frames"]
            threshold = (
                BODY_LINE_FRAME_FRACTION
                if code == "plank_body_line_break"
                else RULE_FRAME_FRACTION
            )
            if fraction < threshold:
                continue
            candidates.append((code, stat, fraction))

        codes = {code for code, _, _ in candidates}
        if "plank_hip_sag" in codes or "plank_hip_pike" in codes:
            candidates = [
                item for item in candidates if item[0] != "plank_body_line_break"
            ]

        for code, stat, fraction in candidates:
            meta = catalog.get(code) or {}
            title = str(meta.get("title") or code)
            times = stat["times"]
            anchor_s = round(min(times) / 1000.0, 3)
            end_s = round(max(times) / 1000.0, 3)
            confidences = stat["confidences"]
            confidence = (
                sum(confidences) / len(confidences)
                if confidences
                else 0.0
            )
            issues.append(
                {
                    "issue_code": code,
                    "title": title,
                    "detail": (
                        f"{title}：异常时间约占 "
                        f"{fraction * 100:.0f}%。"
                    ),
                    "cue": str(meta.get("short_cue") or ""),
                    "severity": str(meta.get("default_severity") or "medium"),
                    "confidence": round(
                        max(0.0, min(1.0, confidence)),
                        6,
                    ),
                    "anchor_s": anchor_s,
                    "evidence_interval_s": [anchor_s, end_s],
                    "suppressed": False,
                }
            )
        issues.sort(key=lambda item: item["anchor_s"])

    severity_counts = {"high": 0, "medium": 0, "low": 0}
    for issue in issues:
        severity = issue["severity"]
        if severity in severity_counts:
            severity_counts[severity] += 1

    mean_confidence = (
        confidence_sum / confidence_count
        if confidence_count
        else float(_numeric(summary, "mean_confidence") or 0.0)
    )
    mean_confidence = max(0.0, min(1.0, mean_confidence))

    hold_duration_s = round(duration_s, 3)
    target_reached = (
        None
        if target_seconds is None
        else hold_duration_s >= float(target_seconds)
    )

    return {
        "sample": {
            "status": "ok" if quality != "insufficient" else "insufficient",
            "exercise": "plank",
            "rep_count": 0,
            "rejected_rep_count": 0,
            "duration_seconds": hold_duration_s,
            "hold_duration_s": hold_duration_s,
            "valid_frame_ratio": round(valid_ratio, 6),
            "target_seconds": target_seconds,
            "target_reached": target_reached,
            "quality_status": quality,
            "active_issue_count": len(issues),
            "severity_counts": severity_counts,
        },
        "confidence": {"mean_confidence": round(mean_confidence, 6)},
        "issues": issues,
    }
