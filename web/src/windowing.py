"""
FPS-invariant sliding time-window temporal feature aggregation.

Aggregates a sequence of per-frame facial features (over a 3-5 second window)
into a fixed-length feature vector suitable for SVM / Random Forest classification.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.features import (
    DEFAULT_EAR_THRESHOLD,
    DEFAULT_MAR_THRESHOLD,
    DEFAULT_PITCH_DOWN_THRESHOLD,
    DEFAULT_YAW_THRESHOLD,
    FrameFeatures,
)

WINDOW_FEATURE_NAMES: list[str] = [
    "face_detected_ratio",
    "ear_mean",
    "ear_std",
    "ear_min",
    "ear_p10",
    "ear_p50",
    "ear_p90",
    "ear_diff_mean",
    "ear_diff_max",
    "mar_mean",
    "mar_std",
    "mar_max",
    "mar_p90",
    "pitch_mean",
    "pitch_std",
    "pitch_min",
    "pitch_max",
    "pitch_p90",
    "yaw_mean",
    "yaw_abs_mean",
    "yaw_std",
    "yaw_abs_max",
    "yaw_abs_p90",
    "roll_abs_mean",
    "roll_std",
    "nose_dx_abs_mean",
    "nose_dx_std",
    "nose_dy_mean",
    "nose_dy_std",
    "perclos",
    "max_closed_streak_ratio",
    "blink_rate_per_sec",
    "yawn_ratio",
    "head_drop_ratio",
    "gaze_away_ratio",
    "phone_gaze_ratio",
    "mar_minus_ear_mean",
]


def _longest_true_streak(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for val in mask:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def aggregate_window(
    frames: Sequence[FrameFeatures],
    window_duration_sec: float = 3.5,
    ear_thresh: float = DEFAULT_EAR_THRESHOLD,
    mar_thresh: float = DEFAULT_MAR_THRESHOLD,
    pitch_down_thresh: float = DEFAULT_PITCH_DOWN_THRESHOLD,
    yaw_thresh: float = DEFAULT_YAW_THRESHOLD,
) -> np.ndarray:
    """
    Aggregate a sequence of FrameFeatures into a 37-dimensional temporal vector.
    All temporal metrics are normalized by valid frame count or window duration
    so features remain invariant across camera FPS (10-60 FPS).
    """
    n_total = len(frames)
    if n_total == 0:
        return np.zeros(len(WINDOW_FEATURE_NAMES), dtype=np.float32)

    valid = [f for f in frames if f.face_detected]
    face_detected_ratio = float(len(valid)) / float(n_total)

    if len(valid) == 0:
        vec = np.zeros(len(WINDOW_FEATURE_NAMES), dtype=np.float32)
        vec[0] = 0.0
        return vec

    ear = np.array([f.ear_mean for f in valid], dtype=np.float64)
    ear_diff = np.array([f.ear_diff for f in valid], dtype=np.float64)
    mar = np.array([f.mar for f in valid], dtype=np.float64)
    pitch = np.array([f.pitch for f in valid], dtype=np.float64)
    yaw = np.array([f.yaw for f in valid], dtype=np.float64)
    yaw_abs = np.abs(yaw)
    roll = np.array([f.roll for f in valid], dtype=np.float64)
    nose_dx = np.array([f.nose_dx for f in valid], dtype=np.float64)
    nose_dy = np.array([f.nose_dy for f in valid], dtype=np.float64)

    closed_mask = ear < ear_thresh
    perclos = float(np.mean(closed_mask))
    max_closed_streak_ratio = float(_longest_true_streak(closed_mask)) / float(len(valid))

    # Count rising edges into eye-closure (blinks)
    blinks = 0
    for i in range(1, len(closed_mask)):
        if closed_mask[i] and not closed_mask[i - 1]:
            blinks += 1
    dur = max(float(window_duration_sec), 0.5)
    blink_rate_per_sec = float(blinks) / dur

    yawn_ratio = float(np.mean(mar > mar_thresh))
    head_drop_ratio = float(np.mean(pitch > pitch_down_thresh))
    gaze_away_ratio = float(np.mean(yaw_abs > yaw_thresh))
    phone_gaze_ratio = float(
        np.mean(((pitch > 10.0) & (yaw_abs > 10.0)) | (yaw_abs > 25.0))
    )
    mar_minus_ear_mean = float(np.mean(mar - ear))

    features = np.array(
        [
            face_detected_ratio,
            float(np.mean(ear)),
            float(np.std(ear)),
            float(np.min(ear)),
            float(np.percentile(ear, 10)),
            float(np.percentile(ear, 50)),
            float(np.percentile(ear, 90)),
            float(np.mean(ear_diff)),
            float(np.max(ear_diff)),
            float(np.mean(mar)),
            float(np.std(mar)),
            float(np.max(mar)),
            float(np.percentile(mar, 90)),
            float(np.mean(pitch)),
            float(np.std(pitch)),
            float(np.min(pitch)),
            float(np.max(pitch)),
            float(np.percentile(pitch, 90)),
            float(np.mean(yaw)),
            float(np.mean(yaw_abs)),
            float(np.std(yaw)),
            float(np.max(yaw_abs)),
            float(np.percentile(yaw_abs, 90)),
            float(np.mean(np.abs(roll))),
            float(np.std(roll)),
            float(np.mean(np.abs(nose_dx))),
            float(np.std(nose_dx)),
            float(np.mean(nose_dy)),
            float(np.std(nose_dy)),
            perclos,
            max_closed_streak_ratio,
            blink_rate_per_sec,
            yawn_ratio,
            head_drop_ratio,
            gaze_away_ratio,
            phone_gaze_ratio,
            mar_minus_ear_mean,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
