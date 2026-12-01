"""
Facial landmark geometric feature extraction:
- Eye Aspect Ratio (EAR) for left, right, mean, asymmetry
- Mouth Aspect Ratio (MAR) for yawning detection
- 3D Head Pose Angles (pitch, yaw, roll in degrees) via OpenCV solvePnP
- Scale-invariant inter-ocular normalized nose offsets
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# Standard MediaPipe FaceMesh 478-landmark indices
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Mouth landmarks: inner vertical pairs + outer horizontal corners
MOUTH_OUTER_LEFT = 61
MOUTH_OUTER_RIGHT = 291
MOUTH_VERT_PAIRS = [(82, 87), (13, 14), (312, 317)]
MOUTH_RING_IDX = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

# 6-point canonical 3D face model (mm, OpenCV camera coordinates: +X right, +Y down, +Z forward)
PNP_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
MODEL_3D_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip (1)
        [0.0, 63.6, -12.5],       # Chin (152)
        [-43.3, -32.7, -26.0],    # Right eye outer corner (33)
        [43.3, -32.7, -26.0],     # Left eye outer corner (263)
        [-28.9, 28.9, -24.1],     # Right mouth corner (61)
        [28.9, 28.9, -24.1],      # Left mouth corner (291)
    ],
    dtype=np.float64,
)

# Default baseline thresholds
DEFAULT_EAR_THRESHOLD = 0.21
DEFAULT_MAR_THRESHOLD = 0.48
DEFAULT_PITCH_DOWN_THRESHOLD = 15.0
DEFAULT_YAW_THRESHOLD = 22.0


@dataclass
class FrameFeatures:
    face_detected: bool
    ear_left: float
    ear_right: float
    ear_mean: float
    ear_diff: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    nose_dx: float
    nose_dy: float
    landmarks_px: Optional[np.ndarray] = None  # shape (478, 2)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                float(self.face_detected),
                self.ear_left,
                self.ear_right,
                self.ear_mean,
                self.ear_diff,
                self.mar,
                self.pitch,
                self.yaw,
                self.roll,
                self.nose_dx,
                self.nose_dy,
            ],
            dtype=np.float32,
        )


def euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def compute_ear(pts_2d: np.ndarray, eye_indices: list[int]) -> float:
    """Compute Soukupova & Cech (2016) Eye Aspect Ratio from 6 landmarks."""
    p1, p2, p3, p4, p5, p6 = [pts_2d[i] for i in eye_indices]
    v1 = euclidean(p2, p6)
    v2 = euclidean(p3, p5)
    h = euclidean(p1, p4)
    if h < 1e-6:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def compute_mar(pts_2d: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio using 3 vertical inner-lip pairs over mouth width."""
    width = euclidean(pts_2d[MOUTH_OUTER_LEFT], pts_2d[MOUTH_OUTER_RIGHT])
    if width < 1e-6:
        return 0.0
    vert_sum = sum(euclidean(pts_2d[top], pts_2d[bot]) for top, bot in MOUTH_VERT_PAIRS)
    return vert_sum / (len(MOUTH_VERT_PAIRS) * width)


def compute_head_pose(
    pts_2d: np.ndarray, frame_w: int, frame_h: int
) -> tuple[float, float, float]:
    """
    Estimate head pose (pitch, yaw, roll) in degrees via OpenCV solvePnP.
    Returns (pitch, yaw, roll) normalized to [-90, 90].
    """
    image_points = np.array([pts_2d[idx] for idx in PNP_LANDMARK_IDS], dtype=np.float64)
    focal_length = float(max(frame_w, frame_h))
    center = (frame_w / 2.0, frame_h / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        MODEL_3D_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])

    for val_name, val in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
        if val > 90.0:
            val -= 180.0
        elif val < -90.0:
            val += 180.0
        if val_name == "pitch":
            pitch = val
        elif val_name == "yaw":
            yaw = val
        else:
            roll = val

    return pitch, yaw, roll


def extract_frame_features(
    pts_2d: Optional[np.ndarray],
    frame_w: int,
    frame_h: int,
    return_landmarks: bool = True,
) -> FrameFeatures:
    """Compute geometric facial metrics from 2D pixel landmarks."""
    if pts_2d is None or len(pts_2d) < 468:
        return FrameFeatures(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None)

    ear_right = compute_ear(pts_2d, RIGHT_EYE_IDX)
    ear_left = compute_ear(pts_2d, LEFT_EYE_IDX)
    ear_mean = 0.5 * (ear_left + ear_right)
    ear_diff = abs(ear_left - ear_right)
    mar = compute_mar(pts_2d)
    pitch, yaw, roll = compute_head_pose(pts_2d, frame_w, frame_h)

    eye_left_outer = pts_2d[263]
    eye_right_outer = pts_2d[33]
    inter_ocular = max(euclidean(eye_left_outer, eye_right_outer), 1e-6)
    eye_mid = 0.5 * (eye_left_outer + eye_right_outer)
    nose_tip = pts_2d[1]
    nose_dx = float((nose_tip[0] - eye_mid[0]) / inter_ocular)
    nose_dy = float((nose_tip[1] - eye_mid[1]) / inter_ocular)

    return FrameFeatures(
        face_detected=True,
        ear_left=float(ear_left),
        ear_right=float(ear_right),
        ear_mean=float(ear_mean),
        ear_diff=float(ear_diff),
        mar=float(mar),
        pitch=float(pitch),
        yaw=float(yaw),
        roll=float(roll),
        nose_dx=nose_dx,
        nose_dy=nose_dy,
        landmarks_px=pts_2d if return_landmarks else None,
    )
