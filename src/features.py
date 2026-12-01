"""
Compatibility layer re-exporting geometric feature extraction and MediaPipe FaceLandmarker.
"""

from __future__ import annotations

from src.face_detection import FaceDetectorLandmarker as FacialFeatureExtractor
from src.feature_extraction import (
    DEFAULT_EAR_THRESHOLD,
    DEFAULT_MAR_THRESHOLD,
    DEFAULT_PITCH_DOWN_THRESHOLD,
    DEFAULT_YAW_THRESHOLD,
    LEFT_EYE_IDX,
    MOUTH_OUTER_LEFT,
    MOUTH_OUTER_RIGHT,
    MOUTH_RING_IDX,
    MOUTH_VERT_PAIRS,
    PNP_LANDMARK_IDS,
    RIGHT_EYE_IDX,
    FrameFeatures,
    compute_ear,
    compute_head_pose,
    compute_mar,
)

__all__ = [
    "DEFAULT_EAR_THRESHOLD",
    "DEFAULT_MAR_THRESHOLD",
    "DEFAULT_PITCH_DOWN_THRESHOLD",
    "DEFAULT_YAW_THRESHOLD",
    "LEFT_EYE_IDX",
    "RIGHT_EYE_IDX",
    "MOUTH_OUTER_LEFT",
    "MOUTH_OUTER_RIGHT",
    "MOUTH_VERT_PAIRS",
    "MOUTH_RING_IDX",
    "PNP_LANDMARK_IDS",
    "FrameFeatures",
    "compute_ear",
    "compute_mar",
    "compute_head_pose",
    "FacialFeatureExtractor",
]
