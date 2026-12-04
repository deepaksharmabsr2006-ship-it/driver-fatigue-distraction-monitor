"""
MediaPipe FaceLandmarker wrapper and real-time facial landmark visualization overlay.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from src.feature_extraction import (
    LEFT_EYE_IDX,
    MOUTH_RING_IDX,
    RIGHT_EYE_IDX,
    FrameFeatures,
    extract_frame_features,
)

# Face oval contour landmark indices (MediaPipe 468-point topology)
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]


class FaceDetectorLandmarker:
    """Wrapper around MediaPipe FaceLandmarker for VIDEO or IMAGE mode."""

    def __init__(
        self,
        model_path: str | Path,
        running_mode: str = "VIDEO",
        min_detection_confidence: float = 0.4,
        min_presence_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
    ) -> None:
        resolved = Path(model_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model not found at: {resolved}"
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
        mode = (
            mp_vision.RunningMode.VIDEO
            if running_mode.upper() == "VIDEO"
            else mp_vision.RunningMode.IMAGE
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mode,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._mode = mode
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "FaceDetectorLandmarker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def detect_landmarks(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Return (N, 2) pixel coordinates array of detected face landmarks, or None."""
        if bgr_frame is None or bgr_frame.size == 0:
            return None

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._mode == mp_vision.RunningMode.VIDEO:
            if timestamp_ms is None or timestamp_ms <= self._last_ts_ms:
                timestamp_ms = self._last_ts_ms + 33
            self._last_ts_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        return np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float64)

    def extract(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        return_landmarks: bool = True,
    ) -> FrameFeatures:
        """Detect landmarks and compute FrameFeatures in one call."""
        if bgr_frame is None or bgr_frame.size == 0:
            return extract_frame_features(None, 0, 0, return_landmarks=False)
        h, w = bgr_frame.shape[:2]
        pts_2d = self.detect_landmarks(bgr_frame, timestamp_ms=timestamp_ms)
        return extract_frame_features(pts_2d, w, h, return_landmarks=return_landmarks)


def draw_landmarks_overlay(
    frame: np.ndarray,
    features: FrameFeatures,
    draw_mesh_points: bool = True,
    draw_eye_mouth: bool = True,
    draw_pose_indicator: bool = True,
    status_label: str = "Alert",
) -> np.ndarray:
    """Draw real MediaPipe facial landmarks, eye/mouth contours, and pose vector on BGR frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    if not features.face_detected or features.landmarks_px is None:
        return annotated

    pts = features.landmarks_px.astype(np.int32)

    # Subtle face oval & sparse mesh points
    if draw_mesh_points:
        valid_oval = [idx for idx in FACE_OVAL_IDX if idx < len(pts)]
        if valid_oval:
            cv2.polylines(
                annotated,
                [pts[valid_oval]],
                isClosed=True,
                color=(220, 170, 60),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
        # Draw key landmark dots across face
        for idx in range(0, len(pts), 4):
            x, y = int(pts[idx][0]), int(pts[idx][1])
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(annotated, (x, y), 1, (230, 190, 90), -1, cv2.LINE_AA)

    # Eye and mouth contours
    if draw_eye_mouth:
        eye_color = (0, 255, 255) if status_label == "Alert" else (0, 140, 255)
        if status_label in ("Drowsy", "Microsleep"):
            eye_color = (60, 60, 255)

        for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
            cv2.polylines(
                annotated,
                [pts[eye_idx]],
                isClosed=True,
                color=eye_color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            for p_idx in eye_idx:
                cv2.circle(annotated, tuple(pts[p_idx]), 2, (255, 255, 255), -1)

        cv2.polylines(
            annotated,
            [pts[MOUTH_RING_IDX]],
            isClosed=True,
            color=(0, 215, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    # Nose tip & directional head-pose gaze indicator
    if draw_pose_indicator and len(pts) > 1:
        nose = (int(pts[1][0]), int(pts[1][1]))
        cv2.circle(annotated, nose, 4, (50, 230, 80), -1, cv2.LINE_AA)
        dx = int(np.clip(features.yaw * 2.2, -90, 90))
        dy = int(np.clip(features.pitch * 2.2, -90, 90))
        end_pt = (
            int(np.clip(nose[0] + dx, 0, w - 1)),
            int(np.clip(nose[1] + dy, 0, h - 1)),
        )
        cv2.arrowedLine(
            annotated,
            nose,
            end_pt,
            (255, 160, 40),
            2,
            tipLength=0.25,
            line_type=cv2.LINE_AA,
        )

    return annotated
