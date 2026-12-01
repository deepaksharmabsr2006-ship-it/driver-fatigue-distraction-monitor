"""
OpenCV webcam enumeration, capture, and clean resource management.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CameraDeviceInfo:
    index: int
    name: str
    width: int
    height: int


def _open_capture(index: int) -> cv2.VideoCapture:
    """Open VideoCapture using DirectShow on Windows first for speed/reliability, then fallback."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def enumerate_cameras(max_indices: int = 5) -> List[CameraDeviceInfo]:
    """
    Probe camera indices 0..max_indices-1 and return genuinely available webcams.
    Always releases probes immediately.
    """
    available: List[CameraDeviceInfo] = []
    prev_level = None
    try:
        prev_level = cv2.getLogLevel()
        cv2.setLogLevel(0)
    except Exception:
        pass

    try:
        for idx in range(max_indices):
            cap = _open_capture(idx)
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        h, w = frame.shape[:2]
                        available.append(
                            CameraDeviceInfo(
                                index=idx,
                                name=f"Camera {idx} ({w}x{h})",
                                width=w,
                                height=h,
                            )
                        )
            finally:
                cap.release()
    finally:
        if prev_level is not None:
            try:
                cv2.setLogLevel(prev_level)
            except Exception:
                pass
    return available


class CameraManager:
    """Manages an active OpenCV webcam stream with guaranteed release."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        self.release()
        cap = _open_capture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Unable to open webcam at index {self.camera_index}. "
                "Verify that a camera is connected, not used by another application, "
                "and Windows camera privacy permissions are enabled."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            cap.release()
            raise RuntimeError(
                f"Webcam {self.camera_index} opened but failed to deliver video frames."
            )

        self._cap = cap

    def read_frame(self, mirror: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.is_opened or self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        if mirror:
            frame = cv2.flip(frame, 1)
        return True, frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
