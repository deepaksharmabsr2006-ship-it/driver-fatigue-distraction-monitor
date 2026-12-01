"""
Reusable PySide6 UI components for the Driver Safety Monitor desktop application.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout


class MetricCard(QFrame):
    """Clean KPI card displaying a real-time detection metric."""

    def __init__(self, title: str, initial_value: str = "--", subtitle: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(92)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_lbl = QLabel(title)
        self.title_lbl.setProperty("muted", True)

        self.value_lbl = QLabel(initial_value)
        self.value_lbl.setProperty("metricValue", True)

        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setProperty("muted", True)
        self.sub_lbl.setVisible(bool(subtitle))

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.value_lbl)
        layout.addWidget(self.sub_lbl)

    def set_value(self, value: str, subtitle: str | None = None, color_hex: str | None = None) -> None:
        self.value_lbl.setText(value)
        if color_hex:
            self.value_lbl.setStyleSheet(f"color: {color_hex}; font-size: 22px; font-weight: 700; background: transparent;")
        else:
            self.value_lbl.setStyleSheet("")
        if subtitle is not None:
            self.sub_lbl.setText(subtitle)
            self.sub_lbl.setVisible(bool(subtitle))


class StatusBanner(QFrame):
    """Prominent safety status banner with visual severity alert feedback."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusBanner")
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)

        self.badge_lbl = QLabel("STOPPED")
        self.badge_lbl.setAlignment(Qt.AlignCenter)
        self.badge_lbl.setMinimumWidth(120)

        text_box = QVBoxLayout()
        text_box.setSpacing(2)
        self.title_lbl = QLabel("Monitoring Stopped")
        self.title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; background: transparent;")
        self.reason_lbl = QLabel("Select a camera and click Start Monitoring to begin real-time detection.")
        self.reason_lbl.setStyleSheet("font-size: 12px; background: transparent;")
        text_box.addWidget(self.title_lbl)
        text_box.addWidget(self.reason_lbl)

        self.mode_lbl = QLabel("Engine: Rule-Based Baseline")
        self.mode_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.mode_lbl.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")

        layout.addWidget(self.badge_lbl)
        layout.addLayout(text_box, 1)
        layout.addWidget(self.mode_lbl)

        self.set_state("Stopped", "Select a camera and click Start Monitoring to begin real-time detection.", "Rule-Based Baseline")

    def set_state(self, status: str, reason: str, mode: str) -> None:
        s_low = status.lower()
        if s_low == "microsleep":
            bg, border, badge_bg, text_col = "#7F1D1D", "#EF4444", "#DC2626", "#FFFFFF"
        elif s_low == "drowsy":
            bg, border, badge_bg, text_col = "#991B1B", "#EF4444", "#DC2626", "#FFFFFF"
        elif s_low == "distracted":
            bg, border, badge_bg, text_col = "#78350F", "#F59E0B", "#D97706", "#FFFFFF"
        elif s_low == "yawning":
            bg, border, badge_bg, text_col = "#92400E", "#FBBF24", "#D97706", "#FFFFFF"
        elif s_low == "alert":
            bg, border, badge_bg, text_col = "#14532D", "#22C55E", "#16A34A", "#FFFFFF"
        elif s_low == "error":
            bg, border, badge_bg, text_col = "#7F1D1D", "#EF4444", "#B91C1C", "#FFFFFF"
        else:
            bg, border, badge_bg, text_col = "#123B66", "#2563EB", "#2563EB", "#FFFFFF"

        self.setStyleSheet(
            f"QFrame#StatusBanner {{ background-color: {bg}; border: 2px solid {border}; border-radius: 10px; }}"
        )
        self.badge_lbl.setText(status.upper())
        self.badge_lbl.setStyleSheet(
            f"background-color: {badge_bg}; color: #FFFFFF; font-weight: 800; "
            "font-size: 12px; padding: 6px 12px; border-radius: 6px;"
        )
        self.title_lbl.setText(f"Driver Status: {status}")
        self.title_lbl.setStyleSheet(f"color: {text_col}; font-size: 15px; font-weight: 700; background: transparent;")
        self.reason_lbl.setText(reason)
        self.reason_lbl.setStyleSheet("color: #E2E8F0; font-size: 12px; background: transparent;")
        self.mode_lbl.setText(f"Engine: {mode}")
        self.mode_lbl.setStyleSheet("color: #BFDBFE; font-size: 12px; font-weight: 600; background: transparent;")


class VideoDisplayWidget(QLabel):
    """Responsive widget displaying real OpenCV frames or genuine camera errors."""

    def __init__(self, placeholder: str = "Camera feed inactive.\nClick 'Start Monitoring' to open webcam.", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoDisplay")
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._last_pixmap: QPixmap | None = None
        self._placeholder = placeholder
        self.show_message(placeholder, is_error=False)

    def show_frame(self, bgr_frame: np.ndarray) -> None:
        if bgr_frame is None or bgr_frame.size == 0:
            return
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._render_scaled()

    def show_message(self, message: str, is_error: bool = False) -> None:
        self._last_pixmap = None
        self.setPixmap(QPixmap())
        self.setText(message)
        if is_error:
            self.setStyleSheet(
                "QLabel#VideoDisplay { background-color: #1B0E14; color: #FCA5A5; "
                "border: 2px solid #DC2626; border-radius: 10px; font-size: 14px; font-weight: 600; padding: 24px; }"
            )
        else:
            self.setStyleSheet("")

    def _render_scaled(self) -> None:
        if self._last_pixmap is None or self._last_pixmap.isNull():
            return
        scaled = self._last_pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._last_pixmap is not None:
            self._render_scaled()
