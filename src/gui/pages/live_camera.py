"""
Page 2: Live Camera & Detection
Expanded camera view with overlay toggles, granular eye/mouth/pose progress bars,
temporal closure timers, and live ML classifier probabilities (when trained model is active).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.fatigue_detection import DetectionState
from src.gui.widgets import VideoDisplayWidget


class LiveCameraPage(QWidget):
    start_requested = Signal()
    stop_requested = Signal()
    overlay_changed = Signal(bool, bool, bool)  # landmarks, contours, pose_axes

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Toolbar
        top_card = QFrame()
        top_card.setProperty("card", True)
        top_layout = QHBoxLayout(top_card)
        top_layout.setContentsMargins(14, 10, 14, 10)
        top_layout.setSpacing(14)

        self.chk_mesh = QCheckBox("Face Mesh & Oval")
        self.chk_mesh.setChecked(True)
        self.chk_contours = QCheckBox("Eye & Mouth Contours")
        self.chk_contours.setChecked(True)
        self.chk_pose = QCheckBox("Head Pose Vector")
        self.chk_pose.setChecked(True)

        for chk in (self.chk_mesh, self.chk_contours, self.chk_pose):
            chk.toggled.connect(self._emit_overlay)

        self.start_btn = QPushButton("▶  Start Camera")
        self.start_btn.setProperty("primaryBtn", True)
        self.start_btn.clicked.connect(self.start_requested.emit)

        self.stop_btn = QPushButton("■  Stop Camera")
        self.stop_btn.setProperty("dangerBtn", True)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)

        top_layout.addWidget(self.chk_mesh)
        top_layout.addWidget(self.chk_contours)
        top_layout.addWidget(self.chk_pose)
        top_layout.addStretch(1)
        top_layout.addWidget(self.start_btn)
        top_layout.addWidget(self.stop_btn)
        root.addWidget(top_card)

        # Main Split
        split = QHBoxLayout()
        split.setSpacing(12)

        # Video Card
        vid_card = QFrame()
        vid_card.setProperty("card", True)
        v_layout = QVBoxLayout(vid_card)
        v_layout.setContentsMargins(12, 12, 12, 12)
        self.video_widget = VideoDisplayWidget(
            "Live Camera & Detection Ready.\nClick 'Start Camera' to open webcam feed."
        )
        v_layout.addWidget(self.video_widget, 1)

        # Telemetry & Breakdown Side Panel
        side_card = QFrame()
        side_card.setProperty("card", True)
        side_card.setMinimumWidth(310)
        side_card.setMaximumWidth(380)
        s_layout = QVBoxLayout(side_card)
        s_layout.setContentsMargins(16, 14, 16, 14)
        s_layout.setSpacing(10)

        s_title = QLabel("Real-Time Feature Telemetry")
        s_title.setProperty("cardTitle", True)
        s_layout.addWidget(s_title)

        self.lbl_face = QLabel("Face Detected: No")
        self.lbl_status = QLabel("State: Stopped")
        self.lbl_status.setStyleSheet("font-weight: 700; font-size: 14px;")
        s_layout.addWidget(self.lbl_face)
        s_layout.addWidget(self.lbl_status)

        # Bars
        self.bar_ear, self.val_ear = self._add_bar(s_layout, "EAR (Eye Aspect Ratio)", 0, 45)
        self.bar_mar, self.val_mar = self._add_bar(s_layout, "MAR (Mouth Aspect Ratio)", 0, 90)
        self.bar_perclos, self.val_perclos = self._add_bar(s_layout, "PERCLOS (% Eye Closure)", 0, 100)

        # Pose grid
        pose_grid = QGridLayout()
        pose_grid.setSpacing(6)
        self.lbl_yaw = QLabel("Yaw: 0.0°")
        self.lbl_pitch = QLabel("Pitch: 0.0°")
        self.lbl_roll = QLabel("Roll: 0.0°")
        self.lbl_fps = QLabel("FPS: 0.0")
        pose_grid.addWidget(self.lbl_yaw, 0, 0)
        pose_grid.addWidget(self.lbl_pitch, 0, 1)
        pose_grid.addWidget(self.lbl_roll, 1, 0)
        pose_grid.addWidget(self.lbl_fps, 1, 1)
        s_layout.addLayout(pose_grid)

        # Temporal Streaks
        streak_lbl = QLabel("Temporal Detection Timers")
        streak_lbl.setProperty("cardTitle", True)
        s_layout.addWidget(streak_lbl)

        self.lbl_closed_streak = QLabel("Eye Closure Duration: 0.00 s")
        self.lbl_yawn_streak = QLabel("Yawn Duration: 0.00 s")
        self.lbl_dist_streak = QLabel("Distraction Duration: 0.00 s")
        self.lbl_blinks = QLabel("Blinks: 0  |  Prolonged Closures: 0")
        s_layout.addWidget(self.lbl_closed_streak)
        s_layout.addWidget(self.lbl_yawn_streak)
        s_layout.addWidget(self.lbl_dist_streak)
        s_layout.addWidget(self.lbl_blinks)

        # ML Status Box
        ml_title = QLabel("ML Classifier Status")
        ml_title.setProperty("cardTitle", True)
        s_layout.addWidget(ml_title)
        self.lbl_ml_mode = QLabel("Mode: Rule-Based Baseline")
        self.lbl_ml_mode.setWordWrap(True)
        self.lbl_ml_probs = QLabel("No trained ML model active.")
        self.lbl_ml_probs.setProperty("muted", True)
        self.lbl_ml_probs.setWordWrap(True)
        s_layout.addWidget(self.lbl_ml_mode)
        s_layout.addWidget(self.lbl_ml_probs)

        s_layout.addStretch(1)

        split.addWidget(vid_card, 3)
        split.addWidget(side_card, 1)
        root.addLayout(split, 1)

    def _add_bar(self, parent_layout: QVBoxLayout, label: str, min_v: int, max_v: int):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setProperty("muted", True)
        val = QLabel("0.000")
        val.setStyleSheet("font-weight: 700;")
        row.addWidget(lbl)
        row.addStretch(1)
        row.addWidget(val)
        bar = QProgressBar()
        bar.setRange(min_v, max_v)
        bar.setValue(0)
        bar.setTextVisible(False)
        parent_layout.addLayout(row)
        parent_layout.addWidget(bar)
        return bar, val

    def _emit_overlay(self) -> None:
        self.overlay_changed.emit(
            self.chk_mesh.isChecked(),
            self.chk_contours.isChecked(),
            self.chk_pose.isChecked(),
        )

    def sync_overlay_checks(self, mesh: bool, contours: bool, pose: bool) -> None:
        for chk, val in ((self.chk_mesh, mesh), (self.chk_contours, contours), (self.chk_pose, pose)):
            chk.blockSignals(True)
            chk.setChecked(val)
            chk.blockSignals(False)

    def set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        if not running:
            self.lbl_status.setText("State: Stopped")

    def update_state(self, state: DetectionState) -> None:
        self.lbl_face.setText(f"Face Detected: {'Yes' if state.face_detected else 'No'}")
        self.lbl_status.setText(f"State: {state.status} ({state.severity})")

        self.bar_ear.setValue(int(min(max(state.ear * 100.0, 0), 45)))
        self.val_ear.setText(f"{state.ear:.3f}")

        self.bar_mar.setValue(int(min(max(state.mar * 100.0, 0), 90)))
        self.val_mar.setText(f"{state.mar:.3f}")

        self.bar_perclos.setValue(int(min(max(state.perclos * 100.0, 0), 100)))
        self.val_perclos.setText(f"{state.perclos * 100:.1f}%")

        self.lbl_yaw.setText(f"Yaw: {state.yaw:+.1f}°")
        self.lbl_pitch.setText(f"Pitch: {state.pitch:+.1f}°")
        self.lbl_roll.setText(f"Roll: {state.roll:+.1f}°")
        self.lbl_fps.setText(f"FPS: {state.fps:.1f}")

        self.lbl_closed_streak.setText(f"Eye Closure Duration: {state.closed_streak_sec:.2f} s")
        self.lbl_yawn_streak.setText(f"Yawn Duration: {state.yawn_streak_sec:.2f} s")
        self.lbl_dist_streak.setText(f"Distraction Duration: {state.distraction_streak_sec:.2f} s")
        self.lbl_blinks.setText(
            f"Blinks: {state.blink_count} ({state.blinks_per_min:.0f}/min)  |  Prolonged: {state.prolonged_closure_count}"
        )

        self.lbl_ml_mode.setText(f"Mode: {state.detection_mode}")
        if state.ml_probabilities:
            parts = [f"{k}: {v * 100:.1f}%" for k, v in state.ml_probabilities.items()]
            self.lbl_ml_probs.setText("  |  ".join(parts))
        else:
            self.lbl_ml_probs.setText("Rule-based temporal baseline active (or warming up window).")
