"""
Page 1: Main Monitoring Window
Displays overview controls, live camera feed, real-time telemetry (EAR, MAR, Yaw, Pitch, Roll, FPS,
Driver Status, Total Events, Session Duration), and live recorded event feed.
"""

from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.camera import CameraDeviceInfo
from src.event_logging import RecordedEvent
from src.fatigue_detection import DetectionState
from src.gui.widgets import MetricCard, StatusBanner, VideoDisplayWidget
from src.session_reporting import format_duration


class MainMonitoringPage(QWidget):
    start_requested = Signal()
    stop_requested = Signal()
    refresh_cameras_requested = Signal()
    camera_changed = Signal(int)
    test_alarm_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Control Bar (Camera selection, Start, Stop, Test Alarm)
        ctrl_card = QFrame()
        ctrl_card.setProperty("card", True)
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(14, 10, 14, 10)
        ctrl_layout.setSpacing(10)

        cam_lbl = QLabel("Camera:")
        cam_lbl.setStyleSheet("font-weight: 600;")
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(210)
        self.camera_combo.currentIndexChanged.connect(self._on_cam_changed)

        self.refresh_cam_btn = QPushButton("🔄 Refresh")
        self.refresh_cam_btn.setProperty("secondaryBtn", True)
        self.refresh_cam_btn.clicked.connect(self.refresh_cameras_requested.emit)

        self.start_btn = QPushButton("▶  Start Monitoring")
        self.start_btn.setProperty("primaryBtn", True)
        self.start_btn.clicked.connect(self.start_requested.emit)

        self.stop_btn = QPushButton("■  Stop Monitoring")
        self.stop_btn.setProperty("dangerBtn", True)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)

        self.test_alarm_btn = QPushButton("🔔 Test Alarm")
        self.test_alarm_btn.setProperty("secondaryBtn", True)
        self.test_alarm_btn.clicked.connect(self.test_alarm_requested.emit)

        ctrl_layout.addWidget(cam_lbl)
        ctrl_layout.addWidget(self.camera_combo)
        ctrl_layout.addWidget(self.refresh_cam_btn)
        ctrl_layout.addStretch(1)
        ctrl_layout.addWidget(self.test_alarm_btn)
        ctrl_layout.addWidget(self.start_btn)
        ctrl_layout.addWidget(self.stop_btn)
        root.addWidget(ctrl_card)

        # Prominent Safety Status Banner
        self.status_banner = StatusBanner()
        root.addWidget(self.status_banner)

        # Main split: Left = Live Camera Video, Right = Real-Time Telemetry + Recent Events
        body = QHBoxLayout()
        body.setSpacing(12)

        # Left Video Card
        video_card = QFrame()
        video_card.setProperty("card", True)
        video_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v_layout = QVBoxLayout(video_card)
        v_layout.setContentsMargins(12, 12, 12, 12)
        v_layout.setSpacing(8)

        vh_row = QHBoxLayout()
        v_title = QLabel("Live Webcam & Facial Landmark Feed")
        v_title.setProperty("cardTitle", True)
        self.live_fps_badge = QLabel("FPS: 0.0")
        self.live_fps_badge.setProperty("muted", True)
        vh_row.addWidget(v_title)
        vh_row.addStretch(1)
        vh_row.addWidget(self.live_fps_badge)
        v_layout.addLayout(vh_row)

        self.video_widget = VideoDisplayWidget()
        v_layout.addWidget(self.video_widget, 1)

        # Right Column: Metric Cards + Recent Events Table
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(8)

        self.card_ear = MetricCard("EAR (Eye Aspect Ratio)", "--", "Left: -- | Right: --")
        self.card_mar = MetricCard("MAR (Mouth Aspect Ratio)", "--", "Yawns: 0")
        self.card_pose = MetricCard("Head Pose (Yaw / Pitch)", "--", "Roll: --")
        self.card_fps = MetricCard("Processing FPS", "--", "PERCLOS: --")
        self.card_duration = MetricCard("Session Duration", "00:00:00", "Blinks: 0")
        self.card_events = MetricCard("Total Safety Events", "0", "Microsleep: 0")

        metrics_grid.addWidget(self.card_ear, 0, 0)
        metrics_grid.addWidget(self.card_mar, 0, 1)
        metrics_grid.addWidget(self.card_pose, 1, 0)
        metrics_grid.addWidget(self.card_fps, 1, 1)
        metrics_grid.addWidget(self.card_duration, 2, 0)
        metrics_grid.addWidget(self.card_events, 2, 1)
        right_col.addLayout(metrics_grid)

        # Recent Events Card
        ev_card = QFrame()
        ev_card.setProperty("card", True)
        ev_layout = QVBoxLayout(ev_card)
        ev_layout.setContentsMargins(12, 10, 12, 10)
        ev_layout.setSpacing(6)

        ev_title = QLabel("Recent Session Alerts")
        ev_title.setProperty("cardTitle", True)
        ev_layout.addWidget(ev_title)

        self.recent_table = QTableWidget(0, 4)
        self.recent_table.setHorizontalHeaderLabels(["Time", "Event", "Severity", "Details"])
        self.recent_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.recent_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.recent_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.recent_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.recent_table.verticalHeader().setVisible(False)
        self.recent_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.recent_table.setAlternatingRowColors(True)
        self.recent_table.setMinimumHeight(160)
        ev_layout.addWidget(self.recent_table, 1)

        right_col.addWidget(ev_card, 1)

        body.addWidget(video_card, 3)
        body.addLayout(right_col, 2)
        root.addLayout(body, 1)

    def _on_cam_changed(self, _idx: int) -> None:
        cam_id = self.camera_combo.currentData()
        if cam_id is not None:
            self.camera_changed.emit(int(cam_id))

    def set_cameras(self, devices: List[CameraDeviceInfo], selected_index: int) -> None:
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        if not devices:
            self.camera_combo.addItem("No webcam detected (Index 0)", 0)
        else:
            for dev in devices:
                self.camera_combo.addItem(dev.name, dev.index)
            for i in range(self.camera_combo.count()):
                if self.camera_combo.itemData(i) == selected_index:
                    self.camera_combo.setCurrentIndex(i)
                    break
        self.camera_combo.blockSignals(False)

    def set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.camera_combo.setEnabled(not running)
        self.refresh_cam_btn.setEnabled(not running)
        if not running:
            self.recent_table.setRowCount(0)

    def update_state(self, state: DetectionState, duration_sec: float) -> None:
        self.status_banner.set_state(state.status, state.reason, state.detection_mode)
        self.live_fps_badge.setText(f"FPS: {state.fps:.1f}")

        ear_col = "#DC2626" if state.eyes_closed else "#16A34A"
        self.card_ear.set_value(
            f"{state.ear:.3f}",
            f"L: {state.ear_left:.3f} | R: {state.ear_right:.3f}",
            color_hex=ear_col if state.face_detected else None,
        )
        mar_col = "#D97706" if state.yawning_active else None
        self.card_mar.set_value(
            f"{state.mar:.3f}",
            f"Yawns: {state.yawn_count}",
            color_hex=mar_col,
        )
        pose_col = "#D97706" if state.distracted_active else None
        self.card_pose.set_value(
            f"{state.yaw:+.1f}° / {state.pitch:+.1f}°",
            f"Roll: {state.roll:+.1f}°",
            color_hex=pose_col,
        )
        self.card_fps.set_value(
            f"{state.fps:.1f}",
            f"PERCLOS: {state.perclos * 100:.1f}%",
        )
        self.card_duration.set_value(
            format_duration(duration_sec),
            f"Blinks: {state.blink_count} ({state.blinks_per_min:.0f}/min)",
        )
        ev_col = "#DC2626" if state.total_events > 0 else None
        self.card_events.set_value(
            str(state.total_events),
            f"Microsleep: {state.microsleep_events} | Drowsy: {state.drowsiness_events}",
            color_hex=ev_col,
        )

    def append_event(self, rec: RecordedEvent) -> None:
        self.recent_table.insertRow(0)
        t_only = rec.timestamp.split(" ")[-1]
        self.recent_table.setItem(0, 0, QTableWidgetItem(t_only))
        self.recent_table.setItem(0, 1, QTableWidgetItem(rec.event_type))
        self.recent_table.setItem(0, 2, QTableWidgetItem(rec.severity))
        self.recent_table.setItem(0, 3, QTableWidgetItem(rec.description))
        if self.recent_table.rowCount() > 30:
            self.recent_table.removeRow(30)
