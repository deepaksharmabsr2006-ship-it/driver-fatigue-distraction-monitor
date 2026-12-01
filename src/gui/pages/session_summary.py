"""
Page 5: Session Summary
Displays real post-monitoring session reports (duration, drowsiness, yawning,
distraction, microsleep, average FPS, recorded event history) and historical sessions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.event_logging import EventLogger, SessionRecord
from src.gui.widgets import MetricCard
from src.session_reporting import SessionReportData, format_duration


class SessionSummaryPage(QWidget):
    def __init__(self, event_logger: EventLogger, reports_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.event_logger = event_logger
        self.reports_dir = Path(reports_dir)
        self._sessions: list[SessionRecord] = []
        self._build_ui()
        self.refresh_sessions()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Header selector
        bar = QFrame()
        bar.setProperty("card", True)
        b_layout = QHBoxLayout(bar)
        b_layout.setContentsMargins(14, 10, 14, 10)
        b_layout.setSpacing(10)

        b_layout.addWidget(QLabel("Select Session:"))
        self.session_combo = QComboBox()
        self.session_combo.setMinimumWidth(280)
        self.session_combo.currentIndexChanged.connect(self._on_session_selected)
        b_layout.addWidget(self.session_combo, 1)

        self.refresh_btn = QPushButton("🔄 Refresh")
        self.refresh_btn.setProperty("secondaryBtn", True)
        self.refresh_btn.clicked.connect(self.refresh_sessions)

        self.open_folder_btn = QPushButton("📂 Open Reports Folder")
        self.open_folder_btn.setProperty("primaryBtn", True)
        self.open_folder_btn.clicked.connect(self._open_reports_folder)

        b_layout.addWidget(self.refresh_btn)
        b_layout.addWidget(self.open_folder_btn)
        root.addWidget(bar)

        # KPI Grid
        grid = QGridLayout()
        grid.setSpacing(10)
        self.card_duration = MetricCard("Session Duration", "--")
        self.card_drowsy = MetricCard("Drowsiness Events", "--")
        self.card_microsleep = MetricCard("Microsleep Events", "--")
        self.card_yawn = MetricCard("Yawning Events", "--")
        self.card_distract = MetricCard("Distraction Events", "--")
        self.card_fps = MetricCard("Average FPS", "--")
        grid.addWidget(self.card_duration, 0, 0)
        grid.addWidget(self.card_drowsy, 0, 1)
        grid.addWidget(self.card_microsleep, 0, 2)
        grid.addWidget(self.card_yawn, 1, 0)
        grid.addWidget(self.card_distract, 1, 1)
        grid.addWidget(self.card_fps, 1, 2)
        root.addLayout(grid)

        # Session Metadata + Report path
        meta_card = QFrame()
        meta_card.setProperty("card", True)
        m_layout = QVBoxLayout(meta_card)
        m_layout.setContentsMargins(14, 10, 14, 10)
        m_layout.setSpacing(4)
        self.lbl_meta = QLabel("No completed monitoring sessions recorded yet.")
        self.lbl_meta.setWordWrap(True)
        self.lbl_report_path = QLabel("")
        self.lbl_report_path.setProperty("muted", True)
        self.lbl_report_path.setWordWrap(True)
        m_layout.addWidget(self.lbl_meta)
        m_layout.addWidget(self.lbl_report_path)
        root.addWidget(meta_card)

        # Session Events History
        ev_card = QFrame()
        ev_card.setProperty("card", True)
        e_layout = QVBoxLayout(ev_card)
        e_layout.setContentsMargins(12, 12, 12, 12)
        e_layout.setSpacing(8)
        title = QLabel("Recorded Event History for Selected Session")
        title.setProperty("cardTitle", True)
        e_layout.addWidget(title)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Timestamp", "Event Type", "Severity", "EAR", "MAR", "Description"])
        hdr = self.table.horizontalHeader()
        for c in range(5):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        e_layout.addWidget(self.table, 1)

        root.addWidget(ev_card, 1)

    def show_report(self, report: SessionReportData) -> None:
        self.refresh_sessions(select_session_id=report.session_id)

    def refresh_sessions(self, select_session_id: Optional[str] = None) -> None:
        self._sessions = self.event_logger.get_sessions(limit=100)
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        if not self._sessions:
            self.session_combo.addItem("No monitoring sessions recorded yet", None)
            self._clear_view()
        else:
            target_idx = 0
            for idx, rec in enumerate(self._sessions):
                label = f"{rec.session_id}  ({rec.start_time}  |  {format_duration(rec.duration_sec)})"
                self.session_combo.addItem(label, rec.session_id)
                if select_session_id and rec.session_id == select_session_id:
                    target_idx = idx
            self.session_combo.setCurrentIndex(target_idx)
            self._render_session(self._sessions[target_idx])
        self.session_combo.blockSignals(False)

    def _on_session_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._sessions):
            self._render_session(self._sessions[idx])

    def _clear_view(self) -> None:
        for card in (
            self.card_duration,
            self.card_drowsy,
            self.card_microsleep,
            self.card_yawn,
            self.card_distract,
            self.card_fps,
        ):
            card.set_value("--")
        self.lbl_meta.setText("No completed monitoring sessions recorded yet. Start and stop monitoring to generate a session report.")
        self.lbl_report_path.setText("")
        self.table.setRowCount(0)

    def _render_session(self, rec: SessionRecord) -> None:
        self.card_duration.set_value(format_duration(rec.duration_sec), f"Blinks: {rec.blink_count}")
        self.card_drowsy.set_value(str(rec.drowsiness_events))
        self.card_microsleep.set_value(
            str(rec.microsleep_events),
            color_hex="#DC2626" if rec.microsleep_events > 0 else None,
        )
        self.card_yawn.set_value(str(rec.yawning_events))
        self.card_distract.set_value(str(rec.distraction_events))
        self.card_fps.set_value(f"{rec.average_fps:.1f}")

        self.lbl_meta.setText(
            f"Session {rec.session_id}  |  Start: {rec.start_time}  |  End: {rec.end_time or 'In Progress'}  |  "
            f"Camera: {rec.camera_info}  |  Mode: {rec.detection_mode}"
        )
        self.lbl_report_path.setText(
            f"Saved Report File: {rec.report_path}" if rec.report_path else "Report will be saved when monitoring stops."
        )

        events = list(reversed(self.event_logger.get_events(session_id=rec.session_id, limit=1000)))
        self.table.setRowCount(0)
        for row_idx, ev in enumerate(events):
            self.table.insertRow(row_idx)
            self.table.setItem(row_idx, 0, QTableWidgetItem(ev.timestamp))
            self.table.setItem(row_idx, 1, QTableWidgetItem(ev.event_type))
            self.table.setItem(row_idx, 2, QTableWidgetItem(ev.severity))
            self.table.setItem(row_idx, 3, QTableWidgetItem(f"{ev.ear:.3f}"))
            self.table.setItem(row_idx, 4, QTableWidgetItem(f"{ev.mar:.3f}"))
            self.table.setItem(row_idx, 5, QTableWidgetItem(ev.description))

    def _open_reports_folder(self) -> None:
        target = self.reports_dir / "sessions"
        target.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(target))
        except Exception as exc:
            QMessageBox.information(self, "Reports Folder", f"Reports directory:\n{target}\n({exc})")
