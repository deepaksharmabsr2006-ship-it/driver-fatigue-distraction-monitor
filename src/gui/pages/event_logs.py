"""
Page 4: Event Logs
Displays genuine recorded safety events from SQLite with severity/type filters,
CSV export, and log clearing.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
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

from src.event_logging import EventLogger


class EventLogsPage(QWidget):
    def __init__(self, event_logger: EventLogger, parent=None) -> None:
        super().__init__(parent)
        self.event_logger = event_logger
        self._build_ui()
        self.refresh_logs()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Filter bar
        bar = QFrame()
        bar.setProperty("card", True)
        b_layout = QHBoxLayout(bar)
        b_layout.setContentsMargins(14, 10, 14, 10)
        b_layout.setSpacing(10)

        b_layout.addWidget(QLabel("Event Type:"))
        self.cmb_type = QComboBox()
        self.cmb_type.addItems(["ALL", "Microsleep", "Drowsiness", "Yawning", "Distraction"])
        self.cmb_type.currentTextChanged.connect(self.refresh_logs)
        b_layout.addWidget(self.cmb_type)

        b_layout.addWidget(QLabel("Severity:"))
        self.cmb_sev = QComboBox()
        self.cmb_sev.addItems(["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
        self.cmb_sev.currentTextChanged.connect(self.refresh_logs)
        b_layout.addWidget(self.cmb_sev)

        self.count_lbl = QLabel("0 events recorded")
        self.count_lbl.setProperty("muted", True)
        b_layout.addWidget(self.count_lbl)

        b_layout.addStretch(1)

        self.refresh_btn = QPushButton("🔄 Refresh")
        self.refresh_btn.setProperty("secondaryBtn", True)
        self.refresh_btn.clicked.connect(self.refresh_logs)

        self.export_btn = QPushButton("💾 Export CSV")
        self.export_btn.setProperty("primaryBtn", True)
        self.export_btn.clicked.connect(self._export_csv)

        self.clear_btn = QPushButton("🗑 Clear Logs")
        self.clear_btn.setProperty("dangerBtn", True)
        self.clear_btn.clicked.connect(self._clear_logs)

        b_layout.addWidget(self.refresh_btn)
        b_layout.addWidget(self.export_btn)
        b_layout.addWidget(self.clear_btn)
        root.addWidget(bar)

        # Table card
        tbl_card = QFrame()
        tbl_card.setProperty("card", True)
        t_layout = QVBoxLayout(tbl_card)
        t_layout.setContentsMargins(12, 12, 12, 12)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Timestamp", "Session ID", "Event Type", "Severity", "EAR", "MAR", "Yaw / Pitch", "Description"]
        )
        hdr = self.table.horizontalHeader()
        for col in range(8):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(8, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        t_layout.addWidget(self.table, 1)

        root.addWidget(tbl_card, 1)

    def refresh_logs(self) -> None:
        ev_type = self.cmb_type.currentText()
        sev = self.cmb_sev.currentText()
        events = self.event_logger.get_events(severity=sev, event_type=ev_type, limit=500)
        self.table.setRowCount(0)
        for row_idx, ev in enumerate(events):
            self.table.insertRow(row_idx)
            self.table.setItem(row_idx, 0, QTableWidgetItem(str(ev.id)))
            self.table.setItem(row_idx, 1, QTableWidgetItem(ev.timestamp))
            self.table.setItem(row_idx, 2, QTableWidgetItem(ev.session_id))
            self.table.setItem(row_idx, 3, QTableWidgetItem(ev.event_type))
            sev_item = QTableWidgetItem(ev.severity)
            sev_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row_idx, 4, sev_item)
            self.table.setItem(row_idx, 5, QTableWidgetItem(f"{ev.ear:.3f}"))
            self.table.setItem(row_idx, 6, QTableWidgetItem(f"{ev.mar:.3f}"))
            self.table.setItem(row_idx, 7, QTableWidgetItem(f"{ev.yaw:+.1f}° / {ev.pitch:+.1f}°"))
            self.table.setItem(row_idx, 8, QTableWidgetItem(ev.description))
        self.count_lbl.setText(f"{len(events)} recorded event(s)")

    def _export_csv(self) -> None:
        default_path = str(self.event_logger.csv_log_path.parent / "exported_safety_events.csv")
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Recorded Events to CSV", default_path, "CSV Files (*.csv)"
        )
        if not file_path:
            return
        out = self.event_logger.export_events_csv(Path(file_path))
        QMessageBox.information(self, "Export Complete", f"Events exported to:\n{out}")

    def _clear_logs(self) -> None:
        reply = QMessageBox.question(
            self,
            "Clear Recorded Events",
            "Delete all recorded event rows from SQLite and CSV?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.event_logger.clear_all_events()
            self.refresh_logs()
