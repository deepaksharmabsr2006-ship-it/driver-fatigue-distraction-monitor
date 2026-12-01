"""
Collapsible navigation sidebar for the Driver Fatigue & Distraction Safety Monitor.
"""

from __future__ import annotations

from typing import Dict, Tuple

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)


NAV_ITEMS: list[Tuple[str, str, str]] = [
    ("monitoring", "🏠", "Main Monitoring"),
    ("live_camera", "📷", "Live Camera & Detection"),
    ("settings", "⚙️", "Detection Settings"),
    ("event_logs", "📋", "Event Logs"),
    ("session_summary", "📊", "Session Summary"),
    ("model_info", "🧠", "Model & Dataset Info"),
    ("about", "ℹ️", "About Project"),
]


class CollapsibleSidebar(QFrame):
    """Navy/Midnight collapsible navigation rail with smooth width animation."""

    page_selected = Signal(str)
    theme_toggle_requested = Signal()
    collapse_toggled = Signal(bool)

    EXPANDED_WIDTH = 240
    COLLAPSED_WIDTH = 68

    def __init__(self, collapsed: bool = False, theme: str = "light", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self._collapsed = collapsed
        self._theme = theme
        self._active_key = "monitoring"
        self._buttons: Dict[str, QPushButton] = {}
        self._labels_map: Dict[str, Tuple[str, str]] = {}

        init_w = self.COLLAPSED_WIDTH if collapsed else self.EXPANDED_WIDTH
        self.setMinimumWidth(init_w)
        self.setMaximumWidth(init_w)

        self._anim_min = QPropertyAnimation(self, b"minimumWidth", self)
        self._anim_max = QPropertyAnimation(self, b"maximumWidth", self)
        for anim in (self._anim_min, self._anim_max):
            anim.setDuration(220)
            anim.setEasingCurve(QEasingCurve.OutCubic)

        self._build_ui()
        self._apply_collapsed_state(collapsed)
        self.set_active("monitoring")

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 14, 10, 14)
        layout.setSpacing(6)

        # Header row: Brand + collapse toggle
        header_row = QHBoxLayout()
        header_row.setContentsMargins(2, 0, 2, 8)
        header_row.setSpacing(8)

        self.logo_lbl = QLabel("🛡️")
        self.logo_lbl.setStyleSheet("font-size: 20px; background: transparent;")
        self.logo_lbl.setFixedWidth(28)
        self.logo_lbl.setAlignment(Qt.AlignCenter)

        brand_box = QWidget()
        brand_box.setStyleSheet("background: transparent;")
        brand_layout = QVBoxLayout(brand_box)
        brand_layout.setContentsMargins(0, 0, 0, 0)
        brand_layout.setSpacing(0)

        self.title_lbl = QLabel("SafeDrive AI")
        self.title_lbl.setObjectName("SidebarBrandTitle")
        self.sub_lbl = QLabel("Driver Safety Monitor")
        self.sub_lbl.setObjectName("SidebarBrandSub")
        brand_layout.addWidget(self.title_lbl)
        brand_layout.addWidget(self.sub_lbl)
        self.brand_box = brand_box

        self.collapse_btn = QPushButton("◀")
        self.collapse_btn.setObjectName("SidebarCollapseBtn")
        self.collapse_btn.setFixedSize(30, 30)
        self.collapse_btn.setToolTip("Collapse / Expand Sidebar")
        self.collapse_btn.clicked.connect(self.toggle_collapse)

        header_row.addWidget(self.logo_lbl)
        header_row.addWidget(self.brand_box, 1)
        header_row.addWidget(self.collapse_btn)
        layout.addLayout(header_row)

        # Divider
        div = QFrame()
        div.setFrameShape(QFrame.HLine)
        div.setStyleSheet("background-color: rgba(255,255,255,0.12); max-height: 1px; border: none;")
        layout.addWidget(div)
        layout.addSpacing(4)

        # Navigation buttons
        for key, icon, label in NAV_ITEMS:
            btn = QPushButton(f"{icon}  {label}")
            btn.setProperty("navItem", True)
            btn.setProperty("active", False)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(label)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_nav_clicked(k))
            layout.addWidget(btn)
            self._buttons[key] = btn
            self._labels_map[key] = (icon, label)

        layout.addSpacerItem(QSpacerItem(10, 10, QSizePolicy.Minimum, QSizePolicy.Expanding))

        # Status badge in sidebar footer
        self.status_pill = QLabel("● Idle")
        self.status_pill.setAlignment(Qt.AlignCenter)
        self.status_pill.setStyleSheet(
            "background-color: rgba(255,255,255,0.08); color: #E2E8F0; "
            "border-radius: 6px; padding: 6px 8px; font-size: 12px; font-weight: 600;"
        )
        layout.addWidget(self.status_pill)

        # Light / Dark theme toggle button
        self.theme_btn = QPushButton()
        self.theme_btn.setObjectName("ThemeToggleBtn")
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        layout.addWidget(self.theme_btn)
        self.update_theme_label(self._theme)

    def _on_nav_clicked(self, key: str) -> None:
        self.set_active(key)
        self.page_selected.emit(key)

    def set_active(self, key: str) -> None:
        self._active_key = key
        for k, btn in self._buttons.items():
            btn.setProperty("active", k == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def update_status(self, status_text: str, color_hex: str = "#94A3B8") -> None:
        if self._collapsed:
            self.status_pill.setText("●")
            self.status_pill.setToolTip(f"Driver Status: {status_text}")
        else:
            self.status_pill.setText(f"● {status_text}")
            self.status_pill.setToolTip("")
        self.status_pill.setStyleSheet(
            f"background-color: rgba(255,255,255,0.08); color: {color_hex}; "
            "border-radius: 6px; padding: 6px 8px; font-size: 12px; font-weight: 700;"
        )

    def update_theme_label(self, theme: str) -> None:
        self._theme = theme
        if self._collapsed:
            self.theme_btn.setText("🌙" if theme == "light" else "☀️")
            self.theme_btn.setToolTip("Switch to Dark Mode" if theme == "light" else "Switch to Light Mode")
        else:
            if theme == "light":
                self.theme_btn.setText("🌙  Dark Mode")
            else:
                self.theme_btn.setText("☀️  Light Mode")
            self.theme_btn.setToolTip("Toggle Light / Dark theme")

    def toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        target = self.COLLAPSED_WIDTH if self._collapsed else self.EXPANDED_WIDTH
        self._anim_min.stop()
        self._anim_max.stop()
        self._anim_min.setStartValue(self.width())
        self._anim_min.setEndValue(target)
        self._anim_max.setStartValue(self.width())
        self._anim_max.setEndValue(target)
        self._anim_min.start()
        self._anim_max.start()
        self._apply_collapsed_state(self._collapsed)
        self.collapse_toggled.emit(self._collapsed)

    def _apply_collapsed_state(self, collapsed: bool) -> None:
        self.brand_box.setVisible(not collapsed)
        self.logo_lbl.setVisible(not collapsed)
        self.collapse_btn.setText("▶" if collapsed else "◀")

        for key, btn in self._buttons.items():
            icon, label = self._labels_map[key]
            if collapsed:
                btn.setText(icon)
                btn.setStyleSheet("text-align: center; padding: 10px 4px; font-size: 16px;")
            else:
                btn.setText(f"{icon}  {label}")
                btn.setStyleSheet("")

        self.update_theme_label(self._theme)
        self.update_status(self.status_pill.text().replace("● ", "").replace("●", "") or "Idle")
