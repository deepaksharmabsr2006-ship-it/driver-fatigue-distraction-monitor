"""
Blue-White Light Mode and Automotive Dark Mode QSS stylesheets for PySide6.
"""

from __future__ import annotations

LIGHT_PALETTE = {
    "bg": "#F4F8FC",
    "panel": "#FFFFFF",
    "card": "#FFFFFF",
    "sidebar": "#123B66",
    "sidebar_hover": "#1A4D82",
    "sidebar_active": "#2563EB",
    "sidebar_text": "#F8FAFC",
    "sidebar_muted": "#BFDBFE",
    "primary": "#2563EB",
    "primary_hover": "#1D4ED8",
    "navy": "#123B66",
    "light_blue": "#EAF3FF",
    "text": "#172B4D",
    "text_secondary": "#64748B",
    "border": "#DCE6F1",
    "input_bg": "#F8FBFF",
    "success": "#16A34A",
    "success_bg": "#DCFCE7",
    "warning": "#D97706",
    "warning_bg": "#FEF3C7",
    "danger": "#DC2626",
    "danger_bg": "#FEE2E2",
    "table_alt": "#F8FBFF",
}

DARK_PALETTE = {
    "bg": "#0B1220",
    "panel": "#111C2E",
    "card": "#162338",
    "sidebar": "#0A1020",
    "sidebar_hover": "#162338",
    "sidebar_active": "#3B82F6",
    "sidebar_text": "#F1F5F9",
    "sidebar_muted": "#94A3B8",
    "primary": "#3B82F6",
    "primary_hover": "#2563EB",
    "navy": "#1E3A5F",
    "light_blue": "#1E3A5F",
    "text": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "border": "#26364D",
    "input_bg": "#0F1929",
    "success": "#22C55E",
    "success_bg": "#143325",
    "warning": "#FBBF24",
    "warning_bg": "#3A2C12",
    "danger": "#EF4444",
    "danger_bg": "#3B171D",
    "table_alt": "#132033",
}


def get_palette(theme: str) -> dict[str, str]:
    return DARK_PALETTE if theme == "dark" else LIGHT_PALETTE


def build_stylesheet(theme: str = "light") -> str:
    p = get_palette(theme)
    return f"""
    QMainWindow, QWidget#CentralRoot {{
        background-color: {p['bg']};
        color: {p['text']};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}

    QWidget {{
        color: {p['text']};
        font-family: "Segoe UI", "Inter", sans-serif;
    }}

    /* Sidebar (Navy in Light Mode, Deep Midnight in Dark Mode) */
    QFrame#Sidebar {{
        background-color: {p['sidebar']};
        border-right: 1px solid {p['border']};
    }}

    QLabel#SidebarBrandTitle {{
        color: {p['sidebar_text']};
        font-size: 15px;
        font-weight: 700;
        background: transparent;
    }}

    QLabel#SidebarBrandSub {{
        color: {p['sidebar_muted']};
        font-size: 11px;
        font-weight: 500;
        background: transparent;
    }}

    QPushButton#SidebarCollapseBtn {{
        background-color: {p['sidebar_hover']};
        color: {p['sidebar_text']};
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 6px;
        padding: 6px 8px;
        font-weight: 600;
        font-size: 12px;
    }}
    QPushButton#SidebarCollapseBtn:hover {{
        background-color: {p['sidebar_active']};
    }}

    QPushButton[navItem="true"] {{
        background-color: transparent;
        color: {p['sidebar_muted']};
        border: none;
        border-radius: 8px;
        padding: 10px 12px;
        text-align: left;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton[navItem="true"]:hover {{
        background-color: {p['sidebar_hover']};
        color: {p['sidebar_text']};
    }}
    QPushButton[navItem="true"][active="true"] {{
        background-color: {p['sidebar_active']};
        color: #FFFFFF;
        font-weight: 600;
    }}

    QPushButton#ThemeToggleBtn {{
        background-color: {p['sidebar_hover']};
        color: {p['sidebar_text']};
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 8px;
        padding: 9px 12px;
        font-size: 12px;
        font-weight: 600;
        text-align: left;
    }}
    QPushButton#ThemeToggleBtn:hover {{
        background-color: {p['sidebar_active']};
    }}

    /* Top Header Bar */
    QFrame#TopBar {{
        background-color: {p['panel']};
        border-bottom: 1px solid {p['border']};
    }}
    QLabel#PageTitle {{
        font-size: 18px;
        font-weight: 700;
        color: {p['text']};
        background: transparent;
    }}
    QLabel#PageSubtitle {{
        font-size: 12px;
        color: {p['text_secondary']};
        background: transparent;
    }}

    /* Cards & Panels */
    QFrame[card="true"] {{
        background-color: {p['card']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}
    QFrame[navyPanel="true"] {{
        background-color: {p['navy']};
        border: 1px solid {p['border']};
        border-radius: 10px;
    }}
    QLabel[navyText="true"] {{
        color: #FFFFFF;
        background: transparent;
    }}
    QLabel[navyMuted="true"] {{
        color: #BFDBFE;
        background: transparent;
    }}

    QLabel[cardTitle="true"] {{
        font-size: 14px;
        font-weight: 700;
        color: {p['text']};
        background: transparent;
    }}
    QLabel[muted="true"] {{
        color: {p['text_secondary']};
        font-size: 12px;
        background: transparent;
    }}
    QLabel[metricValue="true"] {{
        font-size: 22px;
        font-weight: 700;
        color: {p['text']};
        background: transparent;
    }}

    /* Primary Royal Blue Buttons */
    QPushButton[primaryBtn="true"] {{
        background-color: {p['primary']};
        color: #FFFFFF;
        border: none;
        border-radius: 7px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 13px;
    }}
    QPushButton[primaryBtn="true"]:hover {{
        background-color: {p['primary_hover']};
    }}
    QPushButton[primaryBtn="true"]:disabled {{
        background-color: {p['border']};
        color: {p['text_secondary']};
    }}

    QPushButton[dangerBtn="true"] {{
        background-color: {p['danger']};
        color: #FFFFFF;
        border: none;
        border-radius: 7px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 13px;
    }}
    QPushButton[dangerBtn="true"]:hover {{
        background-color: #B91C1C;
    }}
    QPushButton[dangerBtn="true"]:disabled {{
        background-color: {p['border']};
        color: {p['text_secondary']};
    }}

    QPushButton[secondaryBtn="true"] {{
        background-color: {p['light_blue']};
        color: {p['primary'] if theme == 'light' else p['text']};
        border: 1px solid {p['border']};
        border-radius: 7px;
        padding: 8px 14px;
        font-weight: 600;
        font-size: 13px;
    }}
    QPushButton[secondaryBtn="true"]:hover {{
        border-color: {p['primary']};
    }}

    /* Inputs & ComboBoxes */
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QTextEdit, QPlainTextEdit {{
        background-color: {p['input_bg']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 13px;
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
        border-color: {p['primary']};
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['card']};
        color: {p['text']};
        border: 1px solid {p['border']};
        selection-background-color: {p['primary']};
        selection-color: #FFFFFF;
    }}

    /* Checkboxes */
    QCheckBox {{
        spacing: 8px;
        color: {p['text']};
        font-size: 13px;
    }}
    QCheckBox::indicator {{
        width: 17px;
        height: 17px;
        border-radius: 4px;
        border: 1px solid {p['border']};
        background-color: {p['input_bg']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {p['primary']};
        border-color: {p['primary']};
    }}

    /* Tables */
    QTableWidget {{
        background-color: {p['card']};
        alternate-background-color: {p['table_alt']};
        color: {p['text']};
        gridline-color: {p['border']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        selection-background-color: {p['light_blue']};
        selection-color: {p['text']};
    }}
    QHeaderView::section {{
        background-color: {p['navy']};
        color: #FFFFFF;
        padding: 8px 10px;
        border: none;
        border-right: 1px solid rgba(255, 255, 255, 0.12);
        font-weight: 600;
        font-size: 12px;
    }}

    /* Progress bars */
    QProgressBar {{
        background-color: {p['input_bg']};
        border: 1px solid {p['border']};
        border-radius: 5px;
        height: 12px;
        text-align: center;
        font-size: 10px;
        color: {p['text']};
    }}
    QProgressBar::chunk {{
        background-color: {p['primary']};
        border-radius: 4px;
    }}

    /* Scroll Area & Scrollbars */
    QScrollArea {{
        border: none;
        background-color: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 0px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['border']};
        min-height: 24px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p['primary']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}

    /* Video display container */
    QLabel#VideoDisplay {{
        background-color: #09111E;
        color: #E2E8F0;
        border: 2px solid {p['border']};
        border-radius: 10px;
        font-size: 14px;
    }}
    """
