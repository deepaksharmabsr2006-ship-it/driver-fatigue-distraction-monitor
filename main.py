"""
Driver Fatigue & Distraction Safety Monitor — Windows Desktop Application Entry Point.

Launch directly via:
    python main.py
or double-click / run:
    run.bat
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.gui.main_window import MainWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Driver Fatigue & Distraction Safety Monitor")
    app.setOrganizationName("SafeDrive AI")

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
