"""
Page 7: About Project
Architecture summary, detection formulas, safety design principles, and stack details.
"""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QScrollArea, QVBoxLayout, QWidget


class AboutProjectPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(12)

        hero = QFrame()
        hero.setProperty("navyPanel", True)
        h_layout = QVBoxLayout(hero)
        h_layout.setContentsMargins(20, 18, 20, 18)
        h_layout.setSpacing(6)
        h_title = QLabel("Driver Fatigue & Distraction Safety Monitor")
        h_title.setProperty("navyText", True)
        h_title.setStyleSheet("font-size: 20px; font-weight: 700; color: #FFFFFF; background: transparent;")
        h_sub = QLabel(
            "Real-time desktop computer vision and machine learning safety application "
            "for detecting driver drowsiness, microsleep, yawning, and visual distraction."
        )
        h_sub.setProperty("navyMuted", True)
        h_sub.setWordWrap(True)
        h_layout.addWidget(h_title)
        h_layout.addWidget(h_sub)
        layout.addWidget(hero)

        cards = [
            (
                "Biometric & Geometric Feature Extraction",
                "• Eye Aspect Ratio (EAR): Computes vertical-to-horizontal eyelid landmark ratio using 6 points per eye (MediaPipe 478-point FaceLandmarker).\n"
                "• Mouth Aspect Ratio (MAR): Measures 3 vertical inner-lip landmark pairs normalized by mouth corner width to detect sustained yawning.\n"
                "• 3D Head Pose (Yaw, Pitch, Roll): Estimated per frame using OpenCV solvePnP and RQDecomp3x3 against a canonical 3D facial model.\n"
                "• PERCLOS: Percentage of eyelid closure over a configurable rolling temporal window."
            ),
            (
                "Temporal State Machine (Blink-Safe Detection)",
                "• Normal Blinks: Brief closures shorter than Max Blink Duration (default 0.35s) are counted as normal blinks and never trigger drowsiness alarms.\n"
                "• Prolonged Eye Closure & Drowsiness: Triggered only when eye closure exceeds sustained thresholds or PERCLOS exceeds the configured limit.\n"
                "• Microsleep: Escalated CRITICAL warning when eyes remain closed beyond the microsleep threshold (default 1.50s).\n"
                "• Head-Pose Distraction: Triggered when head yaw/pitch turns away from the road or face disappears for a sustained period."
            ),
            (
                "Desktop Technology Stack",
                "• GUI Framework: PySide6 (Qt for Python) with Light & Dark themes and collapsible sidebar\n"
                "• Computer Vision: OpenCV + MediaPipe FaceLandmarker\n"
                "• Math & ML: NumPy + Scikit-Learn (Random Forest / RBF SVM)\n"
                "• Audio Alerts: Pygame Mixer (with Windows winsound fallback)\n"
                "• Persistence: SQLite (data/safety_events.db) + CSV/JSON/TXT Session Reports"
            ),
        ]

        for title, body in cards:
            c = QFrame()
            c.setProperty("card", True)
            cl = QVBoxLayout(c)
            cl.setContentsMargins(16, 14, 16, 14)
            cl.setSpacing(6)
            tl = QLabel(title)
            tl.setProperty("cardTitle", True)
            bl = QLabel(body)
            bl.setWordWrap(True)
            cl.addWidget(tl)
            cl.addWidget(bl)
            layout.addWidget(c)

        layout.addStretch(1)
        scroll.setWidget(container)
        outer.addWidget(scroll)
