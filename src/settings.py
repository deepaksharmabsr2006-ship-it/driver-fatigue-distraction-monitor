"""
Application configuration and persistent settings for Driver Fatigue & Distraction Safety Monitor.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.json"
DEFAULT_LANDMARKER_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fatigue_classifier.joblib"
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "safety_events.db"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class AppSettings:
    # Camera settings
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    target_fps: int = 30
    mirror_camera: bool = True

    # Landmark & overlay settings
    draw_landmarks: bool = True
    draw_eye_mouth_contours: bool = True
    draw_head_pose_axes: bool = True

    # Fatigue & eye closure thresholds
    ear_threshold: float = 0.21
    blink_max_sec: float = 0.35
    prolonged_closure_sec: float = 0.85
    microsleep_sec: float = 1.50
    perclos_window_sec: float = 10.0
    perclos_drowsy_threshold: float = 0.35

    # Yawning thresholds
    mar_threshold: float = 0.48
    yawn_min_sec: float = 0.80

    # Head pose & distraction thresholds
    yaw_threshold_deg: float = 22.0
    pitch_down_threshold_deg: float = 15.0
    pitch_up_threshold_deg: float = 18.0
    distraction_min_sec: float = 1.40
    missing_face_distraction_sec: float = 1.80

    # ML integration
    use_ml_if_available: bool = True
    ml_drowsy_prob_threshold: float = 0.55
    ml_distracted_prob_threshold: float = 0.55

    # Alert settings
    audio_alerts_enabled: bool = True
    alert_cooldown_sec: float = 2.5

    # UI preferences
    theme: str = "light"  # "light" or "dark"
    sidebar_collapsed: bool = False

    def validate(self) -> "AppSettings":
        self.ear_threshold = max(0.10, min(0.40, float(self.ear_threshold)))
        self.blink_max_sec = max(0.10, min(0.80, float(self.blink_max_sec)))
        self.prolonged_closure_sec = max(0.40, min(3.00, float(self.prolonged_closure_sec)))
        self.microsleep_sec = max(self.prolonged_closure_sec + 0.2, min(5.00, float(self.microsleep_sec)))
        self.perclos_window_sec = max(3.0, min(60.0, float(self.perclos_window_sec)))
        self.perclos_drowsy_threshold = max(0.15, min(0.85, float(self.perclos_drowsy_threshold)))
        self.mar_threshold = max(0.25, min(0.90, float(self.mar_threshold)))
        self.yawn_min_sec = max(0.30, min(3.00, float(self.yawn_min_sec)))
        self.yaw_threshold_deg = max(10.0, min(60.0, float(self.yaw_threshold_deg)))
        self.pitch_down_threshold_deg = max(8.0, min(45.0, float(self.pitch_down_threshold_deg)))
        self.pitch_up_threshold_deg = max(8.0, min(45.0, float(self.pitch_up_threshold_deg)))
        self.distraction_min_sec = max(0.50, min(5.00, float(self.distraction_min_sec)))
        self.missing_face_distraction_sec = max(0.50, min(6.00, float(self.missing_face_distraction_sec)))
        self.alert_cooldown_sec = max(0.50, min(15.0, float(self.alert_cooldown_sec)))
        if self.theme not in ("light", "dark"):
            self.theme = "light"
        return self


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> AppSettings:
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid_keys = {f.name for f in AppSettings.__dataclass_fields__.values()}
            filtered = {k: v for k, v in raw.items() if k in valid_keys}
            return AppSettings(**filtered).validate()
        except Exception:
            pass
    return AppSettings().validate()


def save_settings(settings: AppSettings, path: Path = DEFAULT_SETTINGS_PATH) -> Path:
    settings.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    return path
