"""
Page 3: Detection Settings
Allows configuring all fatigue, yawn, distraction, camera, audio, and ML thresholds,
with Save and Reset to Defaults actions.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.settings import AppSettings


class DetectionSettingsPage(QWidget):
    settings_saved = Signal(AppSettings)

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._build_ui()
        self.load_from_settings(settings)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(12)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(12)

        # Eye Closure & Drowsiness
        eye_card, eye_form = self._make_section("Eye Closure, Blink & Microsleep Thresholds")
        self.sp_ear = self._dbl_spin(0.10, 0.40, 0.01, 2)
        self.sp_blink_max = self._dbl_spin(0.10, 0.80, 0.05, 2, " s")
        self.sp_prolonged = self._dbl_spin(0.40, 3.00, 0.05, 2, " s")
        self.sp_microsleep = self._dbl_spin(0.80, 5.00, 0.10, 2, " s")
        self.sp_perclos_win = self._dbl_spin(3.0, 60.0, 1.0, 1, " s")
        self.sp_perclos_thr = self._dbl_spin(0.15, 0.85, 0.05, 2)
        eye_form.addRow("EAR Closed Threshold:", self.sp_ear)
        eye_form.addRow("Max Normal Blink Duration:", self.sp_blink_max)
        eye_form.addRow("Prolonged Closure Duration:", self.sp_prolonged)
        eye_form.addRow("Microsleep Duration:", self.sp_microsleep)
        eye_form.addRow("PERCLOS Sliding Window:", self.sp_perclos_win)
        eye_form.addRow("PERCLOS Drowsy Ratio Threshold:", self.sp_perclos_thr)
        layout.addWidget(eye_card)

        # Yawning & Head Pose Distraction
        pose_card, pose_form = self._make_section("Yawning & Head-Pose Distraction Thresholds")
        self.sp_mar = self._dbl_spin(0.25, 0.90, 0.02, 2)
        self.sp_yawn_dur = self._dbl_spin(0.30, 3.00, 0.10, 2, " s")
        self.sp_yaw = self._dbl_spin(10.0, 60.0, 1.0, 1, " °")
        self.sp_pitch_down = self._dbl_spin(8.0, 45.0, 1.0, 1, " °")
        self.sp_pitch_up = self._dbl_spin(8.0, 45.0, 1.0, 1, " °")
        self.sp_dist_dur = self._dbl_spin(0.50, 5.00, 0.10, 2, " s")
        self.sp_missing_face = self._dbl_spin(0.50, 6.00, 0.10, 2, " s")
        pose_form.addRow("MAR Yawn Threshold:", self.sp_mar)
        pose_form.addRow("Minimum Yawn Duration:", self.sp_yawn_dur)
        pose_form.addRow("Head Yaw Distraction (± deg):", self.sp_yaw)
        pose_form.addRow("Head Pitch Down Threshold (deg):", self.sp_pitch_down)
        pose_form.addRow("Head Pitch Up Threshold (deg):", self.sp_pitch_up)
        pose_form.addRow("Distraction Minimum Duration:", self.sp_dist_dur)
        pose_form.addRow("Missing Face Distraction Duration:", self.sp_missing_face)
        layout.addWidget(pose_card)

        # Camera, Audio & ML Options
        sys_card, sys_form = self._make_section("Camera, Audio Alerts & ML Engine")
        self.sp_cam_idx = QSpinBox()
        self.sp_cam_idx.setRange(0, 10)
        self.cmb_res = QComboBox()
        self.cmb_res.addItem("640 x 480 (Recommended)", (640, 480))
        self.cmb_res.addItem("1280 x 720 (HD)", (1280, 720))
        self.chk_mirror = QCheckBox("Mirror webcam horizontally")
        self.chk_audio = QCheckBox("Enable audio warning alarms")
        self.sp_cooldown = self._dbl_spin(0.5, 15.0, 0.5, 1, " s")
        self.chk_use_ml = QCheckBox("Use trained Scikit-Learn ML model when available")
        self.sp_ml_drowsy = self._dbl_spin(0.30, 0.95, 0.05, 2)
        self.sp_ml_dist = self._dbl_spin(0.30, 0.95, 0.05, 2)

        sys_form.addRow("Default Camera Index:", self.sp_cam_idx)
        sys_form.addRow("Capture Resolution:", self.cmb_res)
        sys_form.addRow("", self.chk_mirror)
        sys_form.addRow("", self.chk_audio)
        sys_form.addRow("Audio Alert Cooldown:", self.sp_cooldown)
        sys_form.addRow("", self.chk_use_ml)
        sys_form.addRow("ML Drowsy Probability Threshold:", self.sp_ml_drowsy)
        sys_form.addRow("ML Distracted Probability Threshold:", self.sp_ml_dist)
        layout.addWidget(sys_card)

        layout.addStretch(1)
        scroll.setWidget(container)
        outer.addWidget(scroll, 1)

        # Bottom Action Row
        btn_row = QHBoxLayout()
        self.status_lbl = QLabel("")
        self.status_lbl.setProperty("muted", True)

        self.reset_btn = QPushButton("Reset to Defaults")
        self.reset_btn.setProperty("secondaryBtn", True)
        self.reset_btn.clicked.connect(self._reset_defaults)

        self.save_btn = QPushButton("Save Settings")
        self.save_btn.setProperty("primaryBtn", True)
        self.save_btn.clicked.connect(self._apply_and_save)

        btn_row.addWidget(self.status_lbl)
        btn_row.addStretch(1)
        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.save_btn)
        outer.addLayout(btn_row)

    def _make_section(self, title: str):
        card = QFrame()
        card.setProperty("card", True)
        v = QVBoxLayout(card)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)
        lbl = QLabel(title)
        lbl.setProperty("cardTitle", True)
        v.addWidget(lbl)
        form = QFormLayout()
        form.setSpacing(8)
        v.addLayout(form)
        return card, form

    def _dbl_spin(self, lo: float, hi: float, step: float, decimals: int, suffix: str = "") -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        if suffix:
            sp.setSuffix(suffix)
        sp.setMinimumWidth(140)
        return sp

    def load_from_settings(self, s: AppSettings) -> None:
        self._settings = s
        self.sp_ear.setValue(s.ear_threshold)
        self.sp_blink_max.setValue(s.blink_max_sec)
        self.sp_prolonged.setValue(s.prolonged_closure_sec)
        self.sp_microsleep.setValue(s.microsleep_sec)
        self.sp_perclos_win.setValue(s.perclos_window_sec)
        self.sp_perclos_thr.setValue(s.perclos_drowsy_threshold)

        self.sp_mar.setValue(s.mar_threshold)
        self.sp_yawn_dur.setValue(s.yawn_min_sec)
        self.sp_yaw.setValue(s.yaw_threshold_deg)
        self.sp_pitch_down.setValue(s.pitch_down_threshold_deg)
        self.sp_pitch_up.setValue(s.pitch_up_threshold_deg)
        self.sp_dist_dur.setValue(s.distraction_min_sec)
        self.sp_missing_face.setValue(s.missing_face_distraction_sec)

        self.sp_cam_idx.setValue(s.camera_index)
        for i in range(self.cmb_res.count()):
            if self.cmb_res.itemData(i) == (s.camera_width, s.camera_height):
                self.cmb_res.setCurrentIndex(i)
                break
        self.chk_mirror.setChecked(s.mirror_camera)
        self.chk_audio.setChecked(s.audio_alerts_enabled)
        self.sp_cooldown.setValue(s.alert_cooldown_sec)
        self.chk_use_ml.setChecked(s.use_ml_if_available)
        self.sp_ml_drowsy.setValue(s.ml_drowsy_prob_threshold)
        self.sp_ml_dist.setValue(s.ml_distracted_prob_threshold)

    def _apply_and_save(self) -> None:
        s = self._settings
        s.ear_threshold = self.sp_ear.value()
        s.blink_max_sec = self.sp_blink_max.value()
        s.prolonged_closure_sec = self.sp_prolonged.value()
        s.microsleep_sec = self.sp_microsleep.value()
        s.perclos_window_sec = self.sp_perclos_win.value()
        s.perclos_drowsy_threshold = self.sp_perclos_thr.value()

        s.mar_threshold = self.sp_mar.value()
        s.yawn_min_sec = self.sp_yawn_dur.value()
        s.yaw_threshold_deg = self.sp_yaw.value()
        s.pitch_down_threshold_deg = self.sp_pitch_down.value()
        s.pitch_up_threshold_deg = self.sp_pitch_up.value()
        s.distraction_min_sec = self.sp_dist_dur.value()
        s.missing_face_distraction_sec = self.sp_missing_face.value()

        s.camera_index = self.sp_cam_idx.value()
        w, h = self.cmb_res.currentData()
        s.camera_width, s.camera_height = int(w), int(h)
        s.mirror_camera = self.chk_mirror.isChecked()
        s.audio_alerts_enabled = self.chk_audio.isChecked()
        s.alert_cooldown_sec = self.sp_cooldown.value()
        s.use_ml_if_available = self.chk_use_ml.isChecked()
        s.ml_drowsy_prob_threshold = self.sp_ml_drowsy.value()
        s.ml_distracted_prob_threshold = self.sp_ml_dist.value()
        s.validate()

        self.load_from_settings(s)
        self.settings_saved.emit(s)
        self.status_lbl.setText("Settings saved and applied.")

    def _reset_defaults(self) -> None:
        theme = self._settings.theme
        collapsed = self._settings.sidebar_collapsed
        defaults = AppSettings(theme=theme, sidebar_collapsed=collapsed).validate()
        self.load_from_settings(defaults)
        self.settings_saved.emit(defaults)
        self.status_lbl.setText("Reset to default thresholds.")
