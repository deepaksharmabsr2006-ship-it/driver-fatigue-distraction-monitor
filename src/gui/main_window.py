"""
Main Desktop Window & Real-Time Webcam Monitoring Worker for
Driver Fatigue & Distraction Safety Monitor.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.alert_system import AlertSystem
from src.camera import CameraDeviceInfo, CameraManager, enumerate_cameras
from src.event_logging import EventLogger, SessionRecord
from src.face_detection import FaceDetectorLandmarker, draw_landmarks_overlay
from src.fatigue_detection import DetectionState, FatigueDetector
from src.gui.pages.about_page import AboutProjectPage
from src.gui.pages.event_logs import EventLogsPage
from src.gui.pages.live_camera import LiveCameraPage
from src.gui.pages.main_monitoring import MainMonitoringPage
from src.gui.pages.model_info import ModelInfoPage
from src.gui.pages.session_summary import SessionSummaryPage
from src.gui.pages.settings_page import DetectionSettingsPage
from src.gui.sidebar import CollapsibleSidebar
from src.gui.styles import build_stylesheet
from src.ml_pipeline import load_trained_model
from src.session_reporting import generate_session_report
from src.settings import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORTS_DIR,
    PROJECT_ROOT,
    AppSettings,
    load_settings,
    save_settings,
)


PAGE_META = {
    "monitoring": ("Main Monitoring Window", "Real-time driver fatigue, microsleep, yawn, and distraction detection"),
    "live_camera": ("Live Camera & Detection", "Expanded webcam feed with MediaPipe landmark telemetry and temporal timers"),
    "settings": ("Detection Settings", "Configure EAR/MAR/head-pose thresholds, camera source, and audio alarms"),
    "event_logs": ("Event Logs", "Genuine safety events persisted to SQLite and CSV"),
    "session_summary": ("Session Summary", "Post-monitoring session reports and recorded alert history"),
    "model_info": ("Model & Dataset Information", "Machine learning pipeline, dataset integration, and genuine evaluation metrics"),
    "about": ("About Project", "Architecture, biometric formulas, and safety engineering overview"),
}


class MonitorWorker(QThread):
    """Background worker capturing real webcam frames, running MediaPipe & FatigueDetector."""

    frame_ready = Signal(object, object, float)  # bgr_frame, DetectionState, elapsed_sec
    camera_error = Signal(str)
    session_finished = Signal(float, float, object)  # duration_sec, avg_fps, last_state

    def __init__(
        self,
        settings: AppSettings,
        landmarker_path: Path,
        ml_bundle: Optional[dict],
    ) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._settings = settings
        self._landmarker_path = landmarker_path
        self._ml_bundle = ml_bundle
        self._detector = FatigueDetector(settings, ml_bundle)

    def update_settings(self, settings: AppSettings) -> None:
        with self._lock:
            self._settings = settings
            self._detector.update_settings(settings)

    def set_ml_bundle(self, bundle: Optional[dict]) -> None:
        with self._lock:
            self._ml_bundle = bundle
            self._detector.set_ml_bundle(bundle)

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        with self._lock:
            s = self._settings

        cam = CameraManager(
            camera_index=s.camera_index,
            width=s.camera_width,
            height=s.camera_height,
        )
        landmarker: Optional[FaceDetectorLandmarker] = None
        session_start = time.perf_counter()
        fps_samples: List[float] = []
        last_state: Optional[DetectionState] = None

        try:
            cam.open()
            landmarker = FaceDetectorLandmarker(self._landmarker_path, running_mode="VIDEO")
        except Exception as exc:
            cam.release()
            if landmarker is not None:
                landmarker.close()
            self.camera_error.emit(str(exc))
            return

        t_prev = time.perf_counter()
        fps_smooth = 0.0

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    cur_settings = self._settings

                ok, frame = cam.read_frame(mirror=cur_settings.mirror_camera)
                if not ok or frame is None:
                    self.camera_error.emit(
                        f"Camera stream interrupted on index {cur_settings.camera_index}. "
                        "Check physical connection or close conflicting apps."
                    )
                    break

                now_perf = time.perf_counter()
                dt = max(now_perf - t_prev, 1e-4)
                t_prev = now_perf
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
                fps_samples.append(inst_fps)

                ts_ms = int((now_perf - session_start) * 1000.0)
                feat = landmarker.extract(frame, timestamp_ms=ts_ms, return_landmarks=True)

                with self._lock:
                    state = self._detector.update(
                        feat=feat,
                        dt_sec=dt,
                        now_ts=time.time(),
                        fps=fps_smooth,
                    )
                last_state = state

                annotated = draw_landmarks_overlay(
                    frame,
                    feat,
                    draw_mesh_points=cur_settings.draw_landmarks,
                    draw_eye_mouth=cur_settings.draw_eye_mouth_contours,
                    draw_pose_indicator=cur_settings.draw_head_pose_axes,
                    status_label=state.status,
                )

                elapsed = now_perf - session_start
                self.frame_ready.emit(annotated, state, elapsed)

                # Yield slightly if capture runs way faster than target_fps
                frame_budget = 1.0 / max(10, cur_settings.target_fps)
                proc_time = time.perf_counter() - now_perf
                if proc_time < frame_budget:
                    time.sleep(min(0.015, frame_budget - proc_time))
        finally:
            cam.release()
            if landmarker is not None:
                landmarker.close()

        total_dur = max(0.0, time.perf_counter() - session_start)
        avg_fps = float(np.mean(fps_samples)) if fps_samples else 0.0
        self.session_finished.emit(total_dur, avg_fps, last_state)


class MainWindow(QMainWindow):
    """Primary PySide6 desktop window orchestrating all screens and subsystems."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Driver Fatigue & Distraction Safety Monitor")
        self.resize(1280, 780)
        self.setMinimumSize(940, 620)

        self.settings: AppSettings = load_settings()
        self.event_logger = EventLogger(DEFAULT_DB_PATH)
        self.alert_system = AlertSystem(
            DEFAULT_ASSETS_DIR,
            enabled=self.settings.audio_alerts_enabled,
            cooldown_sec=self.settings.alert_cooldown_sec,
        )
        self.ml_bundle = load_trained_model(DEFAULT_MODEL_PATH)

        self._worker: Optional[MonitorWorker] = None
        self._active_session_id: Optional[str] = None
        self._active_session_start_str: str = ""
        self._active_camera_info: str = ""
        self._available_cameras: List[CameraDeviceInfo] = []

        self._build_ui()
        self._apply_theme(self.settings.theme)
        self._refresh_cameras()

        # Live clock in top bar
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)

        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Collapsible Navigation Sidebar
        self.sidebar = CollapsibleSidebar(
            collapsed=self.settings.sidebar_collapsed,
            theme=self.settings.theme,
        )
        self.sidebar.page_selected.connect(self._switch_page)
        self.sidebar.theme_toggle_requested.connect(self._toggle_theme)
        self.sidebar.collapse_toggled.connect(self._on_sidebar_collapsed)
        outer.addWidget(self.sidebar)

        # Main right column (TopBar + QStackedWidget)
        right = QWidget()
        r_layout = QVBoxLayout(right)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(0)

        # Top Bar
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(62)
        t_layout = QHBoxLayout(topbar)
        t_layout.setContentsMargins(20, 8, 20, 8)

        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        self.lbl_page_title = QLabel(PAGE_META["monitoring"][0])
        self.lbl_page_title.setObjectName("PageTitle")
        self.lbl_page_sub = QLabel(PAGE_META["monitoring"][1])
        self.lbl_page_sub.setObjectName("PageSubtitle")
        title_box.addWidget(self.lbl_page_title)
        title_box.addWidget(self.lbl_page_sub)

        self.lbl_clock = QLabel()
        self.lbl_clock.setProperty("muted", True)
        self.lbl_clock.setStyleSheet("font-size: 13px; font-weight: 600;")

        t_layout.addLayout(title_box, 1)
        t_layout.addWidget(self.lbl_clock)
        r_layout.addWidget(topbar)

        # Stacked Pages
        self.stack = QStackedWidget()
        self.page_monitoring = MainMonitoringPage()
        self.page_live_camera = LiveCameraPage()
        self.page_settings = DetectionSettingsPage(self.settings)
        self.page_event_logs = EventLogsPage(self.event_logger)
        self.page_session_summary = SessionSummaryPage(self.event_logger, DEFAULT_REPORTS_DIR)
        self.page_model_info = ModelInfoPage(
            PROJECT_ROOT / "data",
            DEFAULT_MODEL_PATH,
            DEFAULT_LANDMARKER_PATH,
        )
        self.page_about = AboutProjectPage()

        self.pages_map = {
            "monitoring": self.page_monitoring,
            "live_camera": self.page_live_camera,
            "settings": self.page_settings,
            "event_logs": self.page_event_logs,
            "session_summary": self.page_session_summary,
            "model_info": self.page_model_info,
            "about": self.page_about,
        }
        for page in self.pages_map.values():
            self.stack.addWidget(page)

        r_layout.addWidget(self.stack, 1)
        outer.addWidget(right, 1)

        # Sync overlay toggles
        self.page_live_camera.sync_overlay_checks(
            self.settings.draw_landmarks,
            self.settings.draw_eye_mouth_contours,
            self.settings.draw_head_pose_axes,
        )

        # Wire page signals
        self.page_monitoring.start_requested.connect(self.start_monitoring)
        self.page_monitoring.stop_requested.connect(self.stop_monitoring)
        self.page_monitoring.refresh_cameras_requested.connect(self._refresh_cameras)
        self.page_monitoring.camera_changed.connect(self._on_camera_changed)
        self.page_monitoring.test_alarm_requested.connect(self._test_alarm)

        self.page_live_camera.start_requested.connect(self.start_monitoring)
        self.page_live_camera.stop_requested.connect(self.stop_monitoring)
        self.page_live_camera.overlay_changed.connect(self._on_overlay_changed)

        self.page_settings.settings_saved.connect(self._on_settings_saved)
        self.page_model_info.model_updated.connect(self._on_model_updated)

    def _update_clock(self) -> None:
        self.lbl_clock.setText(datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))

    def _switch_page(self, key: str) -> None:
        if key not in self.pages_map:
            return
        self.stack.setCurrentWidget(self.pages_map[key])
        title, sub = PAGE_META[key]
        self.lbl_page_title.setText(title)
        self.lbl_page_sub.setText(sub)

        if key == "event_logs":
            self.page_event_logs.refresh_logs()
        elif key == "session_summary":
            self.page_session_summary.refresh_sessions()
        elif key == "model_info":
            self.page_model_info.refresh_info()

    def _apply_theme(self, theme: str) -> None:
        self.settings.theme = theme
        self.setStyleSheet(build_stylesheet(theme))
        self.sidebar.update_theme_label(theme)

    def _toggle_theme(self) -> None:
        new_theme = "dark" if self.settings.theme == "light" else "light"
        self._apply_theme(new_theme)
        save_settings(self.settings)

    def _on_sidebar_collapsed(self, collapsed: bool) -> None:
        self.settings.sidebar_collapsed = collapsed
        save_settings(self.settings)

    def _refresh_cameras(self) -> None:
        self._available_cameras = enumerate_cameras(max_indices=5)
        self.page_monitoring.set_cameras(self._available_cameras, self.settings.camera_index)
        if not self._available_cameras:
            self.page_monitoring.video_widget.show_message(
                "No webcam detected during scan.\nConnect a laptop/USB camera and click Refresh.",
                is_error=False,
            )

    def _on_camera_changed(self, cam_index: int) -> None:
        self.settings.camera_index = cam_index
        self.page_settings.load_from_settings(self.settings)
        save_settings(self.settings)

    def _on_overlay_changed(self, mesh: bool, contours: bool, pose: bool) -> None:
        self.settings.draw_landmarks = mesh
        self.settings.draw_eye_mouth_contours = contours
        self.settings.draw_head_pose_axes = pose
        save_settings(self.settings)
        if self._worker is not None:
            self._worker.update_settings(self.settings)

    def _on_settings_saved(self, updated: AppSettings) -> None:
        self.settings = updated
        save_settings(self.settings)
        self.alert_system.configure(
            enabled=self.settings.audio_alerts_enabled,
            cooldown_sec=self.settings.alert_cooldown_sec,
        )
        if self._worker is not None:
            self._worker.update_settings(self.settings)

    def _on_model_updated(self) -> None:
        self.ml_bundle = load_trained_model(DEFAULT_MODEL_PATH)
        if self._worker is not None:
            self._worker.set_ml_bundle(self.ml_bundle)

    def _test_alarm(self) -> None:
        self.alert_system.test_alarm()

    def start_monitoring(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        if not DEFAULT_LANDMARKER_PATH.exists():
            msg = f"MediaPipe FaceLandmarker model is missing:\n{DEFAULT_LANDMARKER_PATH}"
            self.page_monitoring.video_widget.show_message(msg, is_error=True)
            self.page_live_camera.video_widget.show_message(msg, is_error=True)
            QMessageBox.critical(self, "Missing Model File", msg)
            return

        # Prepare real session tracking
        now = datetime.now()
        self._active_session_id = f"session_{now.strftime('%Y%m%d_%H%M%S')}"
        self._active_session_start_str = now.strftime("%Y-%m-%d %H:%M:%S")
        self._active_camera_info = f"Camera {self.settings.camera_index} ({self.settings.camera_width}x{self.settings.camera_height})"
        mode_str = (
            f"Hybrid ({self.ml_bundle.get('model_type', 'ML')} + Rule-Based)"
            if (self.ml_bundle and self.settings.use_ml_if_available)
            else "Rule-Based Baseline"
        )
        self.event_logger.start_session(
            self._active_session_id,
            self._active_session_start_str,
            self._active_camera_info,
            mode_str,
        )

        self.page_monitoring.set_running(True)
        self.page_live_camera.set_running(True)
        self.page_monitoring.status_banner.set_state(
            "Starting",
            f"Opening {self._active_camera_info}...",
            mode_str,
        )

        self._worker = MonitorWorker(
            self.settings,
            DEFAULT_LANDMARKER_PATH,
            self.ml_bundle,
        )
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.camera_error.connect(self._on_camera_error)
        self._worker.session_finished.connect(self._on_session_finished)
        self._worker.start()

    def stop_monitoring(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(3000)

    def _on_frame_ready(self, bgr_frame: np.ndarray, state: DetectionState, elapsed_sec: float) -> None:
        # Update video feeds on both monitoring pages
        self.page_monitoring.video_widget.show_frame(bgr_frame)
        self.page_live_camera.video_widget.show_frame(bgr_frame)

        # Update telemetry displays
        self.page_monitoring.update_state(state, elapsed_sec)
        self.page_live_camera.update_state(state)

        # Update sidebar status pill
        status_colors = {
            "Alert": "#22C55E",
            "Yawning": "#FBBF24",
            "Distracted": "#F59E0B",
            "Drowsy": "#EF4444",
            "Microsleep": "#EF4444",
            "No Face": "#94A3B8",
        }
        self.sidebar.update_status(state.status, status_colors.get(state.status, "#94A3B8"))

        # Trigger audio alarm on active warning states
        if state.status in ("Microsleep", "Drowsy", "Distracted", "Yawning"):
            self.alert_system.trigger(state.status)

        # Record real emitted events to SQLite + CSV
        if self._active_session_id and state.emitted_events:
            for ev in state.emitted_events:
                rec = self.event_logger.log_event(
                    self._active_session_id,
                    ev,
                    session_info=self._active_camera_info,
                )
                self.page_monitoring.append_event(rec)

    def _on_camera_error(self, error_msg: str) -> None:
        self.page_monitoring.video_widget.show_message(f"CAMERA ERROR\n\n{error_msg}", is_error=True)
        self.page_live_camera.video_widget.show_message(f"CAMERA ERROR\n\n{error_msg}", is_error=True)
        self.page_monitoring.status_banner.set_state("Error", error_msg, "Camera Unavailable")
        self.sidebar.update_status("Camera Error", "#EF4444")
        QMessageBox.critical(self, "Webcam Unavailable", error_msg)

    def _on_session_finished(
        self,
        duration_sec: float,
        avg_fps: float,
        last_state: Optional[DetectionState],
    ) -> None:
        self.page_monitoring.set_running(False)
        self.page_live_camera.set_running(False)
        self._worker = None

        if last_state is None and duration_sec < 0.3:
            # Camera failed to open; do not generate a bogus report
            self._active_session_id = None
            return

        self.sidebar.update_status("Stopped", "#94A3B8")
        self.page_monitoring.video_widget.show_message(
            "Monitoring stopped.\nSession report generated — view it in 'Session Summary'."
        )
        self.page_live_camera.video_widget.show_message(
            "Monitoring stopped.\nSession report generated — view it in 'Session Summary'."
        )
        self.page_monitoring.status_banner.set_state(
            "Stopped",
            "Monitoring stopped and session report saved locally.",
            last_state.detection_mode if last_state else "Rule-Based Baseline",
        )

        if self._active_session_id:
            session_events = self.event_logger.get_events(session_id=self._active_session_id, limit=5000)
            rec = SessionRecord(
                session_id=self._active_session_id,
                start_time=self._active_session_start_str,
                end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                duration_sec=round(duration_sec, 2),
                camera_info=self._active_camera_info,
                detection_mode=last_state.detection_mode if last_state else "Rule-Based Baseline",
                drowsiness_events=last_state.drowsiness_events if last_state else 0,
                yawning_events=last_state.yawn_events if last_state else 0,
                distraction_events=last_state.distraction_events if last_state else 0,
                microsleep_events=last_state.microsleep_events if last_state else 0,
                blink_count=last_state.blink_count if last_state else 0,
                average_fps=round(avg_fps, 2),
                report_path="",
            )
            report = generate_session_report(DEFAULT_REPORTS_DIR, rec, session_events)
            rec.report_path = report.txt_path
            self.event_logger.finish_session(rec)
            self.page_session_summary.show_report(report)
            self.page_event_logs.refresh_logs()
            self._active_session_id = None

    def closeEvent(self, event) -> None:
        self.stop_monitoring()
        self.alert_system.close()
        save_settings(self.settings)
        super().closeEvent(event)
