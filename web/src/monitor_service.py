"""
Thread-safe real-time monitoring controller for the Flask web application.

Supports two genuine capture modes:
1. Local Camera Mode (OpenCV CameraManager -> background thread -> MJPEG /video_feed)
   Ideal when running on localhost on the user's Windows laptop.
2. Browser Camera Mode (getUserMedia frames -> POST /api/process_frame -> annotated JPEG + metrics)
   Ideal when deployed to a remote server (Docker, Render, Railway) that has no physical webcam.
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.alert_system import AlertSystem
from src.camera import CameraManager, enumerate_cameras
from src.event_logging import EventLogger, RecordedEvent, SessionRecord
from src.face_detection import FaceDetectorLandmarker, draw_landmarks_overlay
from src.fatigue_detection import DetectionState, FatigueDetector
from src.ml_pipeline import load_trained_model
from src.session_reporting import SessionReportData, format_duration, generate_session_report
from src.settings import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORTS_DIR,
    AppSettings,
    load_settings,
    save_settings,
)


class MonitorService:
    """Singleton-style service managing webcam/frame detection, logging, alerts, and reports."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.settings: AppSettings = load_settings()
        self.event_logger = EventLogger(DEFAULT_DB_PATH)
        self.alert_system = AlertSystem(
            DEFAULT_ASSETS_DIR,
            enabled=self.settings.audio_alerts_enabled,
            cooldown_sec=self.settings.alert_cooldown_sec,
        )
        self.ml_bundle = load_trained_model(DEFAULT_MODEL_PATH)

        self._detector = FatigueDetector(self.settings, self.ml_bundle)
        self._browser_landmarker: Optional[FaceDetectorLandmarker] = None

        self._running = False
        self._capture_mode = "local_camera"  # "local_camera" or "browser_camera"
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._active_session_id: Optional[str] = None
        self._active_session_start_str = ""
        self._active_camera_info = ""
        self._session_start_perf = 0.0
        self._fps_samples: List[float] = []
        self._fps_smooth = 0.0
        self._last_frame_perf = 0.0

        self._latest_jpeg: Optional[bytes] = None
        self._latest_state: Optional[DetectionState] = None
        self._recent_events: List[dict] = []
        self._last_error: Optional[str] = None
        self._last_report: Optional[SessionReportData] = None

    def get_cameras(self) -> List[dict]:
        devices = enumerate_cameras(max_indices=5)
        return [asdict(d) for d in devices]

    def get_settings_dict(self) -> dict:
        with self._lock:
            return asdict(self.settings)

    def update_settings(self, payload: dict) -> dict:
        with self._lock:
            valid_keys = {f.name for f in AppSettings.__dataclass_fields__.values()}
            for k, v in payload.items():
                if k in valid_keys:
                    setattr(self.settings, k, v)
            self.settings.validate()
            save_settings(self.settings)
            self._detector.update_settings(self.settings)
            self.alert_system.configure(
                enabled=self.settings.audio_alerts_enabled,
                cooldown_sec=self.settings.alert_cooldown_sec,
            )
            return asdict(self.settings)

    def reset_settings(self) -> dict:
        with self._lock:
            theme = self.settings.theme
            collapsed = self.settings.sidebar_collapsed
            self.settings = AppSettings(theme=theme, sidebar_collapsed=collapsed).validate()
            save_settings(self.settings)
            self._detector.update_settings(self.settings)
            self.alert_system.configure(
                enabled=self.settings.audio_alerts_enabled,
                cooldown_sec=self.settings.alert_cooldown_sec,
            )
            return asdict(self.settings)

    def reload_ml_model(self) -> None:
        with self._lock:
            self.ml_bundle = load_trained_model(DEFAULT_MODEL_PATH)
            self._detector.set_ml_bundle(self.ml_bundle)

    def _begin_session(self, mode: str, camera_info: str) -> None:
        now = datetime.now()
        self._active_session_id = f"session_{now.strftime('%Y%m%d_%H%M%S')}"
        self._active_session_start_str = now.strftime("%Y-%m-%d %H:%M:%S")
        self._active_camera_info = camera_info
        self._capture_mode = mode
        self._session_start_perf = time.perf_counter()
        self._last_frame_perf = self._session_start_perf
        self._fps_samples = []
        self._fps_smooth = 0.0
        self._recent_events = []
        self._last_error = None
        self._latest_jpeg = None
        self._latest_state = None
        self._detector.reset()

        mode_str = self._current_mode_label()
        self.event_logger.start_session(
            self._active_session_id,
            self._active_session_start_str,
            self._active_camera_info,
            mode_str,
        )

    def _current_mode_label(self) -> str:
        if self.ml_bundle and self.settings.use_ml_if_available:
            return f"Hybrid ({self.ml_bundle.get('model_type', 'ML')} + Rule-Based)"
        return "Rule-Based Baseline"

    def start(self, mode: str = "local_camera", camera_index: Optional[int] = None) -> Tuple[bool, str]:
        with self._lock:
            if self._running:
                return True, "Monitoring is already running."

            if not DEFAULT_LANDMARKER_PATH.exists():
                msg = f"MediaPipe FaceLandmarker model missing at {DEFAULT_LANDMARKER_PATH}"
                self._last_error = msg
                return False, msg

            if camera_index is not None:
                self.settings.camera_index = int(camera_index)
                save_settings(self.settings)

            if mode == "browser_camera":
                try:
                    self._browser_landmarker = FaceDetectorLandmarker(
                        DEFAULT_LANDMARKER_PATH, running_mode="VIDEO"
                    )
                except Exception as exc:
                    self._last_error = str(exc)
                    return False, str(exc)
                self._begin_session("browser_camera", "Browser Webcam (WebRTC)")
                self._running = True
                return True, "Browser camera monitoring started."

            # Local OpenCV camera mode: verify camera opens BEFORE returning success
            cam = CameraManager(
                camera_index=self.settings.camera_index,
                width=self.settings.camera_width,
                height=self.settings.camera_height,
            )
            try:
                cam.open()
                landmarker = FaceDetectorLandmarker(DEFAULT_LANDMARKER_PATH, running_mode="VIDEO")
            except Exception as exc:
                cam.release()
                self._last_error = str(exc)
                return False, str(exc)

            cam_info = f"Camera {self.settings.camera_index} ({self.settings.camera_width}x{self.settings.camera_height})"
            self._begin_session("local_camera", cam_info)
            self._stop_event.clear()
            self._running = True
            self._worker_thread = threading.Thread(
                target=self._local_camera_loop,
                args=(cam, landmarker),
                daemon=True,
            )
            self._worker_thread.start()
            return True, f"Started monitoring on {cam_info}."

    def _local_camera_loop(self, cam: CameraManager, landmarker: FaceDetectorLandmarker) -> None:
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    cur_s = self.settings
                ok, frame = cam.read_frame(mirror=cur_s.mirror_camera)
                if not ok or frame is None:
                    with self._lock:
                        self._last_error = (
                            f"Camera stream interrupted on index {cur_s.camera_index}. "
                            "Check webcam connection or permissions."
                        )
                        self._running = False
                    break

                self._process_bgr_frame(frame, landmarker, encode_jpeg=True)

                frame_budget = 1.0 / max(10, cur_s.target_fps)
                elapsed = time.perf_counter() - self._last_frame_perf
                if elapsed < frame_budget:
                    time.sleep(min(0.015, frame_budget - elapsed))
        finally:
            cam.release()
            landmarker.close()

    def _process_bgr_frame(
        self,
        frame: np.ndarray,
        landmarker: FaceDetectorLandmarker,
        encode_jpeg: bool = True,
    ) -> Tuple[Optional[bytes], DetectionState]:
        now_perf = time.perf_counter()
        with self._lock:
            dt = max(now_perf - self._last_frame_perf, 1e-4)
            self._last_frame_perf = now_perf
            inst_fps = 1.0 / dt
            self._fps_smooth = inst_fps if self._fps_smooth == 0.0 else (0.85 * self._fps_smooth + 0.15 * inst_fps)
            self._fps_samples.append(inst_fps)
            ts_ms = int((now_perf - self._session_start_perf) * 1000.0)
            cur_s = self.settings

        feat = landmarker.extract(frame, timestamp_ms=ts_ms, return_landmarks=True)

        with self._lock:
            state = self._detector.update(
                feat=feat,
                dt_sec=dt,
                now_ts=time.time(),
                fps=self._fps_smooth,
            )
            self._latest_state = state

            if state.emitted_events and self._active_session_id:
                for ev in state.emitted_events:
                    rec = self.event_logger.log_event(
                        self._active_session_id,
                        ev,
                        session_info=self._active_camera_info,
                    )
                    self._recent_events.insert(0, asdict(rec))
                    self._recent_events = self._recent_events[:40]

            if state.status in ("Microsleep", "Drowsy", "Distracted", "Yawning"):
                if self._capture_mode == "local_camera":
                    self.alert_system.trigger(state.status)

        annotated = draw_landmarks_overlay(
            frame,
            feat,
            draw_mesh_points=cur_s.draw_landmarks,
            draw_eye_mouth=cur_s.draw_eye_mouth_contours,
            draw_pose_indicator=cur_s.draw_head_pose_axes,
            status_label=state.status,
        )

        jpeg_bytes: Optional[bytes] = None
        if encode_jpeg:
            ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            if ok_enc:
                jpeg_bytes = buf.tobytes()
                with self._lock:
                    self._latest_jpeg = jpeg_bytes

        return jpeg_bytes, state

    def process_browser_frame(self, raw_image_bytes: bytes) -> Tuple[bool, dict]:
        """Decode an uploaded JPEG/PNG frame from browser webcam and run detection."""
        with self._lock:
            if not self._running or self._capture_mode != "browser_camera" or self._browser_landmarker is None:
                return False, {"error": "Browser camera session is not active."}
            landmarker = self._browser_landmarker

        arr = np.frombuffer(raw_image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return False, {"error": "Invalid video frame received."}

        if self.settings.mirror_camera:
            frame = cv2.flip(frame, 1)

        jpeg_bytes, _state = self._process_bgr_frame(frame, landmarker, encode_jpeg=True)
        payload = self.get_status_payload()
        if jpeg_bytes is not None:
            payload["annotated_frame_b64"] = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
        return True, payload

    def stop(self) -> Optional[SessionReportData]:
        worker: Optional[threading.Thread] = None
        with self._lock:
            was_running = self._running or self._active_session_id is not None
            self._running = False
            self._stop_event.set()
            worker = self._worker_thread
            self._worker_thread = None

        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)

        with self._lock:
            if self._browser_landmarker is not None:
                self._browser_landmarker.close()
                self._browser_landmarker = None

            if not was_running or not self._active_session_id:
                return None

            dur = max(0.0, time.perf_counter() - self._session_start_perf)
            avg_fps = float(np.mean(self._fps_samples)) if self._fps_samples else 0.0
            st = self._latest_state
            sid = self._active_session_id
            session_events = self.event_logger.get_events(session_id=sid, limit=5000)

            rec = SessionRecord(
                session_id=sid,
                start_time=self._active_session_start_str,
                end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                duration_sec=round(dur, 2),
                camera_info=self._active_camera_info,
                detection_mode=st.detection_mode if st else self._current_mode_label(),
                drowsiness_events=st.drowsiness_events if st else 0,
                yawning_events=st.yawn_events if st else 0,
                distraction_events=st.distraction_events if st else 0,
                microsleep_events=st.microsleep_events if st else 0,
                blink_count=st.blink_count if st else 0,
                average_fps=round(avg_fps, 2),
                report_path="",
            )
            report = generate_session_report(DEFAULT_REPORTS_DIR, rec, session_events)
            rec.report_path = report.txt_path
            self.event_logger.finish_session(rec)
            self._last_report = report
            self._active_session_id = None
            return report

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_status_payload(self) -> dict:
        with self._lock:
            elapsed = max(0.0, time.perf_counter() - self._session_start_perf) if self._running else 0.0
            st = self._latest_state
            if st is None:
                state_dict = {
                    "status": "Error" if self._last_error else ("Starting" if self._running else "Stopped"),
                    "severity": "HIGH" if self._last_error else "NORMAL",
                    "reason": self._last_error or ("Initializing camera..." if self._running else "Monitoring stopped"),
                    "ear": 0.0,
                    "ear_left": 0.0,
                    "ear_right": 0.0,
                    "mar": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "roll": 0.0,
                    "perclos": 0.0,
                    "fps": 0.0,
                    "face_detected": False,
                    "eyes_closed": False,
                    "yawning_active": False,
                    "distracted_active": False,
                    "blink_count": 0,
                    "blinks_per_min": 0.0,
                    "yawn_count": 0,
                    "prolonged_closure_count": 0,
                    "drowsiness_events": 0,
                    "microsleep_events": 0,
                    "distraction_events": 0,
                    "yawn_events": 0,
                    "total_events": 0,
                    "detection_mode": self._current_mode_label(),
                    "ml_probabilities": {},
                    "closed_streak_sec": 0.0,
                    "yawn_streak_sec": 0.0,
                    "distraction_streak_sec": 0.0,
                }
            else:
                state_dict = asdict(st)
                state_dict.pop("emitted_events", None)

            return {
                "running": self._running,
                "capture_mode": self._capture_mode,
                "session_id": self._active_session_id,
                "duration_sec": round(elapsed, 1),
                "duration_formatted": format_duration(elapsed),
                "error": self._last_error,
                "state": state_dict,
                "recent_events": self._recent_events[:20],
                "last_report": asdict(self._last_report) if self._last_report else None,
            }

    def analyze_video_file(self, video_path: Path) -> dict:
        """Analyze an uploaded MP4/AVI/MOV video file through MediaPipe + FatigueDetector."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open uploaded video file: {video_path.name}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 120.0:
            fps = 25.0
        dt = 1.0 / fps

        detector = FatigueDetector(self.settings, self.ml_bundle)
        sid = f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.event_logger.start_session(sid, start_str, f"Uploaded Video: {video_path.name}", self._current_mode_label())

        idx = 0
        last_state: Optional[DetectionState] = None
        base_epoch = time.time()
        try:
            with FaceDetectorLandmarker(DEFAULT_LANDMARKER_PATH, running_mode="VIDEO") as landmarker:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ts_ms = int(idx * (1000.0 / fps))
                    feat = landmarker.extract(frame, timestamp_ms=ts_ms, return_landmarks=False)
                    st = detector.update(feat, dt_sec=dt, now_ts=base_epoch + idx * dt, fps=fps)
                    last_state = st
                    for ev in st.emitted_events:
                        self.event_logger.log_event(sid, ev, session_info=f"Video: {video_path.name}")
                    idx += 1
        finally:
            cap.release()

        duration_sec = idx * dt
        events = self.event_logger.get_events(session_id=sid, limit=5000)
        rec = SessionRecord(
            session_id=sid,
            start_time=start_str,
            end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            duration_sec=round(duration_sec, 2),
            camera_info=f"Uploaded Video: {video_path.name}",
            detection_mode=last_state.detection_mode if last_state else self._current_mode_label(),
            drowsiness_events=last_state.drowsiness_events if last_state else 0,
            yawning_events=last_state.yawn_events if last_state else 0,
            distraction_events=last_state.distraction_events if last_state else 0,
            microsleep_events=last_state.microsleep_events if last_state else 0,
            blink_count=last_state.blink_count if last_state else 0,
            average_fps=round(fps, 2),
            report_path="",
        )
        report = generate_session_report(DEFAULT_REPORTS_DIR, rec, events)
        rec.report_path = report.txt_path
        self.event_logger.finish_session(rec)
        self._last_report = report
        return asdict(report)
