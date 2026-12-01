"""
Automated unit and PySide6 GUI integration tests for Driver Fatigue & Distraction Safety Monitor.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import CameraManager
from src.event_logging import EventLogger, SessionRecord
from src.face_detection import FaceDetectorLandmarker, draw_landmarks_overlay
from src.fatigue_detection import FatigueDetector
from src.feature_extraction import FrameFeatures, compute_ear, compute_mar
from src.ml_pipeline import load_trained_model, train_and_evaluate
from src.session_reporting import generate_session_report
from src.settings import DEFAULT_LANDMARKER_PATH, AppSettings, load_settings, save_settings


def make_feat(
    face_detected: bool = True,
    ear: float = 0.30,
    mar: float = 0.15,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
) -> FrameFeatures:
    return FrameFeatures(
        face_detected=face_detected,
        ear_left=ear,
        ear_right=ear,
        ear_mean=ear,
        ear_diff=0.0,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        nose_dx=0.0,
        nose_dy=0.1,
    )


class TestDesktopSafetyMonitor(unittest.TestCase):
    def test_settings_roundtrip_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            s = AppSettings(ear_threshold=0.02, theme="dark", sidebar_collapsed=True)
            save_settings(s, p)
            loaded = load_settings(p)
            self.assertEqual(loaded.ear_threshold, 0.10)  # clamped
            self.assertEqual(loaded.theme, "dark")
            self.assertTrue(loaded.sidebar_collapsed)

    def test_ear_and_mar_geometry(self) -> None:
        pts = np.zeros((478, 2), dtype=np.float64)
        # Eye indices [33, 160, 158, 133, 153, 144]: horizontal=100, vertical=30 -> EAR=0.30
        pts[33] = [0.0, 50.0]
        pts[133] = [100.0, 50.0]
        pts[160] = [30.0, 35.0]
        pts[144] = [30.0, 65.0]
        pts[158] = [70.0, 35.0]
        pts[153] = [70.0, 65.0]
        ear = compute_ear(pts, [33, 160, 158, 133, 153, 144])
        self.assertAlmostEqual(ear, 0.30, places=3)

        # Mouth: width=100, 3 vertical pairs=50 each -> MAR=0.50
        pts[61] = [0.0, 200.0]
        pts[291] = [100.0, 200.0]
        for top, bot in [(82, 87), (13, 14), (312, 317)]:
            pts[top] = [50.0, 175.0]
            pts[bot] = [50.0, 225.0]
        mar = compute_mar(pts)
        self.assertAlmostEqual(mar, 0.50, places=3)

    def test_blink_does_not_trigger_drowsiness(self) -> None:
        s = AppSettings(ear_threshold=0.21, blink_max_sec=0.35, prolonged_closure_sec=0.85)
        det = FatigueDetector(s)
        t = 1000.0
        # Open eyes
        for _ in range(5):
            st = det.update(make_feat(ear=0.30), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            self.assertEqual(st.status, "Alert")

        # Brief 0.20s blink (4 frames @ 20 FPS)
        for _ in range(4):
            st = det.update(make_feat(ear=0.12), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            self.assertNotIn(st.status, ("Drowsy", "Microsleep"))

        # Reopen eyes -> blink counted, zero drowsiness events
        st = det.update(make_feat(ear=0.30), dt_sec=0.05, now_ts=t, fps=20.0)
        self.assertEqual(st.blink_count, 1)
        self.assertEqual(st.drowsiness_events, 0)
        self.assertEqual(st.microsleep_events, 0)

    def test_prolonged_closure_microsleep_yawn_distraction(self) -> None:
        s = AppSettings(
            ear_threshold=0.21,
            prolonged_closure_sec=0.80,
            microsleep_sec=1.40,
            perclos_window_sec=1.50,
            mar_threshold=0.45,
            yawn_min_sec=0.60,
            yaw_threshold_deg=20.0,
            distraction_min_sec=0.80,
        )
        det = FatigueDetector(s)
        t = 2000.0

        # 1. Prolonged eye closure -> Drowsy, then Microsleep
        seen_drowsy = False
        seen_microsleep = False
        for _ in range(32):  # 1.6s
            st = det.update(make_feat(ear=0.10), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            if st.status == "Drowsy":
                seen_drowsy = True
            if st.status == "Microsleep":
                seen_microsleep = True
        self.assertTrue(seen_drowsy)
        self.assertTrue(seen_microsleep)
        self.assertGreaterEqual(det.drowsiness_events, 1)
        self.assertGreaterEqual(det.microsleep_events, 1)

        # Recover long enough for 1.5s PERCLOS window to clear
        for _ in range(35):
            det.update(make_feat(ear=0.31), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05

        # 2. Yawning
        seen_yawn = False
        for _ in range(16):  # 0.8s
            st = det.update(make_feat(ear=0.30, mar=0.62), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            if st.status == "Yawning":
                seen_yawn = True
        self.assertTrue(seen_yawn)
        self.assertEqual(det.yawn_events, 1)

        # Recover
        for _ in range(5):
            det.update(make_feat(ear=0.30, mar=0.15), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05

        # 3. Head-pose distraction
        seen_dist = False
        for _ in range(20):  # 1.0s
            st = det.update(make_feat(ear=0.30, yaw=28.0), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            if st.status == "Distracted":
                seen_dist = True
        self.assertTrue(seen_dist)
        self.assertEqual(det.distraction_events, 1)

    def test_mediapipe_landmarker_loads_and_runs_on_frame(self) -> None:
        self.assertTrue(DEFAULT_LANDMARKER_PATH.exists())
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        with FaceDetectorLandmarker(DEFAULT_LANDMARKER_PATH, running_mode="VIDEO") as fd:
            feat = fd.extract(blank, timestamp_ms=33)
            self.assertFalse(feat.face_detected)
            out = draw_landmarks_overlay(blank, feat)
            self.assertEqual(out.shape, blank.shape)

    def test_unavailable_camera_raises_genuine_error(self) -> None:
        cam = CameraManager(camera_index=99)
        with self.assertRaises(RuntimeError):
            cam.open()

    def test_event_logging_and_session_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            logger = EventLogger(tmp_path / "events.db", tmp_path / "events.csv")
            sid = "session_test_001"
            logger.start_session(sid, "2026-12-01 15:00:00", "Camera 0", "Rule-Based Baseline")

            det = FatigueDetector(AppSettings(prolonged_closure_sec=0.40, microsleep_sec=0.80))
            t = time.time()
            for i in range(20):
                st = det.update(make_feat(ear=0.10), dt_sec=0.05, now_ts=t + i * 0.05, fps=20.0)
                for ev in st.emitted_events:
                    logger.log_event(sid, ev, session_info="Camera 0")

            events = logger.get_events(session_id=sid)
            self.assertGreaterEqual(len(events), 1)

            rec = SessionRecord(
                session_id=sid,
                start_time="2026-12-01 15:00:00",
                end_time="2026-12-01 15:01:00",
                duration_sec=60.0,
                camera_info="Camera 0",
                detection_mode="Rule-Based Baseline",
                drowsiness_events=det.drowsiness_events,
                yawning_events=det.yawn_events,
                distraction_events=det.distraction_events,
                microsleep_events=det.microsleep_events,
                blink_count=det.blink_count,
                average_fps=20.0,
                report_path="",
            )
            report = generate_session_report(tmp_path / "reports", rec, events)
            self.assertTrue(Path(report.json_path).exists())
            self.assertTrue(Path(report.txt_path).exists())
            self.assertTrue(Path(report.csv_path).exists())

    def test_ml_pipeline_train_eval_save_load(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proc = tmp_path / "processed"
            proc.mkdir()
            rng = np.random.default_rng(42)
            X_alert = rng.normal(loc=0.3, scale=0.05, size=(30, 37)).astype(np.float32)
            X_drowsy = rng.normal(loc=0.8, scale=0.05, size=(30, 37)).astype(np.float32)
            X = np.vstack([X_alert, X_drowsy])
            y = ["Alert"] * 30 + ["Drowsy"] * 30
            np.save(proc / "unit_features.npy", X)
            pd.DataFrame({"index": range(60), "label": y}).to_csv(proc / "unit_labels.csv", index=False)

            model_path = tmp_path / "model.joblib"
            metrics = train_and_evaluate(proc, model_path, model_type="svm")
            self.assertGreaterEqual(metrics.accuracy, 0.9)
            bundle = load_trained_model(model_path)
            self.assertIsNotNone(bundle)
            self.assertIn("SVM", bundle["model_type"])

            rf_path = tmp_path / "rf_model.joblib"
            rf_metrics = train_and_evaluate(proc, rf_path, model_type="rf")
            self.assertGreaterEqual(rf_metrics.accuracy, 0.9)
            rf_bundle = load_trained_model(rf_path)
            self.assertIsNotNone(rf_bundle)
            self.assertIn("Random Forest", rf_bundle["model_type"])

    def test_pyside6_gui_all_pages_and_themes(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from src.gui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()

        # Verify all 7 pages exist and can be switched
        expected_pages = [
            "monitoring",
            "live_camera",
            "settings",
            "event_logs",
            "session_summary",
            "model_info",
            "about",
        ]
        for key in expected_pages:
            win._switch_page(key)
            self.assertIs(win.stack.currentWidget(), win.pages_map[key])

        # Verify light/dark theme toggle
        init_theme = win.settings.theme
        win._toggle_theme()
        self.assertNotEqual(win.settings.theme, init_theme)
        win._toggle_theme()
        self.assertEqual(win.settings.theme, init_theme)

        # Verify sidebar collapse toggle
        init_collapsed = win.sidebar._collapsed
        win.sidebar.toggle_collapse()
        self.assertNotEqual(win.sidebar._collapsed, init_collapsed)
        win.sidebar.toggle_collapse()

        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)
