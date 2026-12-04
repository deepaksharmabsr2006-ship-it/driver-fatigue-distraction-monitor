"""
Automated unit and Flask web API integration tests for Driver Fatigue & Distraction Safety Monitor.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app, monitor_service
from src.camera import CameraManager
from src.event_logging import EventLogger, SessionRecord
from src.face_detection import FaceDetectorLandmarker
from src.fatigue_detection import FatigueDetector
from src.feature_extraction import FrameFeatures, compute_ear, compute_mar
from src.ml_pipeline import load_trained_model, train_and_evaluate
from src.session_reporting import generate_session_report
from src.settings import DEFAULT_LANDMARKER_PATH, AppSettings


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


class TestWebSafetyMonitor(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def tearDown(self) -> None:
        monitor_service.stop()

    def test_pages_and_health_endpoint(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.get_json()["landmarker_present"])

        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        html = r_idx.get_data(as_text=True)
        self.assertIn("SafeDrive AI", html)
        self.assertIn("Main Monitoring", html)
        self.assertIn("Model &amp; Dataset Info", html)

    def test_settings_and_ml_status_endpoints(self) -> None:
        r_set = self.client.get("/api/settings")
        self.assertEqual(r_set.status_code, 200)
        self.assertIn("ear_threshold", r_set.get_json())

        r_ml = self.client.get("/api/ml/status")
        self.assertEqual(r_ml.status_code, 200)
        ml_json = r_ml.get_json()
        self.assertTrue(ml_json["landmarker_ready"])
        self.assertIn("dataset_status", ml_json)

    def test_unavailable_local_camera_returns_genuine_error(self) -> None:
        r = self.client.post(
            "/api/monitor/start",
            json={"mode": "local_camera", "camera_index": 99},
        )
        self.assertEqual(r.status_code, 400)
        data = r.get_json()
        self.assertFalse(data["ok"])
        self.assertIn("Unable to open webcam", data["message"])

    def test_browser_camera_frame_processing_and_session_report(self) -> None:
        r_start = self.client.post("/api/monitor/start", json={"mode": "browser_camera"})
        self.assertEqual(r_start.status_code, 200)
        self.assertTrue(r_start.get_json()["ok"])

        # Send a real encoded JPEG frame
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", blank)
        self.assertTrue(ok)
        r_frame = self.client.post(
            "/api/process_frame",
            data={"frame": (io.BytesIO(buf.tobytes()), "frame.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_frame.status_code, 200)
        pdata = r_frame.get_json()
        self.assertTrue(pdata["running"])
        self.assertIn("annotated_frame_b64", pdata)

        r_stop = self.client.post("/api/monitor/stop")
        self.assertEqual(r_stop.status_code, 200)
        sdata = r_stop.get_json()
        self.assertIsNotNone(sdata["report"])
        sid = sdata["report"]["session_id"]

        # Verify generated report files exist locally and are downloadable
        self.assertTrue(Path(sdata["report"]["txt_path"]).exists())
        self.assertTrue(Path(sdata["report"]["json_path"]).exists())
        r_dl = self.client.get(f"/api/sessions/{sid}/download/txt")
        self.assertEqual(r_dl.status_code, 200)
        r_dl.close()

        # Clean up test session report files & database rows so user starts clean
        for p_key in ("txt_path", "json_path", "csv_path"):
            Path(sdata["report"][p_key]).unlink(missing_ok=True)
        with monitor_service.event_logger._connect() as conn:
            conn.execute("DELETE FROM events WHERE session_id = ?", (sid,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))

    def test_ear_mar_and_temporal_fatigue_logic(self) -> None:
        pts = np.zeros((478, 2), dtype=np.float64)
        pts[33], pts[133] = [0.0, 50.0], [100.0, 50.0]
        pts[160], pts[144] = [30.0, 35.0], [30.0, 65.0]
        pts[158], pts[153] = [70.0, 35.0], [70.0, 65.0]
        self.assertAlmostEqual(compute_ear(pts, [33, 160, 158, 133, 153, 144]), 0.30, places=3)

        pts[61], pts[291] = [0.0, 200.0], [100.0, 200.0]
        for top, bot in [(82, 87), (13, 14), (312, 317)]:
            pts[top], pts[bot] = [50.0, 175.0], [50.0, 225.0]
        self.assertAlmostEqual(compute_mar(pts), 0.50, places=3)

        s = AppSettings(
            ear_threshold=0.21,
            blink_max_sec=0.35,
            prolonged_closure_sec=0.80,
            microsleep_sec=1.40,
            perclos_window_sec=1.50,
            mar_threshold=0.45,
            yawn_min_sec=0.60,
            yaw_threshold_deg=20.0,
            distraction_min_sec=0.80,
        )
        det = FatigueDetector(s)
        t = 1000.0

        # Brief 0.2s blink does NOT trigger drowsiness
        for _ in range(4):
            st = det.update(make_feat(ear=0.12), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            self.assertNotIn(st.status, ("Drowsy", "Microsleep"))
        st = det.update(make_feat(ear=0.30), dt_sec=0.05, now_ts=t, fps=20.0)
        self.assertEqual(st.blink_count, 1)
        self.assertEqual(st.drowsiness_events, 0)

        # Prolonged closure -> Drowsy -> Microsleep
        seen_drowsy, seen_microsleep = False, False
        for _ in range(32):
            st = det.update(make_feat(ear=0.10), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            seen_drowsy = seen_drowsy or (st.status == "Drowsy")
            seen_microsleep = seen_microsleep or (st.status == "Microsleep")
        self.assertTrue(seen_drowsy)
        self.assertTrue(seen_microsleep)

        for _ in range(35):
            det.update(make_feat(ear=0.30), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05

        # Yawning & Distraction
        seen_yawn = False
        for _ in range(16):
            st = det.update(make_feat(ear=0.30, mar=0.62), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            seen_yawn = seen_yawn or (st.status == "Yawning")
        self.assertTrue(seen_yawn)

        seen_dist = False
        for _ in range(20):
            st = det.update(make_feat(ear=0.30, mar=0.15, yaw=28.0), dt_sec=0.05, now_ts=t, fps=20.0)
            t += 0.05
            seen_dist = seen_dist or (st.status == "Distracted")
        self.assertTrue(seen_dist)

    def test_ml_pipeline_train_eval_save_load(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proc = tmp_path / "processed"
            proc.mkdir()
            rng = np.random.default_rng(42)
            X = np.vstack([
                rng.normal(0.3, 0.05, (30, 37)).astype(np.float32),
                rng.normal(0.8, 0.05, (30, 37)).astype(np.float32),
            ])
            y = ["Alert"] * 30 + ["Drowsy"] * 30
            np.save(proc / "unit_features.npy", X)
            pd.DataFrame({"index": range(60), "label": y}).to_csv(proc / "unit_labels.csv", index=False)

            svm_path = tmp_path / "svm.joblib"
            m_svm = train_and_evaluate(proc, svm_path, model_type="svm")
            self.assertGreaterEqual(m_svm.accuracy, 0.9)
            self.assertIsNotNone(load_trained_model(svm_path))

            rf_path = tmp_path / "rf.joblib"
            m_rf = train_and_evaluate(proc, rf_path, model_type="rf")
            self.assertGreaterEqual(m_rf.accuracy, 0.9)
            self.assertIsNotNone(load_trained_model(rf_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
