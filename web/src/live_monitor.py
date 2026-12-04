"""
Real-time Edge Deployment Application for Driver Fatigue & Distraction Monitoring.

Runs on webcam or video file using OpenCV + MediaPipe FaceLandmarker + Scikit-Learn SVM/RF
with sliding-window temporal feature aggregation and non-blocking cabin audio alerts.

Usage:
    python -m src.live_monitor --source 0
    python -m src.live_monitor --source data/raw/videos_sust_vbddd/sust_d_1.mp4 --save-out reports/demo_drowsy.mp4
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import joblib
import numpy as np

from src.audio_alert import CabinAudioAlert
from src.features import (
    DEFAULT_EAR_THRESHOLD,
    DEFAULT_MAR_THRESHOLD,
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    FacialFeatureExtractor,
    FrameFeatures,
)
from src.windowing import aggregate_window

CLASSES = ["Alert", "Drowsy", "Distracted"]
STATE_COLORS = {
    "Alert": (46, 204, 113),       # Green (BGR)
    "Drowsy": (59, 59, 235),       # Red (BGR)
    "Distracted": (0, 165, 255),   # Orange/Amber (BGR)
}
MOUTH_RING_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


def draw_hud(
    frame: np.ndarray,
    feat: FrameFeatures,
    state: str,
    probs: dict[str, float],
    perclos: float,
    fps: float,
    latency_ms: float,
    reason: str,
) -> np.ndarray:
    h, w = frame.shape[:2]
    color = STATE_COLORS.get(state, (200, 200, 200))

    # Draw facial contours when detected
    if feat.face_detected and feat.landmarks_px is not None:
        pts = feat.landmarks_px.astype(np.int32)
        for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
            cv2.polylines(frame, [pts[eye_idx]], isClosed=True, color=(0, 255, 255), thickness=1)
        cv2.polylines(frame, [pts[MOUTH_RING_IDX]], isClosed=True, color=(255, 200, 0), thickness=1)
        nose = tuple(pts[1])
        cv2.circle(frame, nose, 3, (0, 255, 0), -1)

    # Top status banner
    banner_h = 62
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (0, 0), (10, banner_h), color, -1)

    status_text = f"STATE: {state.upper()}"
    if state != "Alert":
        status_text += f"  [ALARM: {reason}]"
    cv2.putText(frame, status_text, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)

    prob_str = (
        f"P(Alert)={probs.get('Alert', 0.0):.2f}  "
        f"P(Drowsy)={probs.get('Drowsy', 0.0):.2f}  "
        f"P(Distracted)={probs.get('Distracted', 0.0):.2f}"
    )
    cv2.putText(frame, prob_str, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 230), 1, cv2.LINE_AA)

    # Bottom-left telemetry panel
    panel_w, panel_h = 275, 138
    y0 = max(banner_h + 6, h - panel_h - 10)
    ov2 = frame.copy()
    cv2.rectangle(ov2, (10, y0), (10 + panel_w, y0 + panel_h), (20, 24, 30), -1)
    cv2.addWeighted(ov2, 0.75, frame, 0.25, 0, frame)

    lines = [
        f"EAR: {feat.ear_mean:.3f}  (thr {DEFAULT_EAR_THRESHOLD:.2f})",
        f"MAR: {feat.mar:.3f}  (thr {DEFAULT_MAR_THRESHOLD:.2f})",
        f"Pose Pitch/Yaw: {feat.pitch:+.1f} / {feat.yaw:+.1f} deg",
        f"Window PERCLOS: {perclos * 100:.1f}%",
        f"FPS: {fps:.1f}  |  Infer: {latency_ms:.1f} ms",
    ]
    for i, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (18, y0 + 24 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

    if state != "Alert":
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), color, 4)

    return frame


def run_monitor(
    source: str | int,
    model_bundle_path: Path,
    landmarker_path: Path,
    assets_dir: Path,
    window_sec: float = 3.5,
    enable_audio: bool = True,
    headless: bool = False,
    save_out: Optional[Path] = None,
    max_frames: Optional[int] = None,
) -> dict:
    bundle = joblib.load(model_bundle_path)
    clf = bundle["pipeline"]
    class_names = list(bundle["class_names"])
    drowsy_thresh = float(bundle.get("drowsy_threshold", 0.35))
    distracted_thresh = float(bundle.get("distracted_threshold", 0.38))

    cap_src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0
    is_live = isinstance(cap_src, int)

    writer = None
    audio = CabinAudioAlert(assets_dir, cooldown_sec=2.2) if enable_audio else None
    window_buf: Deque[Tuple[float, FrameFeatures]] = collections.deque()

    state_counts = {c: 0 for c in CLASSES}
    latencies_ms: list[float] = []
    frame_idx = 0
    closed_streak_sec = 0.0
    missing_face_sec = 0.0
    last_ts = 0.0

    with FacialFeatureExtractor(landmarker_path, running_mode="VIDEO") as extractor:
        t_fps_prev = time.perf_counter()
        fps_smooth = src_fps

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            t_start = time.perf_counter()
            if is_live:
                ts_sec = t_start
                dt = max(ts_sec - last_ts, 1.0 / 60.0) if last_ts > 0 else 1.0 / src_fps
            else:
                ts_sec = float(frame_idx) / float(src_fps)
                dt = 1.0 / float(src_fps)
            last_ts = ts_sec

            ts_ms = int(frame_idx * (1000.0 / src_fps)) if not is_live else int(t_start * 1000)
            feat = extractor.extract(frame, timestamp_ms=ts_ms, return_landmarks=True)

            window_buf.append((ts_sec, feat))
            while window_buf and (ts_sec - window_buf[0][0]) > window_sec:
                window_buf.popleft()

            # Acute low-latency safety trackers
            if feat.face_detected:
                missing_face_sec = 0.0
                if feat.ear_mean < DEFAULT_EAR_THRESHOLD:
                    closed_streak_sec += dt
                else:
                    closed_streak_sec = 0.0
            else:
                missing_face_sec += dt
                closed_streak_sec = 0.0

            # Aggregate window & run SVM/RF inference
            win_feats = [f for _, f in window_buf]
            dur = max(window_buf[-1][0] - window_buf[0][0], 0.5) if len(window_buf) > 1 else 0.5
            x_win = aggregate_window(win_feats, window_duration_sec=dur).reshape(1, -1)

            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(x_win)[0]
                probs = {c: float(p) for c, p in zip(class_names, proba)}
            else:
                pred_cls = str(clf.predict(x_win)[0])
                probs = {c: (1.0 if c == pred_cls else 0.0) for c in class_names}

            # Safety-first decision logic prioritizing high Recall on Drowsy/Distracted
            perclos = float(x_win[0, 29])  # index 29 = perclos
            yawn_ratio = float(x_win[0, 32])

            state = "Alert"
            reason = ""
            if closed_streak_sec >= 1.1:
                state = "Drowsy"
                reason = "Microsleep (Eyes Closed)"
            elif missing_face_sec >= 1.8:
                state = "Distracted"
                reason = "Face/Gaze Off Road"
            elif probs.get("Drowsy", 0.0) >= drowsy_thresh or perclos >= 0.40 or yawn_ratio >= 0.35:
                state = "Drowsy"
                reason = "Yawning" if yawn_ratio >= 0.25 else "Fatigue / Eye Closure"
            elif probs.get("Distracted", 0.0) >= distracted_thresh:
                state = "Distracted"
                reason = "Phone / Head Off-Road"

            infer_ms = (time.perf_counter() - t_start) * 1000.0
            latencies_ms.append(infer_ms)
            state_counts[state] = state_counts.get(state, 0) + 1

            if state != "Alert" and audio is not None:
                audio.trigger(state)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - t_fps_prev, 1e-4)
            fps_smooth = 0.85 * fps_smooth + 0.15 * inst_fps
            t_fps_prev = now

            annotated = draw_hud(frame, feat, state, probs, perclos, fps_smooth, infer_ms, reason)

            if save_out is not None:
                if writer is None:
                    save_out.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(save_out), fourcc, min(src_fps, 30.0), (annotated.shape[1], annotated.shape[0])
                    )
                writer.write(annotated)

            if not headless:
                cv2.imshow("Driver Fatigue & Distraction Monitor (Press Q to Quit)", annotated)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break

            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    if audio is not None:
        audio.close()
    if not headless:
        cv2.destroyAllWindows()

    return {
        "frames_processed": frame_idx,
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "state_counts": state_counts,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Real-Time Driver Fatigue & Distraction Safety Monitor")
    parser.add_argument("--source", default="0", help="Webcam index (0) or path to video file")
    parser.add_argument("--model", type=Path, default=root / "models" / "driver_state_model.joblib")
    parser.add_argument("--landmarker", type=Path, default=root / "models" / "face_landmarker.task")
    parser.add_argument("--assets", type=Path, default=root / "assets")
    parser.add_argument("--window-sec", type=float, default=3.5)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save-out", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    summary = run_monitor(
        source=args.source,
        model_bundle_path=args.model,
        landmarker_path=args.landmarker,
        assets_dir=args.assets,
        window_sec=args.window_sec,
        enable_audio=not args.no_audio,
        headless=args.headless,
        save_out=args.save_out,
        max_frames=args.max_frames,
    )
    print("Run summary:", summary)


if __name__ == "__main__":
    main()
