"""
Temporal Driver Fatigue, Microsleep, Blink, Yawn, and Distraction Detection Engine.

Prevents single brief blinks from falsely triggering drowsiness by requiring
sustained duration thresholds and sliding-window PERCLOS evaluation.
Optionally blends predictions from a trained Scikit-Learn Random Forest / SVM model
when a verified model bundle is present.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from src.feature_extraction import FrameFeatures
from src.settings import AppSettings
from src.windowing import aggregate_window


@dataclass
class DetectionEvent:
    timestamp_epoch: float
    event_type: str      # Microsleep, Drowsiness, Prolonged Eye Closure, Yawning, Distraction
    severity: str        # CRITICAL, HIGH, MEDIUM, LOW
    description: str
    ear: float
    mar: float
    yaw: float
    pitch: float
    roll: float
    duration_sec: float = 0.0


@dataclass
class DetectionState:
    status: str = "Alert"             # Alert, Drowsy, Microsleep, Distracted, Yawning, No Face
    severity: str = "NORMAL"          # NORMAL, MEDIUM, HIGH, CRITICAL
    reason: str = "Driver attentive"
    ear: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    perclos: float = 0.0
    fps: float = 0.0
    face_detected: bool = False
    eyes_closed: bool = False
    yawning_active: bool = False
    distracted_active: bool = False

    # Counters
    blink_count: int = 0
    blinks_per_min: float = 0.0
    yawn_count: int = 0
    prolonged_closure_count: int = 0
    drowsiness_events: int = 0
    microsleep_events: int = 0
    distraction_events: int = 0
    yawn_events: int = 0
    total_events: int = 0

    # Detection engine metadata
    detection_mode: str = "Rule-Based Baseline"
    ml_probabilities: Dict[str, float] = field(default_factory=dict)
    closed_streak_sec: float = 0.0
    yawn_streak_sec: float = 0.0
    distraction_streak_sec: float = 0.0
    emitted_events: List[DetectionEvent] = field(default_factory=list)


class FatigueDetector:
    """
    Stateful temporal detector processing per-frame facial features.
    """

    def __init__(self, settings: AppSettings, ml_bundle: Optional[dict] = None) -> None:
        self.settings = settings
        self.ml_bundle = ml_bundle
        self.reset()

    def update_settings(self, settings: AppSettings) -> None:
        self.settings = settings

    def set_ml_bundle(self, ml_bundle: Optional[dict]) -> None:
        self.ml_bundle = ml_bundle

    def reset(self) -> None:
        self._window_buf: Deque[Tuple[float, FrameFeatures]] = collections.deque()
        self._blink_timestamps: Deque[float] = collections.deque()

        # Temporal trackers
        self._closed_streak_sec = 0.0
        self._was_eyes_closed = False
        self._yawn_streak_sec = 0.0
        self._yawn_episode_recorded = False
        self._prolonged_recorded = False
        self._microsleep_recorded = False
        self._drowsy_perclos_active = False
        self._distraction_streak_sec = 0.0
        self._distraction_recorded = False
        self._missing_face_sec = 0.0
        self._missing_face_recorded = False

        # Cooldowns per event type so logs stay clean and genuine
        self._last_event_ts: Dict[str, float] = {}

        # Cumulative counters
        self.blink_count = 0
        self.yawn_count = 0
        self.prolonged_closure_count = 0
        self.drowsiness_events = 0
        self.microsleep_events = 0
        self.distraction_events = 0
        self.yawn_events = 0
        self.total_events = 0

    def _can_emit(self, event_type: str, now_ts: float, min_gap_sec: float = 3.5) -> bool:
        last = self._last_event_ts.get(event_type, 0.0)
        if (now_ts - last) >= min_gap_sec:
            self._last_event_ts[event_type] = now_ts
            return True
        return False

    def _ml_predict(self, now_ts: float) -> Tuple[Optional[str], Dict[str, float]]:
        if (
            self.ml_bundle is None
            or not self.settings.use_ml_if_available
            or len(self._window_buf) < 8
        ):
            return None, {}

        pipeline = self.ml_bundle.get("pipeline") or self.ml_bundle.get("model")
        if pipeline is None:
            return None, {}

        win_feats = [f for _, f in self._window_buf]
        dur = max(self._window_buf[-1][0] - self._window_buf[0][0], 0.5)
        x_win = aggregate_window(
            win_feats,
            window_duration_sec=dur,
            ear_thresh=self.settings.ear_threshold,
            mar_thresh=self.settings.mar_threshold,
            pitch_down_thresh=self.settings.pitch_down_threshold_deg,
            yaw_thresh=self.settings.yaw_threshold_deg,
        ).reshape(1, -1)

        if "class_names" in self.ml_bundle:
            class_names = list(self.ml_bundle["class_names"])
        elif "class_to_idx" in self.ml_bundle:
            idx_to_class = {v: k for k, v in self.ml_bundle["class_to_idx"].items()}
            class_names = [idx_to_class[i] for i in sorted(idx_to_class)]
        elif hasattr(pipeline, "classes_"):
            class_names = [str(c) for c in pipeline.classes_]
        else:
            return None, {}

        probs: Dict[str, float] = {}
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(x_win)[0]
            probs = {str(c): float(p) for c, p in zip(class_names, proba)}
        else:
            pred = str(pipeline.predict(x_win)[0])
            probs = {str(c): (1.0 if str(c) == pred else 0.0) for c in class_names}

        best_cls = max(probs, key=probs.get) if probs else None
        return best_cls, probs

    def update(
        self,
        feat: FrameFeatures,
        dt_sec: float,
        now_ts: float,
        fps: float,
    ) -> DetectionState:
        """Process one frame's features and return full detection state + any new events."""
        dt = max(0.001, min(float(dt_sec), 0.5))
        s = self.settings
        emitted: List[DetectionEvent] = []

        # Maintain sliding window buffer for PERCLOS and ML
        self._window_buf.append((now_ts, feat))
        while self._window_buf and (now_ts - self._window_buf[0][0]) > s.perclos_window_sec:
            self._window_buf.popleft()

        valid_frames = [f for _, f in self._window_buf if f.face_detected]
        if valid_frames:
            closed_count = sum(1 for f in valid_frames if f.ear_mean < s.ear_threshold)
            perclos = float(closed_count) / float(len(valid_frames))
        else:
            perclos = 0.0

        eyes_closed = False
        yawning_active = False
        distracted_active = False

        if feat.face_detected:
            self._missing_face_sec = 0.0
            self._missing_face_recorded = False

            # 1. Eye Closure, Blink, Prolonged Closure & Microsleep
            eyes_closed = feat.ear_mean < s.ear_threshold
            if eyes_closed:
                self._closed_streak_sec += dt
                self._was_eyes_closed = True

                # Prolonged eye closure event
                if (
                    self._closed_streak_sec >= s.prolonged_closure_sec
                    and not self._prolonged_recorded
                ):
                    self._prolonged_recorded = True
                    self.prolonged_closure_count += 1
                    self.drowsiness_events += 1
                    self.total_events += 1
                    if self._can_emit("Drowsiness", now_ts, min_gap_sec=3.0):
                        emitted.append(
                            DetectionEvent(
                                timestamp_epoch=now_ts,
                                event_type="Drowsiness",
                                severity="HIGH",
                                description=f"Prolonged eye closure ({self._closed_streak_sec:.2f}s, EAR={feat.ear_mean:.3f})",
                                ear=feat.ear_mean,
                                mar=feat.mar,
                                yaw=feat.yaw,
                                pitch=feat.pitch,
                                roll=feat.roll,
                                duration_sec=self._closed_streak_sec,
                            )
                        )

                # Microsleep event (escalated severity)
                if (
                    self._closed_streak_sec >= s.microsleep_sec
                    and not self._microsleep_recorded
                ):
                    self._microsleep_recorded = True
                    self.microsleep_events += 1
                    self.total_events += 1
                    if self._can_emit("Microsleep", now_ts, min_gap_sec=2.5):
                        emitted.append(
                            DetectionEvent(
                                timestamp_epoch=now_ts,
                                event_type="Microsleep",
                                severity="CRITICAL",
                                description=f"Microsleep detected! Eyes closed for {self._closed_streak_sec:.2f}s (EAR={feat.ear_mean:.3f})",
                                ear=feat.ear_mean,
                                mar=feat.mar,
                                yaw=feat.yaw,
                                pitch=feat.pitch,
                                roll=feat.roll,
                                duration_sec=self._closed_streak_sec,
                            )
                        )
            else:
                # Eyes reopened: classify brief closure as a normal blink (NOT drowsiness)
                if self._was_eyes_closed and 0.03 <= self._closed_streak_sec <= s.blink_max_sec:
                    self.blink_count += 1
                    self._blink_timestamps.append(now_ts)
                self._closed_streak_sec = 0.0
                self._was_eyes_closed = False
                self._prolonged_recorded = False
                self._microsleep_recorded = False

            # Blink rate over trailing 60s
            while self._blink_timestamps and (now_ts - self._blink_timestamps[0]) > 60.0:
                self._blink_timestamps.popleft()
            blinks_per_min = float(len(self._blink_timestamps))

            # 2. Yawning detection (sustained MAR above threshold)
            if feat.mar >= s.mar_threshold:
                self._yawn_streak_sec += dt
                if self._yawn_streak_sec >= s.yawn_min_sec:
                    yawning_active = True
                    if not self._yawn_episode_recorded:
                        self._yawn_episode_recorded = True
                        self.yawn_count += 1
                        self.yawn_events += 1
                        self.total_events += 1
                        if self._can_emit("Yawning", now_ts, min_gap_sec=4.0):
                            emitted.append(
                                DetectionEvent(
                                    timestamp_epoch=now_ts,
                                    event_type="Yawning",
                                    severity="MEDIUM",
                                    description=f"Yawn detected (MAR={feat.mar:.3f}, duration={self._yawn_streak_sec:.2f}s)",
                                    ear=feat.ear_mean,
                                    mar=feat.mar,
                                    yaw=feat.yaw,
                                    pitch=feat.pitch,
                                    roll=feat.roll,
                                    duration_sec=self._yawn_streak_sec,
                                )
                            )
            else:
                self._yawn_streak_sec = 0.0
                self._yawn_episode_recorded = False

            # 3. Head-pose distraction detection
            pose_away = (
                abs(feat.yaw) >= s.yaw_threshold_deg
                or feat.pitch >= s.pitch_down_threshold_deg
                or feat.pitch <= -s.pitch_up_threshold_deg
            )
            if pose_away:
                self._distraction_streak_sec += dt
                if self._distraction_streak_sec >= s.distraction_min_sec:
                    distracted_active = True
                    if not self._distraction_recorded:
                        self._distraction_recorded = True
                        self.distraction_events += 1
                        self.total_events += 1
                        if self._can_emit("Distraction", now_ts, min_gap_sec=3.5):
                            emitted.append(
                                DetectionEvent(
                                    timestamp_epoch=now_ts,
                                    event_type="Distraction",
                                    severity="HIGH",
                                    description=(
                                        f"Head off-road distraction (Yaw={feat.yaw:+.1f}°, "
                                        f"Pitch={feat.pitch:+.1f}°, {self._distraction_streak_sec:.2f}s)"
                                    ),
                                    ear=feat.ear_mean,
                                    mar=feat.mar,
                                    yaw=feat.yaw,
                                    pitch=feat.pitch,
                                    roll=feat.roll,
                                    duration_sec=self._distraction_streak_sec,
                                )
                            )
            else:
                self._distraction_streak_sec = 0.0
                self._distraction_recorded = False

            # 4. Sustained PERCLOS drowsiness check (when enough window samples exist)
            if len(valid_frames) >= 15 and perclos >= s.perclos_drowsy_threshold:
                if not self._drowsy_perclos_active:
                    self._drowsy_perclos_active = True
                    self.drowsiness_events += 1
                    self.total_events += 1
                    if self._can_emit("Drowsiness", now_ts, min_gap_sec=5.0):
                        emitted.append(
                            DetectionEvent(
                                timestamp_epoch=now_ts,
                                event_type="Drowsiness",
                                severity="HIGH",
                                description=f"High PERCLOS fatigue index ({perclos * 100:.1f}% eye closure)",
                                ear=feat.ear_mean,
                                mar=feat.mar,
                                yaw=feat.yaw,
                                pitch=feat.pitch,
                                roll=feat.roll,
                                duration_sec=s.perclos_window_sec,
                            )
                        )
            elif perclos < (s.perclos_drowsy_threshold * 0.6):
                self._drowsy_perclos_active = False

        else:
            # Face not detected — reset active streaks and monitor sustained face absence
            self._closed_streak_sec = 0.0
            self._was_eyes_closed = False
            self._yawn_streak_sec = 0.0
            self._yawn_episode_recorded = False
            self._prolonged_recorded = False
            self._microsleep_recorded = False
            self._distraction_streak_sec = 0.0
            self._distraction_recorded = False

            self._missing_face_sec += dt
            while self._blink_timestamps and (now_ts - self._blink_timestamps[0]) > 60.0:
                self._blink_timestamps.popleft()
            blinks_per_min = float(len(self._blink_timestamps))

            if self._missing_face_sec >= s.missing_face_distraction_sec:
                distracted_active = True
                if not self._missing_face_recorded:
                    self._missing_face_recorded = True
                    self.distraction_events += 1
                    self.total_events += 1
                    if self._can_emit("Distraction", now_ts, min_gap_sec=4.0):
                        emitted.append(
                            DetectionEvent(
                                timestamp_epoch=now_ts,
                                event_type="Distraction",
                                severity="HIGH",
                                description=f"Face out of camera view for {self._missing_face_sec:.1f}s",
                                ear=0.0,
                                mar=0.0,
                                yaw=0.0,
                                pitch=0.0,
                                roll=0.0,
                                duration_sec=self._missing_face_sec,
                            )
                        )

        # Optional ML model prediction (only if trained model exists & enabled)
        ml_cls, ml_probs = self._ml_predict(now_ts)
        has_ml = bool(ml_probs)
        mode_str = "Hybrid (Trained ML + Rule-Based)" if has_ml else "Rule-Based Baseline"

        # Determine unified overall driver status (prioritized by safety severity)
        status = "Alert"
        severity = "NORMAL"
        reason = "Driver attentive — eyes open, gaze forward"

        if self._microsleep_recorded or self._closed_streak_sec >= s.microsleep_sec:
            status = "Microsleep"
            severity = "CRITICAL"
            reason = f"CRITICAL: Microsleep ({self._closed_streak_sec:.1f}s eyes closed)"
        elif self._prolonged_recorded or self._closed_streak_sec >= s.prolonged_closure_sec:
            status = "Drowsy"
            severity = "HIGH"
            reason = f"Prolonged eye closure ({self._closed_streak_sec:.1f}s)"
        elif self._drowsy_perclos_active:
            status = "Drowsy"
            severity = "HIGH"
            reason = f"High PERCLOS fatigue ({perclos * 100:.0f}%)"
        elif distracted_active:
            status = "Distracted"
            severity = "HIGH"
            if not feat.face_detected:
                reason = f"Face not visible ({self._missing_face_sec:.1f}s)"
            else:
                reason = f"Head pose off-road (Yaw {feat.yaw:+.0f}°, Pitch {feat.pitch:+.0f}°)"
        elif yawning_active:
            status = "Yawning"
            severity = "MEDIUM"
            reason = f"Yawning detected (MAR {feat.mar:.2f})"
        elif has_ml:
            drowsy_p = ml_probs.get("Drowsy", ml_probs.get("drowsy", 0.0))
            dist_p = ml_probs.get("Distracted", ml_probs.get("distracted", ml_probs.get("phone", 0.0)))
            if drowsy_p >= s.ml_drowsy_prob_threshold:
                status = "Drowsy"
                severity = "HIGH"
                reason = f"ML classifier detected drowsiness ({drowsy_p * 100:.0f}%)"
            elif dist_p >= s.ml_distracted_prob_threshold:
                status = "Distracted"
                severity = "HIGH"
                reason = f"ML classifier detected distraction ({dist_p * 100:.0f}%)"
        elif not feat.face_detected:
            status = "No Face"
            severity = "LOW"
            reason = "Searching for driver face in camera frame..."

        return DetectionState(
            status=status,
            severity=severity,
            reason=reason,
            ear=feat.ear_mean,
            ear_left=feat.ear_left,
            ear_right=feat.ear_right,
            mar=feat.mar,
            pitch=feat.pitch,
            yaw=feat.yaw,
            roll=feat.roll,
            perclos=perclos,
            fps=fps,
            face_detected=feat.face_detected,
            eyes_closed=eyes_closed,
            yawning_active=yawning_active,
            distracted_active=distracted_active,
            blink_count=self.blink_count,
            blinks_per_min=blinks_per_min,
            yawn_count=self.yawn_count,
            prolonged_closure_count=self.prolonged_closure_count,
            drowsiness_events=self.drowsiness_events,
            microsleep_events=self.microsleep_events,
            distraction_events=self.distraction_events,
            yawn_events=self.yawn_events,
            total_events=self.total_events,
            detection_mode=mode_str,
            ml_probabilities=ml_probs,
            closed_streak_sec=self._closed_streak_sec,
            yawn_streak_sec=self._yawn_streak_sec,
            distraction_streak_sec=self._distraction_streak_sec,
            emitted_events=emitted,
        )
