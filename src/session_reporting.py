"""
Session report generator saving real monitoring session summaries locally (JSON + CSV + TXT).
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

from src.event_logging import RecordedEvent, SessionRecord


@dataclass
class SessionReportData:
    session_id: str
    start_time: str
    end_time: str
    duration_sec: float
    duration_formatted: str
    camera_info: str
    detection_mode: str
    drowsiness_events: int
    yawning_events: int
    distraction_events: int
    microsleep_events: int
    blink_count: int
    average_fps: float
    total_events: int
    events: List[dict]
    json_path: str = ""
    txt_path: str = ""
    csv_path: str = ""


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def generate_session_report(
    reports_dir: Path,
    session_record: SessionRecord,
    events: List[RecordedEvent],
) -> SessionReportData:
    """Generate and persist JSON, TXT, and CSV session reports locally."""
    sessions_dir = Path(reports_dir) / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    safe_id = session_record.session_id.replace(":", "-")
    json_path = sessions_dir / f"{safe_id}.json"
    txt_path = sessions_dir / f"{safe_id}.txt"
    csv_path = sessions_dir / f"{safe_id}_events.csv"

    ordered_events = list(reversed(events))  # chronological
    event_dicts = [asdict(ev) for ev in ordered_events]

    report = SessionReportData(
        session_id=session_record.session_id,
        start_time=session_record.start_time,
        end_time=session_record.end_time,
        duration_sec=round(session_record.duration_sec, 2),
        duration_formatted=format_duration(session_record.duration_sec),
        camera_info=session_record.camera_info,
        detection_mode=session_record.detection_mode,
        drowsiness_events=session_record.drowsiness_events,
        yawning_events=session_record.yawning_events,
        distraction_events=session_record.distraction_events,
        microsleep_events=session_record.microsleep_events,
        blink_count=session_record.blink_count,
        average_fps=round(session_record.average_fps, 2),
        total_events=len(ordered_events),
        events=event_dicts,
        json_path=str(json_path),
        txt_path=str(txt_path),
        csv_path=str(csv_path),
    )

    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    # Plain-text executive report
    lines = [
        "=" * 68,
        "DRIVER FATIGUE & DISTRACTION SAFETY MONITOR — SESSION REPORT",
        "=" * 68,
        f"Session ID          : {report.session_id}",
        f"Start Time          : {report.start_time}",
        f"End Time            : {report.end_time}",
        f"Session Duration    : {report.duration_formatted} ({report.duration_sec:.1f}s)",
        f"Camera Source       : {report.camera_info}",
        f"Detection Mode      : {report.detection_mode}",
        f"Average FPS         : {report.average_fps:.2f}",
        "-" * 68,
        "EVENT SUMMARY",
        "-" * 68,
        f"Total Drowsiness Events : {report.drowsiness_events}",
        f"Total Microsleep Events : {report.microsleep_events}",
        f"Total Yawning Events    : {report.yawning_events}",
        f"Total Distraction Events: {report.distraction_events}",
        f"Normal Blinks Counted   : {report.blink_count}",
        f"Recorded Alerts Logged  : {report.total_events}",
        "-" * 68,
        "RECORDED EVENT HISTORY",
        "-" * 68,
    ]
    if not ordered_events:
        lines.append("No fatigue or distraction events occurred during this session.")
    else:
        for ev in ordered_events:
            lines.append(
                f"[{ev.timestamp}] {ev.severity:<8} | {ev.event_type:<14} | "
                f"EAR={ev.ear:.3f} MAR={ev.mar:.3f} Yaw={ev.yaw:+.1f} Pitch={ev.pitch:+.1f} | "
                f"{ev.description}"
            )
    lines.append("=" * 68)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Session CSV of events
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "session_id",
                "timestamp",
                "event_type",
                "severity",
                "ear",
                "mar",
                "yaw",
                "pitch",
                "roll",
                "duration_sec",
                "description",
            ]
        )
        for ev in ordered_events:
            writer.writerow(
                [
                    ev.id,
                    ev.session_id,
                    ev.timestamp,
                    ev.event_type,
                    ev.severity,
                    ev.ear,
                    ev.mar,
                    ev.yaw,
                    ev.pitch,
                    ev.roll,
                    ev.duration_sec,
                    ev.description,
                ]
            )

    return report


def load_session_report(json_path: Path) -> SessionReportData:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return SessionReportData(**data)
