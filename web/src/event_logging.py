"""
Real event recording using SQLite (data/safety_events.db) and CSV export.
Only records genuine detection events and real monitoring sessions — never fake entries.
"""

from __future__ import annotations

import csv
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional

from src.fatigue_detection import DetectionEvent


@dataclass
class RecordedEvent:
    id: int
    session_id: str
    timestamp: str
    event_type: str
    severity: str
    ear: float
    mar: float
    yaw: float
    pitch: float
    roll: float
    duration_sec: float
    description: str
    session_info: str


@dataclass
class SessionRecord:
    session_id: str
    start_time: str
    end_time: str
    duration_sec: float
    camera_info: str
    detection_mode: str
    drowsiness_events: int
    yawning_events: int
    distraction_events: int
    microsleep_events: int
    blink_count: int
    average_fps: float
    report_path: str


class EventLogger:
    """Thread-safe SQLite + CSV event logger."""

    def __init__(self, db_path: Path, csv_log_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_log_path = Path(csv_log_path) if csv_log_path else (
            self.db_path.parent.parent / "reports" / "events_log.csv"
        )
        self.csv_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    start_time TEXT NOT NULL,
                    end_time TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    camera_info TEXT DEFAULT '',
                    detection_mode TEXT DEFAULT '',
                    drowsiness_events INTEGER DEFAULT 0,
                    yawning_events INTEGER DEFAULT 0,
                    distraction_events INTEGER DEFAULT 0,
                    microsleep_events INTEGER DEFAULT 0,
                    blink_count INTEGER DEFAULT 0,
                    average_fps REAL DEFAULT 0.0,
                    report_path TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    ear REAL DEFAULT 0.0,
                    mar REAL DEFAULT 0.0,
                    yaw REAL DEFAULT 0.0,
                    pitch REAL DEFAULT 0.0,
                    roll REAL DEFAULT 0.0,
                    duration_sec REAL DEFAULT 0.0,
                    description TEXT DEFAULT '',
                    session_info TEXT DEFAULT '',
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
                """
            )
            conn.commit()

    def start_session(
        self,
        session_id: str,
        start_time_iso: str,
        camera_info: str,
        detection_mode: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions
                (session_id, start_time, camera_info, detection_mode)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, start_time_iso, camera_info, detection_mode),
            )
            conn.commit()

    def finish_session(self, record: SessionRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions SET
                    end_time = ?,
                    duration_sec = ?,
                    camera_info = ?,
                    detection_mode = ?,
                    drowsiness_events = ?,
                    yawning_events = ?,
                    distraction_events = ?,
                    microsleep_events = ?,
                    blink_count = ?,
                    average_fps = ?,
                    report_path = ?
                WHERE session_id = ?
                """,
                (
                    record.end_time,
                    record.duration_sec,
                    record.camera_info,
                    record.detection_mode,
                    record.drowsiness_events,
                    record.yawning_events,
                    record.distraction_events,
                    record.microsleep_events,
                    record.blink_count,
                    record.average_fps,
                    record.report_path,
                    record.session_id,
                ),
            )
            conn.commit()

    def log_event(
        self,
        session_id: str,
        event: DetectionEvent,
        session_info: str = "",
    ) -> RecordedEvent:
        ts_str = datetime.fromtimestamp(event.timestamp_epoch).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events
                (session_id, timestamp, event_type, severity, ear, mar, yaw, pitch, roll, duration_sec, description, session_info)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    ts_str,
                    event.event_type,
                    event.severity,
                    round(event.ear, 4),
                    round(event.mar, 4),
                    round(event.yaw, 2),
                    round(event.pitch, 2),
                    round(event.roll, 2),
                    round(event.duration_sec, 2),
                    event.description,
                    session_info,
                ),
            )
            event_id = int(cur.lastrowid or 0)
            conn.commit()

        rec = RecordedEvent(
            id=event_id,
            session_id=session_id,
            timestamp=ts_str,
            event_type=event.event_type,
            severity=event.severity,
            ear=round(event.ear, 4),
            mar=round(event.mar, 4),
            yaw=round(event.yaw, 2),
            pitch=round(event.pitch, 2),
            roll=round(event.roll, 2),
            duration_sec=round(event.duration_sec, 2),
            description=event.description,
            session_info=session_info,
        )
        self._append_csv(rec)
        return rec

    def _append_csv(self, rec: RecordedEvent) -> None:
        write_header = not self.csv_log_path.exists() or self.csv_log_path.stat().st_size == 0
        with open(self.csv_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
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
                        "session_info",
                    ]
                )
            writer.writerow(
                [
                    rec.id,
                    rec.session_id,
                    rec.timestamp,
                    rec.event_type,
                    rec.severity,
                    rec.ear,
                    rec.mar,
                    rec.yaw,
                    rec.pitch,
                    rec.roll,
                    rec.duration_sec,
                    rec.description,
                    rec.session_info,
                ]
            )

    def get_events(
        self,
        session_id: Optional[str] = None,
        severity: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 500,
    ) -> List[RecordedEvent]:
        clauses: List[str] = []
        params: List[object] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if severity and severity != "ALL":
            clauses.append("severity = ?")
            params.append(severity)
        if event_type and event_type != "ALL":
            clauses.append("event_type = ?")
            params.append(event_type)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, session_id, timestamp, event_type, severity,
                   ear, mar, yaw, pitch, roll, duration_sec, description, session_info
            FROM events
            {where}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [RecordedEvent(*row) for row in rows]

    def get_sessions(self, limit: int = 100) -> List[SessionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, start_time, end_time, duration_sec, camera_info,
                       detection_mode, drowsiness_events, yawning_events,
                       distraction_events, microsleep_events, blink_count,
                       average_fps, report_path
                FROM sessions
                ORDER BY start_time DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [SessionRecord(*row) for row in rows]

    def clear_all_events(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM events")
            conn.commit()
        if self.csv_log_path.exists():
            self.csv_log_path.unlink(missing_ok=True)

    def export_events_csv(self, output_path: Path, session_id: Optional[str] = None) -> Path:
        events = self.get_events(session_id=session_id, limit=10000)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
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
                    "session_info",
                ]
            )
            for rec in reversed(events):
                writer.writerow(
                    [
                        rec.id,
                        rec.session_id,
                        rec.timestamp,
                        rec.event_type,
                        rec.severity,
                        rec.ear,
                        rec.mar,
                        rec.yaw,
                        rec.pitch,
                        rec.roll,
                        rec.duration_sec,
                        rec.description,
                        rec.session_info,
                    ]
                )
        return output_path
