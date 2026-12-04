"""
Driver Fatigue & Distraction Safety Monitor — Deployable Flask Web Application.

Run locally on Windows:
    python app.py
or production WSGI (Waitress on Windows / Gunicorn on Linux/Docker):
    waitress-serve --host=0.0.0.0 --port=5000 app:app
    gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 4 app:app
"""

from __future__ import annotations

import atexit
import json
import os
import tempfile
import time
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
    stream_with_context,
)
from werkzeug.utils import secure_filename

from src.ml_pipeline import (
    extract_features_from_video_folder,
    inspect_datasets,
    load_trained_model,
    train_and_evaluate,
)
from src.monitor_service import MonitorService
from src.settings import (
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORTS_DIR,
    PROJECT_ROOT,
)

app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "templates"),
    static_folder=str(PROJECT_ROOT / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload

# Remote deployments should set REQUIRE_AUTH=1 and configure credentials.
# Localhost use remains frictionless by default.
AUTH_USERNAME = os.environ.get("AUTH_USERNAME", "").strip()
AUTH_PASSWORD = os.environ.get("AUTH_PASSWORD", "")
REQUIRE_AUTH = os.environ.get("REQUIRE_AUTH", "0").lower() in {"1", "true", "yes"}
if REQUIRE_AUTH and (not AUTH_USERNAME or not AUTH_PASSWORD):
    raise RuntimeError("REQUIRE_AUTH is enabled but AUTH_USERNAME/AUTH_PASSWORD are missing.")


@app.before_request
def require_remote_auth():
    if request.endpoint == "health" or not REQUIRE_AUTH:
        return None
    credentials = request.authorization
    if credentials and credentials.username == AUTH_USERNAME and credentials.password == AUTH_PASSWORD:
        return None
    return Response(
        "Sign in required.",
        401,
        {"WWW-Authenticate": 'Basic realm="Driver Safety Monitor"'},
    )

monitor_service = MonitorService()
atexit.register(monitor_service.stop)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "landmarker_present": DEFAULT_LANDMARKER_PATH.exists()})


@app.route("/api/cameras", methods=["GET"])
def api_cameras():
    return jsonify({"cameras": monitor_service.get_cameras()})


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(monitor_service.get_status_payload())


@app.route("/api/monitor/start", methods=["POST"])
def api_monitor_start():
    data = request.get_json(silent=True) or {}
    mode = str(data.get("mode", "local_camera"))
    cam_idx = data.get("camera_index")
    ok, msg = monitor_service.start(
        mode=mode,
        camera_index=int(cam_idx) if cam_idx is not None else None,
    )
    status_code = 200 if ok else 400
    return jsonify({"ok": ok, "message": msg, **monitor_service.get_status_payload()}), status_code


@app.route("/api/monitor/stop", methods=["POST"])
def api_monitor_stop():
    report = monitor_service.stop()
    return jsonify(
        {
            "ok": True,
            "message": "Monitoring stopped.",
            "report": asdict(report) if report else None,
            **monitor_service.get_status_payload(),
        }
    )


@app.route("/api/process_frame", methods=["POST"])
def api_process_frame():
    if "frame" in request.files:
        raw = request.files["frame"].read()
    else:
        raw = request.get_data()
    ok, payload = monitor_service.process_browser_frame(raw)
    return jsonify(payload), (200 if ok else 400)


@app.route("/api/analyze_video", methods=["POST"])
def api_analyze_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded."}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error": "Empty filename."}), 400

    suffix = Path(f.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp.name)
        tmp_path = Path(tmp.name)

    try:
        report = monitor_service.analyze_video_file(tmp_path)
        return jsonify({"ok": True, "report": report})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        tmp_path.unlink(missing_ok=True)


@app.route("/video_feed")
def video_feed():
    def generate():
        last_sent = None
        while monitor_service.get_status_payload()["running"]:
            frame_bytes = monitor_service.get_latest_jpeg()
            if frame_bytes is not None and frame_bytes is not last_sent:
                last_sent = frame_bytes
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            else:
                time.sleep(0.025)

    return Response(
        stream_with_context(generate()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/alert/test", methods=["POST"])
def api_test_alarm():
    triggered = monitor_service.alert_system.test_alarm()
    return jsonify({"ok": True, "server_audio_triggered": triggered})


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "GET":
        return jsonify(monitor_service.get_settings_dict())
    payload = request.get_json(silent=True) or {}
    updated = monitor_service.update_settings(payload)
    return jsonify({"ok": True, "settings": updated})


@app.route("/api/settings/reset", methods=["POST"])
def api_settings_reset():
    updated = monitor_service.reset_settings()
    return jsonify({"ok": True, "settings": updated})


@app.route("/api/events", methods=["GET"])
def api_events():
    severity = request.args.get("severity", "ALL")
    event_type = request.args.get("event_type", "ALL")
    session_id = request.args.get("session_id") or None
    events = monitor_service.event_logger.get_events(
        session_id=session_id,
        severity=severity,
        event_type=event_type,
        limit=500,
    )
    return jsonify({"events": [asdict(e) for e in events]})


@app.route("/api/events/clear", methods=["POST"])
def api_events_clear():
    monitor_service.event_logger.clear_all_events()
    return jsonify({"ok": True})


@app.route("/api/events/export", methods=["GET"])
def api_events_export():
    out = DEFAULT_REPORTS_DIR / "exported_safety_events.csv"
    monitor_service.event_logger.export_events_csv(out)
    return send_file(str(out), as_attachment=True, download_name="safety_events.csv")


@app.route("/api/sessions", methods=["GET"])
def api_sessions():
    sessions = monitor_service.event_logger.get_sessions(limit=100)
    return jsonify({"sessions": [asdict(s) for s in sessions]})


@app.route("/api/sessions/<session_id>", methods=["GET"])
def api_session_detail(session_id: str):
    sessions = monitor_service.event_logger.get_sessions(limit=200)
    match = next((s for s in sessions if s.session_id == session_id), None)
    if match is None:
        return jsonify({"error": "Session not found"}), 404
    events = list(reversed(monitor_service.event_logger.get_events(session_id=session_id, limit=2000)))
    return jsonify({"session": asdict(match), "events": [asdict(e) for e in events]})


@app.route("/api/sessions/<session_id>/download/<fmt>", methods=["GET"])
def api_session_download(session_id: str, fmt: str):
    safe_id = session_id.replace(":", "-")
    sessions_dir = DEFAULT_REPORTS_DIR / "sessions"
    mapping = {
        "txt": sessions_dir / f"{safe_id}.txt",
        "json": sessions_dir / f"{safe_id}.json",
        "csv": sessions_dir / f"{safe_id}_events.csv",
    }
    path = mapping.get(fmt.lower())
    if path is None or not path.exists():
        return jsonify({"error": "Report file not found"}), 404
    return send_file(str(path), as_attachment=True, download_name=path.name)


@app.route("/api/ml/status", methods=["GET"])
def api_ml_status():
    ds = inspect_datasets(PROJECT_ROOT / "data")
    bundle = load_trained_model(DEFAULT_MODEL_PATH)
    metrics_path = DEFAULT_MODEL_PATH.with_suffix(".metrics.json")
    metrics = None
    if bundle is not None and metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = None

    return jsonify(
        {
            "landmarker_ready": DEFAULT_LANDMARKER_PATH.exists(),
            "landmarker_name": DEFAULT_LANDMARKER_PATH.name,
            "model_loaded": bundle is not None,
            "model_info": {
                "model_type": bundle.get("model_type"),
                "trained_at": bundle.get("trained_at"),
                "class_names": bundle.get("class_names"),
            }
            if bundle
            else None,
            "dataset_status": asdict(ds),
            "evaluation": metrics,
        }
    )


@app.route("/api/ml/extract", methods=["POST"])
def api_ml_extract():
    data = request.get_json(silent=True) or {}
    folder = str(data.get("folder", "")).strip()
    if not folder:
        return jsonify({"ok": False, "error": "Provide a folder path under data/raw/"}), 400
    raw_root = (PROJECT_ROOT / "data" / "raw").resolve()
    vdir = Path(folder)
    if not vdir.is_absolute():
        vdir = PROJECT_ROOT / vdir
    vdir = vdir.resolve()
    if vdir != raw_root and raw_root not in vdir.parents:
        return jsonify({"ok": False, "error": "Dataset folder must be inside data/raw/."}), 400
    if not vdir.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {vdir}"}), 400

    uploaded_temp_folder = vdir.name.startswith("web_upload_")
    try:
        feats_path, _labels_path, count = extract_features_from_video_folder(
            vdir,
            DEFAULT_LANDMARKER_PATH,
            PROJECT_ROOT / "data" / "processed",
            vdir.name,
        )
        return jsonify({"ok": True, "windows_extracted": count, "features_path": str(feats_path)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        if uploaded_temp_folder:
            shutil.rmtree(vdir, ignore_errors=True)


@app.route("/api/ml/upload-videos", methods=["POST"])
def api_ml_upload_videos():
    """Store genuinely labeled video clips so the hosted ML workflow can train on user data."""
    uploads = [f for f in request.files.getlist("videos") if f and f.filename]
    if not uploads:
        return jsonify({"ok": False, "error": "Choose labeled video files to upload."}), 400
    if len(uploads) > 30:
        return jsonify({"ok": False, "error": "Upload up to 30 videos at a time."}), 400

    aliases = {
        "alert": "alert", "normal": "alert", "awake": "alert",
        "drowsy": "drowsy", "fatigue": "drowsy", "sleepy": "drowsy", "yawn": "drowsy",
        "distracted": "distracted", "phone": "distracted", "inattentive": "distracted",
    }
    allowed_ext = {".mp4", ".avi", ".mov", ".mkv"}
    raw_root = PROJECT_ROOT / "data" / "raw"
    upload_dir = raw_root / f"web_upload_{uuid.uuid4().hex[:12]}"
    upload_dir.mkdir(parents=True, exist_ok=False)
    total_bytes = 0
    saved_classes = set()

    try:
        for index, uploaded in enumerate(uploads, start=1):
            safe_name = secure_filename(uploaded.filename)
            suffix = Path(safe_name).suffix.lower()
            prefix = Path(safe_name).stem.split("_", 1)[0].lower()
            if suffix not in allowed_ext:
                raise ValueError(f"Unsupported file type for {safe_name}. Use MP4, AVI, MOV, or MKV.")
            if prefix not in aliases:
                raise ValueError(
                    f"Name each clip with a label prefix: alert_, drowsy_, or distracted_ (received {safe_name})."
                )

            label = aliases[prefix]
            destination = upload_dir / f"{label}_{index:03d}{suffix}"
            file_bytes = 0
            with destination.open("wb") as output:
                while True:
                    chunk = uploaded.stream.read(1024 * 1024)
                    if not chunk:
                        break
                    file_bytes += len(chunk)
                    total_bytes += len(chunk)
                    if file_bytes > 40 * 1024 * 1024 or total_bytes > 150 * 1024 * 1024:
                        raise ValueError("Each video must be under 40 MB and the upload under 150 MB.")
                    output.write(chunk)
            if file_bytes == 0:
                raise ValueError(f"The uploaded video {safe_name} is empty.")
            saved_classes.add(label)

        return jsonify({
            "ok": True,
            "folder": str(upload_dir.relative_to(PROJECT_ROOT)),
            "files_saved": len(uploads),
            "classes": sorted(saved_classes),
        })
    except Exception as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/ml/train", methods=["POST"])
def api_ml_train():
    data = request.get_json(silent=True) or {}
    algo = str(data.get("model_type", "rf"))
    try:
        metrics = train_and_evaluate(
            PROJECT_ROOT / "data" / "processed",
            DEFAULT_MODEL_PATH,
            model_type=algo,
        )
        monitor_service.reload_ml_model()
        return jsonify({"ok": True, "evaluation": asdict(metrics)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"\nDriver Fatigue & Distraction Safety Monitor running at: http://127.0.0.1:{port}\n")
    app.run(host=host, port=port, debug=False, threaded=True)
