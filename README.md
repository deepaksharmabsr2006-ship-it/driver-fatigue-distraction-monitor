# Driver Fatigue & Distraction Safety Monitor

A **localhost-hosted and cloud-deployable Python + Flask AI Web Application** using **OpenCV**, **MediaPipe FaceLandmarker**, **NumPy**, **Scikit-Learn**, **SQLite**, and **Pygame**.

Runs cleanly on `http://127.0.0.1:5000` with real laptop webcam capture (`OpenCV`), AND supports **Browser Webcam (`getUserMedia`)** + **Video File Upload Analysis** for remote cloud deployments (Render, Railway, Docker, Heroku).

---

## Key Features

- **Dual Capture Modes**:
  - **Local Laptop Webcam (OpenCV MJPEG Stream)**: Live webcam processing at `http://127.0.0.1:5000/video_feed` with real MediaPipe facial landmarks drawn on your face.
  - **Browser Webcam Mode (`getUserMedia`)**: Captures frames in the user's browser and sends them to `/api/process_frame` — works even when deployed to a remote cloud server without a physical camera.
  - **Recorded Video Analyzer**: Upload `.mp4`, `.avi`, or `.mov` clips to run full frame-by-frame detection and generate a session report.
- **Blink-Safe Temporal Fatigue Detection**:
  - **Eye Aspect Ratio (EAR)**, **Mouth Aspect Ratio (MAR)**, **3D Head Pose (Yaw, Pitch, Roll)**, and **PERCLOS**.
  - Brief closures (`<= 0.35s`) are counted as normal blinks and do **not** trigger drowsiness alarms.
  - Sustained closure triggers **Drowsiness** (`>= 0.85s`) and **CRITICAL Microsleep** (`>= 1.50s`).
  - Sustained mouth opening triggers **Yawning**; sustained head rotation or missing face triggers **Distraction**.
- **7 Full Views + Light/Dark Themes + Collapsible Sidebar**:
  - Main Monitoring Window, Live Camera & Detection, Detection Settings, Event Logs, Session Summary, Model & Dataset Info, About Project.
  - Professional **Blue-White Light Mode** (`#FFFFFF`, `#F4F8FC`, `#123B66`, `#2563EB`) and **Automotive Dark Mode** (`#0B1220`, `#111C2E`, `#162338`, `#3B82F6`).
- **Real Persistence & Reporting**:
  - Logs genuine events to **SQLite** (`data/safety_events.db`) and **CSV** (`reports/events_log.csv`).
  - Generates downloadable `.txt`, `.json`, and `.csv` session reports under `reports/sessions/`.
- **ML Training & Evaluation Pipeline**:
  - Extracts 37-dim temporal feature windows from labeled videos, trains **Random Forest** or **SVM (RBF)**, evaluates on a held-out split, and displays genuine metrics only after evaluation (defaults honestly to **Rule-Based Baseline** when no trained model exists).

---

## Running Locally on Windows (`localhost:5000`)

Double-click `run.bat`, or run in PowerShell:

```powershell
cd C:\Users\deepa\.gemini\antigravity\scratch\driver-fatigue-monitor
.\.venv\Scripts\python.exe main.py
```

Or serve with Waitress (production Windows WSGI):

```powershell
.\.venv\Scripts\waitress-serve --host=127.0.0.1 --port=5000 app:app
```

Open **`http://127.0.0.1:5000`** in your browser.

---

## Deploying to Cloud / Docker

### Option 1: Docker
```bash
docker build -t driver-safety-monitor .
docker run -p 5000:5000 driver-safety-monitor
```

### Option 2: Render / Railway / Heroku
- `Dockerfile`, `render.yaml`, and `Procfile` are included at the project root.
- On Render, connect this repository as a **Web Service (Docker)** or use `render.yaml` (`healthCheckPath: /health`).
- Note: Use **Browser Webcam (For Cloud Deployment)** or **Analyze Video File** when accessing a remote HTTPS deployment.
