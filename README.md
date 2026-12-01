# Driver Fatigue & Distraction Safety Monitor

A real-time **Windows Desktop AI Application** built with **Python**, **PySide6**, **OpenCV**, **MediaPipe FaceLandmarker**, **NumPy**, **Scikit-Learn**, and **Pygame**.

It opens your laptop webcam, tracks 478 facial landmarks in real time, computes biometric geometric features (**EAR**, **MAR**, **3D Head Pose**, **PERCLOS**), applies a blink-safe temporal fatigue & distraction detection engine, plays audio/visual warnings, logs real events to **SQLite** and **CSV**, and generates post-session safety reports.

---

## Features

- **Native Desktop GUI (PySide6)**:
  - **Main Monitoring Window**: Camera selection, Start/Stop controls, prominent status banner, live landmark video feed, real-time KPI telemetry cards, and recent session alerts.
  - **Live Camera & Detection**: Expanded feed with toggleable overlays (Face Mesh, Eye/Mouth Contours, Head-Pose Vector), progress bars, temporal timers, and ML probabilities.
  - **Detection Settings**: Persistent configuration for EAR/MAR/Yaw/Pitch thresholds, blink vs prolonged closure/microsleep timings, camera resolution, and audio alert cooldowns.
  - **Event Logs**: Filterable SQLite + CSV log of genuine recorded events (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) with CSV export.
  - **Session Summary**: Automated local session reports (`.json`, `.txt`, `_events.csv`) with duration, event breakdown, average FPS, and event history.
  - **Model & Dataset Information**: Inspects local datasets & models transparently, extracts features from labeled video folders, and trains/evaluates **Random Forest** or **SVM (RBF)** classifiers.
  - **About Project**: Formulas, architecture, and safety logic documentation.
  - **Light & Dark Mode** (blue-white professional theme & automotive dark theme) + **Collapsible Sidebar**.

- **Blink-Safe Temporal Detection**:
  - Brief eye closures (`<= 0.35s` by default) are counted as **normal blinks** and do **not** falsely trigger drowsiness alarms.
  - Sustained eye closure triggers **Drowsiness** (`>= 0.85s`) and escalates to **CRITICAL Microsleep** (`>= 1.50s`).
  - Sustained mouth opening (`MAR >= 0.48` for `>= 0.80s`) detects **Yawning**.
  - Sustained head turning/tilting (`|Yaw| >= 22°`, `Pitch >= 15°` down / `<= -18°` up) or face absence triggers **Distraction**.

---

## Project Structure

```text
driver-fatigue-monitor/
├── main.py                      # PySide6 desktop application entry point
├── run.bat                      # Windows one-click launcher
├── requirements.txt             # Python dependencies
├── config/
│   └── settings.json            # Persisted user thresholds & UI settings
├── models/
│   └── face_landmarker.task     # MediaPipe FaceLandmarker model
├── assets/                      # Synthesized WAV alarm files
├── data/
│   ├── raw/                     # Raw video or image datasets
│   ├── processed/               # Extracted *_features.npy and *_labels.csv
│   └── safety_events.db         # SQLite event & session database
├── reports/
│   ├── events_log.csv           # Appended CSV log of genuine safety events
│   └── sessions/                # Per-session JSON, TXT, and CSV reports
└── src/
    ├── settings.py              # AppSettings dataclass & JSON persistence
    ├── camera.py                # Webcam enumeration & OpenCV CameraManager
    ├── face_detection.py        # MediaPipe FaceLandmarker & overlay drawing
    ├── feature_extraction.py    # EAR, MAR, solvePnP Head Pose (Yaw/Pitch/Roll)
    ├── windowing.py             # 37-dim FPS-invariant temporal window aggregation
    ├── fatigue_detection.py     # Blink-safe temporal state machine + ML scoring
    ├── alert_system.py          # Pygame / winsound non-blocking alarm system
    ├── event_logging.py         # SQLite + CSV event & session logger
    ├── session_reporting.py     # Local session summary report generator
    ├── ml_pipeline.py           # RF / SVM training, evaluation, and model loading
    ├── dataset.py               # Kaggle DMS & tyty28 DMD dataset loaders
    └── gui/
        ├── styles.py            # Blue-White Light Mode & Dark Mode stylesheets
        ├── sidebar.py           # Collapsible navigation rail
        ├── widgets.py           # VideoDisplayWidget, MetricCard, StatusBanner
        ├── main_window.py       # MainWindow + MonitorWorker (QThread)
        └── pages/               # All 7 application screens
```

---

## Installation & Running on Windows

1. **Activate the virtual environment** (or create one with Python 3.10–3.12):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies** (already installed if using the provided `.venv`):
   ```powershell
   pip install -r requirements.txt
   ```
3. **Launch the Desktop Application**:
   Double-click `run.bat` or run:
   ```powershell
   .\run.bat
   ```
   Or directly via Python:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

---

## Machine Learning & Dataset Integration

- By default, if no trained `.joblib` model is present in `models/`, the application clearly reports **"Rule-Based Baseline"** and uses geometric + temporal thresholds (it never pretends a trained model exists).
- To train a **Random Forest** or **SVM** classifier:
  1. Place labeled video clips (`alert_01.mp4`, `drowsy_01.mp4`, `distracted_01.mp4`, each >= 4 seconds) into a folder under `data/raw/<dataset_name>/`.
  2. Open the **Model & Dataset Info** screen inside the application.
  3. Click **Extract Features from Video Folder...** to generate `data/processed/<dataset_name>_features.npy` and `_labels.csv`.
  4. Select **Random Forest** or **SVM (RBF)** and click **Train & Evaluate on Processed Dataset**.
  5. Evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrix) are computed on a 20% held-out test split and saved alongside `models/fatigue_classifier.joblib`.
