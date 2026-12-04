# Driver Fatigue & Distraction Safety Monitor

A local-first Python application for exploring driver fatigue and distraction detection. It uses OpenCV and MediaPipe facial landmarks to estimate eye closure, yawning, head pose, and related events. The included model pipeline supports training a Random Forest or SVM from labeled video data.

## Run on Windows

1. Install Python 3.11 or 3.12.
2. Double-click `run.bat`. On first launch it creates a private environment and installs the packages.
3. Open `http://127.0.0.1:5000` if a browser does not open automatically.
4. Allow camera access in the browser, then select Browser Camera mode. Keep the app on this computer for live monitoring.

To stop, close the command window. Logs and settings are stored locally in `data/`, `reports/`, and `config/`.

## Run with Docker

```sh
docker build -t driver-safety-monitor .
docker run --rm -p 127.0.0.1:5000:5000 driver-safety-monitor
```

Then open `http://127.0.0.1:5000`. The loopback-only port mapping keeps this example local to the computer.

## Remote hosting

A Render Blueprint is included in `render.yaml`. Remote browser camera access requires HTTPS and camera permission. The browser sends camera frames to the server for processing, so only use remote hosting with a service and network you trust.

Before exposing a deployment publicly, set these environment variables in the hosting dashboard:

- `AUTH_USERNAME`: a unique account name
- `AUTH_PASSWORD`: a long, unique password
- `REQUIRE_AUTH`: `1`

The app applies HTTP Basic Authentication to the interface and API; `/health` remains available to the hosting platform. Use HTTPS, keep credentials private, and use a single worker because the monitor keeps in-memory camera/session state. Configure persistent storage if event history must survive service restarts. Do not use a public deployment for real driver monitoring unless access, privacy, and data retention have been reviewed.

## Detection limits

This is a student prototype and research aid, not a certified driver-safety or medical device. It can miss events or raise false alarms; lighting, camera placement, eyewear, and individual differences affect results. A trained classifier is not included by default, so the app uses its rule-based baseline until a model is trained on suitable labeled data. Never use it as the only safeguard or to decide that a driver is safe to continue.

No driver video is intentionally saved by the live camera workflow. Event records and reports are stored locally; uploaded videos are processed temporarily and removed after analysis.

## Project layout

- `app.py`, `main.py`: Flask application and local launcher
- `src/`: camera processing, features, detection logic, logging, and model training
- `models/face_landmarker.task`: MediaPipe face landmark model
- `templates/`, `static/`: browser interface
- `assets/`: alert audio
- `Dockerfile`, `render.yaml`, `Procfile`: deployment configuration
- `tests/`: existing project checks
