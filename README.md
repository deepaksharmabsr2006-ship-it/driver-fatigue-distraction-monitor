# Driver Fatigue & Distraction Safety Monitor

A student prototype for exploring fatigue and distraction detection with facial landmarks. It includes a Windows desktop app for on-device monitoring and a browser-based web demo for sharing.

## Share the web demo with Render

The Flask app is in `web/`. The repository-level `render.yaml` creates a Docker web service from that folder.

1. In Render, create a Blueprint from this GitHub repository.
2. When prompted, set a strong, unique `AUTH_PASSWORD`. The login username is `driver-demo-119`.
3. Apply the Blueprint and wait for the `/health` check to pass.
4. Share the Render URL and login details only with people who should use the demo.

The browser sends camera frames to the web service for processing. Use HTTPS, get the driver's permission, and do not use the public demo for real driving or fleet monitoring. Render's free service does not retain local event data across restarts.

## Run the Windows desktop app

Install Python 3.11 or 3.12 and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The desktop version processes the camera locally. To run the browser version locally, enter `web/`, install `web/requirements.txt`, then start it with `python main.py`. It opens at `http://127.0.0.1:5000`.

## Detection limits

This is not a certified driver-safety or medical device. It can miss events or raise false alarms. Camera placement, lighting, eyewear, and individual differences affect results. A trained classifier is not included by default, so the app uses a rule-based baseline until a suitable model is trained. Never use it as the only safety measure or to decide that a driver is safe to continue.
