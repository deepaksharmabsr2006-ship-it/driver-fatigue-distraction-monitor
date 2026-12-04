"""
Localhost launcher entry point for Driver Fatigue & Distraction Safety Monitor.
Starts the Flask web server at http://127.0.0.1:5000.
"""

from __future__ import annotations

import os
import threading
import webbrowser

from app import app


def main() -> None:
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    url = f"http://127.0.0.1:{port}"

    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"Driver Fatigue & Distraction Safety Monitor running on {url}")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
