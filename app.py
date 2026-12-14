"""One-command launcher for SkyGuard AI (prepares outputs if missing, starts server, opens browser)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from skyguard.api import build_default_service, create_http_server
from skyguard.pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch SkyGuard AI Web Studio")
    parser.add_argument(
        "--host",
        default=os.getenv("SKYGUARD_HOST", "127.0.0.1"),
        help="Bind host (default: 127.0.0.1 or SKYGUARD_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Port (default: 8000 or PORT env var)",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    eval_json = ROOT / "outputs" / "evaluation_report.json"
    if not eval_json.exists():
        print("First-time setup: running SkyGuard AI evaluation & ESP32 export...")
        run_full_pipeline(ROOT)

    print("Starting SkyGuard AI models (Isolation Forest + LSTM Autoencoder + SHAP)...")
    service = build_default_service(ROOT)
    server = create_http_server(service, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"SkyGuard AI is ready at {url}  (Press Ctrl+C to stop)")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SkyGuard AI.")
        server.server_close()


if __name__ == "__main__":
    main()
