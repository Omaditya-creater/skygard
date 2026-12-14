"""One-command launcher with instant port binding and background model warmup for cloud & local use."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Constrain BLAS/OMP thread pools before NumPy/scikit-learn load (prevents >512MB RAM spikes on free cloud tiers)
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_LOGGER = logging.getLogger("skyguard.launcher")

_WARMING_HTML = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8" /><meta name="viewport" content="width=device-width,initial-scale=1" />
<meta http-equiv="refresh" content="3" />
<title>SkyGuard AI — Starting Up</title>
<style>
  body { margin:0; min-height:100vh; display:grid; place-items:center; background:#07080d; color:#eef0f5; font-family:system-ui,-apple-system,sans-serif; }
  .box { padding:24px 28px; border-radius:12px; background:#11141c; border:1px solid rgba(238,240,245,0.12); max-width:420px; text-align:center; }
  .ttl { font-size:16px; font-weight:500; margin-bottom:8px; }
  .sub { font-size:13px; color:#a3a9b8; line-height:1.5; }
  .bar { margin-top:16px; height:4px; background:#1a1e28; border-radius:4px; overflow:hidden; }
  .fill { height:100%; width:45%; background:#38bdf8; animation:slide 1.2s ease-in-out infinite alternate; }
  @keyframes slide { from { transform:translateX(0); } to { transform:translateX(120%); } }
</style></head><body>
<div class="box">
  <div class="ttl">SkyGuard AI — Warming Up Models</div>
  <div class="sub">Initializing atmospheric quality-control models and telemetry store. This page will load automatically in a moment.</div>
  <div class="bar"><div class="fill"></div></div>
</div>
<script>
setInterval(async () => {
  try {
    const r = await fetch('/healthz', { cache: 'no-store' });
    const d = await r.json();
    if (d && d.status === 'ok') location.reload();
  } catch (_e) {}
}, 1500);
</script>
</body></html>"""


def create_bootstrap_server(
    root: Path,
    host: str,
    port: int,
    open_browser: bool = False,
) -> ThreadingHTTPServer:
    """Bind the HTTP port immediately and initialize SkyGuardService in a background thread."""
    state: dict[str, Any] = {
        "service": None,
        "dispatch": None,
        "error": None,
        "max_upload_bytes": 25 * 1024 * 1024,
    }

    def _warm_up() -> None:
        try:
            from skyguard.api import build_default_service, dispatch_request
            from skyguard.pipeline import run_full_pipeline

            eval_json = root / "outputs" / "evaluation_report.json"
            if not eval_json.exists():
                print("First-time setup: running SkyGuard AI evaluation & ESP32 export...")
                run_full_pipeline(root)

            print("Starting SkyGuard AI models (Isolation Forest + LSTM Autoencoder + SHAP)...")
            svc = build_default_service(root)
            state["max_upload_bytes"] = svc.config.max_upload_mb * 1024 * 1024
            state["dispatch"] = dispatch_request
            state["service"] = svc
            gc.collect()
            print(f"SkyGuard AI is ready at http://{host}:{port}/  (Press Ctrl+C to stop)")
            if open_browser:
                threading.Timer(0.4, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
        except Exception as exc:
            _LOGGER.exception("Failed during SkyGuard AI startup warmup")
            state["error"] = str(exc)

    class _BootstrapHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            svc = state["service"]
            dispatch_fn = state["dispatch"]

            if svc is None or dispatch_fn is None:
                if method in ("GET", "HEAD") and self.path.split("?", 1)[0] == "/healthz":
                    status_str = "error" if state["error"] else "warming_up"
                    code = int(HTTPStatus.INTERNAL_SERVER_ERROR if state["error"] else HTTPStatus.OK)
                    ctype = "application/json; charset=utf-8"
                    payload = json.dumps({"status": status_str}).encode("utf-8")
                elif method in ("GET", "HEAD") and self.path.split("?", 1)[0] == "/":
                    code = int(HTTPStatus.OK)
                    ctype = "text/html; charset=utf-8"
                    payload = _WARMING_HTML.encode("utf-8")
                else:
                    code = int(HTTPStatus.SERVICE_UNAVAILABLE)
                    ctype = "application/json; charset=utf-8"
                    payload = json.dumps({"error": "Models warming up, retry shortly."}).encode("utf-8")
                extra = {
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                    "Cache-Control": "no-store",
                }
            else:
                max_bytes = int(state["max_upload_bytes"])
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length < 0 or length > max_bytes:
                        code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
                        ctype = "application/json; charset=utf-8"
                        payload = json.dumps({"error": "Payload exceeds upload limit."}).encode("utf-8")
                        extra = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"}
                    else:
                        body = self.rfile.read(length) if length > 0 else b""
                        req_ctype = self.headers.get("Content-Type", "application/json")
                        code, ctype, payload, extra = dispatch_fn(svc, method, self.path, body, req_ctype)
                except ValueError:
                    code = int(HTTPStatus.BAD_REQUEST)
                    ctype = "application/json; charset=utf-8"
                    payload = json.dumps({"error": "Invalid Content-Length header."}).encode("utf-8")
                    extra = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"}
                except Exception:
                    _LOGGER.exception("Unhandled error servicing %s %s", method, self.path)
                    code = int(HTTPStatus.INTERNAL_SERVER_ERROR)
                    ctype = "application/json; charset=utf-8"
                    payload = json.dumps({"error": "Internal server error."}).encode("utf-8")
                    extra = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"}

            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                if method != "HEAD":
                    self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self._handle("GET")

        def do_HEAD(self) -> None:
            self._handle("HEAD")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_PATCH(self) -> None:
            self._handle("PATCH")

    server = ThreadingHTTPServer((host, port), _BootstrapHandler)
    threading.Thread(target=_warm_up, daemon=True, name="skyguard-warmup").start()
    return server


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

    print(f"Binding SkyGuard AI HTTP server on http://{args.host}:{args.port}/ ...")
    server = create_bootstrap_server(
        root=ROOT,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SkyGuard AI.")
        server.server_close()


if __name__ == "__main__":
    main()
