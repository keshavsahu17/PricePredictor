"""A local, dependency-light web interface for the from-scratch price model.

Run ``python app.py`` and open http://127.0.0.1:8000.  This teaching server uses
Python's standard library and is intended for local demonstrations, not public
production hosting.  All assets and model calculations stay on this computer.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
MAX_BODY_BYTES = 16_384


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"The value {value} is not a finite JSON number.")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    predictor=None,
    results_dir: str | Path | None = None,
    quiet: bool = False,
) -> ThreadingHTTPServer:
    """Create a server; injectable dependencies keep HTTP tests independent."""
    result_path = Path(results_dir) if results_dir else ROOT / "results"
    if predictor is None:
        from price_model.predictor import load_predictor

        predictor = load_predictor(result_path / "model_bundle.json")

    static_routes = {
        "/": STATIC_DIR / "index.html",
        "/static/styles.css": STATIC_DIR / "styles.css",
        "/static/app.js": STATIC_DIR / "app.js",
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "PricePredictor/1.0"
        sys_version = ""

        def log_message(self, format, *args):
            if not quiet:
                super().log_message(format, *args)

        def _headers(self, status: int, content_type: str, size: int):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
                "base-uri 'none'; form-action 'self'",
            )
            self.end_headers()

        def _json(self, payload, status: int = 200):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._headers(status, "application/json; charset=utf-8", len(body))
            self.wfile.write(body)

        def _file(self, path: Path):
            if not path.is_file():
                self._json({"error": "This file is unavailable. Run python train.py to rebuild the results."}, 404)
                return
            data = path.read_bytes()
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if content_type.startswith("text/") or content_type == "application/javascript":
                content_type += "; charset=utf-8"
            self._headers(200, content_type, len(data))
            self.wfile.write(data)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path in static_routes:
                self._file(static_routes[path])
                return
            if path == "/api/health":
                self._json({"status": "ok", "model_loaded": True})
                return
            if path == "/api/meta":
                self._json(predictor.metadata)
                return
            if path == "/api/results":
                metrics_file = result_path / "metrics.json"
                if not metrics_file.is_file():
                    self._json({"error": "Evaluation results are missing. Run python train.py first."}, 404)
                    return
                try:
                    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
                    figures = sorted(p.name for p in (result_path / "figures").glob("*.png"))
                    coefficients = {
                        method["id"]: predictor.coefficient_table(method=method["id"])
                        for method in predictor.metadata["methods"]
                    }
                    self._json({"metrics": metrics, "figures": figures, "coefficients": coefficients})
                except (OSError, ValueError, TypeError, KeyError):
                    self._json({"error": "The saved evaluation could not be read. Rebuild it with python train.py."}, 500)
                return
            if path.startswith("/figures/"):
                filename = path.removeprefix("/figures/")
                # A basename-only whitelist prevents access to model/data/source files.
                allowed = {p.name: p for p in (result_path / "figures").glob("*.png") if p.is_file()}
                if filename in allowed:
                    self._file(allowed[filename])
                    return
            self._json({"error": "Page not found."}, 404)

        def do_POST(self):
            if unquote(urlsplit(self.path).path) != "/api/predict":
                self._json({"error": "Endpoint not found."}, 404)
                return
            if self.headers.get_content_type() != "application/json":
                self._json({"error": "Send prediction inputs as application/json."}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json({"error": "Invalid Content-Length."}, 400)
                return
            if length <= 0:
                self._json({"error": "Enter the vehicle details before calculating an estimate."}, 400)
                return
            if length > MAX_BODY_BYTES:
                self._json({"error": "The request is too large."}, 413)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"), parse_constant=_reject_nonfinite)
                if not isinstance(payload, dict):
                    raise ValueError("Prediction inputs must be a JSON object.")
                method = payload.pop("method", "normal_equation")
                if not isinstance(method, str):
                    raise ValueError("Choose a valid training method.")
                allowed = {field["name"] for field in predictor.metadata["fields"]}
                extra = set(payload) - allowed
                if extra:
                    raise ValueError("Unexpected input fields: " + ", ".join(sorted(extra)))
                prediction = predictor.predict(payload, method=method)
                self._json(prediction)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, OverflowError) as exc:
                self._json({"error": str(exc)}, 400)
            except Exception:
                # Full diagnostics belong in local tests/logs, not in a user-facing response.
                self._json({"error": "The model could not calculate this estimate. Check the local terminal."}, 500)
                import traceback

                traceback.print_exc()

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Start the local used-car price predictor.")
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000).")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        server = create_server(port=args.port)
    except FileNotFoundError:
        parser.exit(1, "Model files are missing. Run python train.py, then python app.py.\n")
    except OSError as exc:
        parser.exit(1, f"Could not start the app: {exc}. Try --port 8001.\n")
    print(f"\nUsed-car price predictor\nOpen http://127.0.0.1:{args.port}\nPress Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
