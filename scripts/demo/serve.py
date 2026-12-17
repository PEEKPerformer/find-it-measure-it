"""Local demo server for "Find It, Measure It": the field, a request box, the live parser and planner,
and per-feature evidence cards, on one page.

    .venv/bin/python -I scripts/demo/serve.py --port 8765
    then open http://127.0.0.1:8765/

Binds to 127.0.0.1 only and makes no outbound request; the page loads nothing from outside this
server (Content-Security-Policy: 'self' only). Sponsor-derived images are read from outputs/demo/,
which scripts/demo/build_assets.py writes; if they are missing, they are built before the server
starts (about 2 min, one field at a time). Standard library only, plus fimi and its dependencies.

JSON endpoints (all read-only):
  GET  /api/fields                          fields, example requests
  GET  /api/field?key=brass_main            channels (with reasons for missing ones), AFM outline,
                                            gauge histogram, retrospective numbers
  POST /api/parse   {"text"}                fimi.query.parse
  POST /api/plan    {"text", "field", "budget_min", "afm_mode": "use"|"hidden"}
                                            parse + fimi.planner.find + recommend (live, cached)
  GET  /api/feature?field=..&id=..[&text=..&budget_min=..&afm_mode=..&current=..]
                                            evidence card (+ next measurement from that plan)
  GET  /api/latency                         parse / plan timings since start
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import demo_core as D  # noqa: E402

STATIC = HERE / "static"
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")


def _safe_join(base: Path, rel: str) -> Path | None:
    p = (base / rel.lstrip("/")).resolve()
    try:
        p.relative_to(base.resolve())
    except ValueError:
        return None
    return p if p.is_file() else None


class Handler(BaseHTTPRequestHandler):
    server_version = "fimi-demo/1"
    quiet = False

    def log_message(self, fmt, *args):
        if not self.quiet:
            sys.stderr.write("[demo] %s %s\n" % (self.address_string(), fmt % args))

    # ------------------------------------------------------------------ responses
    def _headers(self, status, ctype, length, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()

    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(_clean(obj), allow_nan=False, default=_default).encode()
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _file(self, p: Path | None, cache="no-store"):
        if p is None:
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        body = p.read_bytes()
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._headers(HTTPStatus.OK, ctype, len(body), cache)
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 64 * 1024:
            raise ValueError("request too large")
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode() or "{}")

    # ------------------------------------------------------------------ routes
    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if u.path.startswith("/static/"):
                return self._file(_safe_join(STATIC, u.path[len("/static/"):]))
            if u.path.startswith("/assets/"):
                rest = u.path[len("/assets/"):]
                key = rest.split("/", 1)[0]
                if key not in D.FIELDS:
                    return self._json({"error": "unknown field"}, HTTPStatus.NOT_FOUND)
                return self._file(_safe_join(D.ASSETS, rest), cache="max-age=3600")
            if u.path == "/api/fields":
                return self._json(D.fields_payload())
            if u.path == "/api/field":
                return self._json(D.field_payload(q.get("key", "")))
            if u.path == "/api/feature":
                return self._json(D.feature_card(q.get("field", ""), q.get("id", ""), q.get("text") or None,
                                                 q.get("current") or None, q.get("budget_min") or None,
                                                 q.get("afm_mode") or "use"))
            if u.path == "/api/latency":
                return self._json(D.latency_summary())
            if u.path == "/favicon.ico":
                self._headers(HTTPStatus.NO_CONTENT, "image/x-icon", 0)
                return None
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except KeyError as e:
            return self._json({"error": f"unknown: {e}"}, HTTPStatus.NOT_FOUND)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        try:
            b = self._body()
            text = str(b.get("text") or "").strip()
            if not text:
                return self._json({"error": "empty request"}, HTTPStatus.BAD_REQUEST)
            if len(text) > 600:
                return self._json({"error": "request too long (600 characters max)"}, HTTPStatus.BAD_REQUEST)
            if u.path == "/api/parse":
                out, _ = D.parse_request(text)
                return self._json(out)
            if u.path == "/api/plan":
                return self._json(D.plan_request(text, b.get("field"), b.get("budget_min"), b.get("afm_mode") or "use"))
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except ValueError as e:
            return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            v = o.item()
            return v if not isinstance(v, float) or v == v and abs(v) != float("inf") else None
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def _clean(o):
    """Replace NaN / inf with None (and numpy scalars with Python ones) so the JSON is strict."""
    if hasattr(o, "item") and not isinstance(o, (list, dict, str)) and getattr(o, "ndim", 1) == 0:
        o = o.item()
    if isinstance(o, float):
        return o if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def make_server(port: int, quiet: bool = False) -> ThreadingHTTPServer:
    Handler.quiet = quiet
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    return srv


def ensure_assets():
    from build_assets import FIELDS, assets_ok, build_all
    missing = [k for k in FIELDS if not assets_ok(k)]
    if missing:
        print(f"[demo] building assets for {', '.join(missing)} (one field at a time, about 30-50 s each)...", flush=True)
        build_all(missing)
        D.asset_meta.cache_clear()
        D.asset_crops.cache_clear()
        D.asset_gauge.cache_clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--quiet", action="store_true", help="do not log every request")
    ap.add_argument("--skip-build", action="store_true", help="serve even if assets are missing")
    a = ap.parse_args()
    if not a.skip_build:
        ensure_assets()
    srv = make_server(a.port, a.quiet)
    t0 = time.time()
    threading.Thread(target=D.warm_up, daemon=True).start()
    print(f"[demo] serving on http://127.0.0.1:{srv.server_address[1]}/  (local only; Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        lat = D.latency_summary()
        print(f"[demo] stopped after {time.time() - t0:.0f} s; latency {json.dumps(lat)}", flush=True)


if __name__ == "__main__":
    main()
