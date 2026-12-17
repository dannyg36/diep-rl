"""Live training dashboard. Reads runs/<name>/log.jsonl and config.json; the page polls every 10 s.

    python dashboard/server.py                    # from dual_barrel/, serves http://127.0.0.1:8765
    python dashboard/server.py --port 9000 --runs runs

On a remote box, forward the port from your laptop:  ssh -L 8765:localhost:8765 <host>
"""

from __future__ import annotations

import argparse
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent


def make_handler(runs_dir: Path):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(HERE), **k)

        def log_message(self, *_):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/runs":
                runs = []
                for d in sorted(runs_dir.glob("*/")):
                    log = d / "log.jsonl"
                    if log.exists():
                        runs.append({"name": d.name, "mtime": log.stat().st_mtime})
                runs.sort(key=lambda r: -r["mtime"])
                return self._json(runs)
            if url.path == "/api/run":
                name = parse_qs(url.query).get("name", [""])[0]
                d = (runs_dir / name).resolve()
                if not name or d.parent != runs_dir.resolve() or not (d / "log.jsonl").exists():
                    return self._json({"error": "unknown run"}, 404)
                rows = []
                for line in (d / "log.jsonl").read_text().splitlines():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # line being written right now
                cfg = {}
                if (d / "config.json").exists():
                    cfg = json.loads((d / "config.json").read_text())
                val = []
                if (d / "val.jsonl").exists():
                    for line in (d / "val.jsonl").read_text().splitlines():
                        try:
                            val.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
                return self._json({"name": name, "config": cfg, "log": rows, "val": val,
                                   "mtime": (d / "log.jsonl").stat().st_mtime})
            return super().do_GET()

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    runs = Path(a.runs).resolve()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(runs))
    print(f"dashboard: http://{a.host}:{a.port}  (runs from {runs})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
