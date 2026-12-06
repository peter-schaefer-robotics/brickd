#!/usr/bin/env python3
"""brickd run console: serves the page and the 3D twin scene, and forwards /api/* to the chain server.

    python3 web/console/serve.py                                   # http://127.0.0.1:18801
    python3 web/console/serve.py --chain http://127.0.0.1:18800 --port 18801 --bind 127.0.0.1

The chain server (so101-lab/src/chain/server.py, port 18800) does the work: speech, plan, world, render, policy,
watchdog, arm. This only serves files and passes requests through, so the console works with whatever rig, policy
or planner that server runs. Paths:
    /                    web/console/index.html
    /brickd/...          web/brickd/... (the 3D twin scene, unchanged)
    /api/...             the chain server, as is
    /brickd-bridge.json  tells the page it runs here (without it the page plays its demo run)
    /gallery.json        the day's inspection record (~/so101-data/chain_inspections/<newest date>/): face textures
                         per brick (overhead) and the crops the anomaly models judged (station + hand camera)
    /gallery/<date>/<dir>/<file>  one picture of that record (png/jpg only)
The microphone works only on localhost or HTTPS: open the console in a browser on the machine that serves it.
Standard library only.
"""
from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent          # so101-twin/web
ROOTS = {"/brickd/": WEB / "brickd", "/": WEB / "console"}
QUIET = ("/api/state", "/api/frame/", "/gallery")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("application/xml", ".urdf")
INSPECT = Path.home() / "so101-data/chain_inspections"   # written by the chain's SortRig (rig_sort._save_evidence)
PACK = ("text/", "application/json", "application/javascript", "application/xml")
_gz: dict = {}                                        # (path, mtime) -> gzip bytes: the 3.9 MB arm meshes go out once as 2.3 MB


def _load(f: Path):
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def gallery(max_scans: int = 40, max_tex: int = 40) -> dict:
    """The newest day of the inspection record, newest first: textures = the overhead face textures of each brick
    before its pick (one card per look: brick ids are planner names and get reused after every pick), scans = per inspected brick the exact crops the models got (input_NN.png) with
    their answers, and where the brick went (decision.json)."""
    days = sorted((d for d in INSPECT.glob("20??-??-??") if d.is_dir()), reverse=True) if INSPECT.is_dir() else []
    if not days:
        return {"day": None, "sig": "", "textures": [], "scans": []}
    day = days[0]
    idx = day / "index.jsonl"
    st = idx.stat() if idx.exists() else day.stat()
    out = {"day": day.name, "sig": f"{st.st_mtime_ns:x}-{st.st_size:x}", "textures": [], "scans": []}
    url = lambda d, f: f"gallery/{day.name}/{d.name}/{f}"
    colours = {}
    for d in sorted((x for x in day.iterdir() if x.is_dir()), key=lambda x: x.name, reverse=True):
        rep = _load(d / "report.json")
        if rep is None:
            continue                                     # still being written
        brick = str(rep.get("brick") or d.name.split("_", 1)[-1].replace("_overhead", ""))
        clock = f"{d.name[:2]}:{d.name[2:4]}:{d.name[4:6]}"
        if d.name.endswith("_overhead"):
            if len(out["textures"]) >= max_tex:
                continue
            dec = _load(d / "decision.json") or {}
            faces = []
            for kind in ("top", "long", "short"):
                f = d / f"face_{kind}.png"
                if f.exists():
                    r = (rep.get("faces") or {}).get(kind) or {}
                    faces.append({"kind": kind, "url": url(d, f.name), "mark": r.get("mark"),
                                  "mark_p": r.get("mark_p"), "clean_p": r.get("clean_p")})
            if faces:
                out["textures"].append({"brick": brick, "clock": clock, "dir": d.name, "faces": faces,
                                        "decides": bool(rep.get("decides")), "label": rep.get("label"),
                                        "plate": dec.get("goal_colour"), "placed": dec.get("placed")})
            continue
        if len(out["scans"]) >= max_scans:
            continue
        rows = _load(d / "frames.json") or []
        dec = _load(d / "decision.json") or {}
        th = rep.get("thresholds") or (rep.get("decision_context") or {}).get("patchcore") or {}
        frames = [{"url": url(d, f"input_{r['n']:02d}.png"), "view": r.get("view"), "camera": r.get("camera"),
                   "label": r.get("label"), "mark": r.get("mark"), "mark_p": r.get("mark_p"),
                   "clean_p": r.get("clean_p"), "anomaly": r.get("anomaly")}
                  for r in rows if isinstance(r, dict) and "n" in r and (d / f"input_{r['n']:02d}.png").exists()]
        out["scans"].append({"brick": brick, "clock": clock, "dir": d.name, "label": rep.get("label"),
                             "verdict": rep.get("verdict"), "decided_by": rep.get("decided_by"),
                             "reason": rep.get("reason"), "colour": None,
                             "clean_max": th.get("clean_max"), "defect_min": th.get("defect_min"),
                             "plate": dec.get("goal_colour"), "placed": dec.get("placed"), "frames": frames})
    # colour per brick from the day index; the overhead record has none: take the station inspection of the same
    # brick id that follows the look within 3 min (ids are reused, so never an older one)
    insp = []                                            # (t, brick, colour) of inspected bricks
    t_of = {}
    if idx.exists():
        for line in idx.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("dir") and e.get("kind") in ("overhead", "inspected"):
                t_of[e["dir"]] = e.get("t") or 0
            if e.get("colour") and e.get("dir"):
                colours[e["dir"]] = e["colour"]
                insp.append((e.get("t") or 0, str(e.get("brick")), e["colour"]))
    for s in out["scans"]:
        s["colour"] = colours.get(s["dir"])
    for t in out["textures"]:
        t0 = t_of.get(t["dir"])
        nxt = sorted((ti, c) for ti, b, c in insp if b == t["brick"] and t0 is not None and t0 < ti < t0 + 180)
        t["colour"] = nxt[0][1] if nxt else None
        if t["decides"] and not t["label"]:
            m = max((f for f in t["faces"] if f.get("mark") in ("circle", "cross")), key=lambda f: f.get("mark_p") or 0, default=None)
            t["label"] = m and m["mark"]
    return out


_gallery: dict = {}                                   # sig -> built answer (the index changes once per brick)


def gallery_sig() -> str:
    """Cheap change marker: newest day + its index.jsonl size/mtime (every record ends with an index line)."""
    days = sorted(INSPECT.glob("20??-??-??"), reverse=True) if INSPECT.is_dir() else []
    if not days:
        return ""
    f = days[0] / "index.jsonl"
    st = f.stat() if f.exists() else days[0].stat()
    return f"{st.st_mtime_ns:x}-{st.st_size:x}"


class Handler(BaseHTTPRequestHandler):
    server_version = "brickd-console/1"

    def send(self, code: int, body: bytes = b"", ctype: str = "application/json", headers: dict | None = None):
        self.send_response(code)
        if code not in (204, 304):
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {"Cache-Control": "no-store"}).items():
            self.send_header(k, v)
        self.end_headers()
        if code not in (204, 304) and self.command != "HEAD":
            self.wfile.write(body)

    def static(self, f: Path):
        # Files: compressed when the browser takes gzip, and revalidated by ETag, so a reload over a slow link
        # (Tailscale through a relay) costs one round trip instead of 4.6 MB.
        st = f.stat()
        tag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
        head = {"ETag": tag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
        if self.headers.get("If-None-Match") == tag:
            return self.send(304, headers=head)
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        body = f.read_bytes()
        if st.st_size > 1024 and ctype.startswith(PACK) and "gzip" in self.headers.get("Accept-Encoding", ""):
            key = (str(f), st.st_mtime_ns)
            if key not in _gz:
                _gz[key] = gzip.compress(body, 6)
            body, head["Content-Encoding"] = _gz[key], "gzip"
        self.send(200, body, ctype, head)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/"):
            return self.forward()
        if path == "/gallery.json":
            sig = gallery_sig()
            if sig and self.path.endswith("?sig=" + sig):
                return self.send(204)
            if _gallery.get("sig") != sig or "body" not in _gallery:
                _gallery.update(sig=sig, body=json.dumps(gallery()).encode())
            return self.send(200, _gallery["body"])
        if path.startswith("/gallery/"):
            f = (INSPECT / path[len("/gallery/"):]).resolve()
            if INSPECT.resolve() in f.parents and f.is_file() and f.suffix in (".png", ".jpg"):
                return self.static(f)
            return self.send(404, b'{"error": "not found"}')
        if path == "/brickd-bridge.json":
            return self.send(200, json.dumps({"chain": self.server.chain, "v": 1}).encode())
        if path in ("/", ""):
            path = "/index.html"
        for prefix, root in ROOTS.items():
            if path.startswith(prefix):
                f = (root / path[len(prefix):]).resolve()
                if root.resolve() in f.parents and f.is_file() and f.suffix not in (".py", ".pyc") \
                        and not any(p.startswith(".") for p in f.relative_to(root.resolve()).parts):
                    return self.static(f)
                break
        self.send(404, b'{"error": "not found"}')

    do_HEAD = do_GET

    def do_POST(self):
        if self.path.startswith("/api/"):
            return self.forward()
        self.send(404, b'{"error": "not found"}')

    def forward(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, 8_000_000)) if n else None
        req = urllib.request.Request(self.server.chain + self.path, data=body if self.command == "POST" else None,
                                     method=self.command)
        if self.command == "POST":
            req.add_header("Content-Type", self.headers.get("Content-Type", "application/json"))
        timeout = 90 if self.path.startswith("/api/audio") else 15
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                self.send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
        except urllib.error.HTTPError as e:            # 4xx/5xx from the chain: pass on as is
            self.send(e.code, e.read(), e.headers.get("Content-Type", "application/json"))
        except (urllib.error.URLError, OSError) as e:
            self.send(502, json.dumps({"error": f"chain server not reachable at {self.server.chain}: {e}"}).encode())

    def log_message(self, fmt, *args):
        if not self.path.startswith(QUIET):
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chain", default="http://127.0.0.1:18800", help="chain server base URL")
    ap.add_argument("--port", type=int, default=18801)
    ap.add_argument("--bind", default="127.0.0.1", help="127.0.0.1 keeps the microphone working; 0.0.0.0 for the LAN")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.bind, args.port), Handler)
    srv.daemon_threads = True
    srv.chain = args.chain.rstrip("/")
    print(f"brickd console: http://{args.bind}:{args.port}/  ->  chain server {srv.chain}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
