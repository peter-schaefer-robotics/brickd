"""Live web view for the grasp tests: where the system thinks the brick and the gripper are and where it wants to go.

smolvla_grasp_test.py starts it (port 8790 on the laptop, loopback only); from the Mac:
    ssh -N -L 8790:localhost:8790 intel@<laptop>      then http://localhost:8790

Top picture (the last one taken: at the detection with the arm parked, at the start pose, at every prediction):
- the brick as each map places it: green = the map in use, orange/red = the other maps (09:46 homography, its refit)
- magenta = the IK target of the start (a line down to the table), yellow = the gripper frame from the measured
  joints (FK), cyan = the gripper path the policy's last chunk plans (dot where it closes)
- grey = 10 cm grid on the table, base at x 0.
If yellow does not sit on the real jaws in the picture, the arm's kinematics and the camera disagree; if the green
brick does not sit on the brick, the camera map is off.
Hand picture: the brick blob (green outline) and where bricks were at the training's grasp starts (white cross).
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HAND_START = (0.57, 0.62)  # where the brick's centre is in the hand picture at the recorded grasp starts (fraction)
DUPLO = {'1x2': (0.0318, 0.0159), '2x2': (0.0318, 0.0318), '2x4': (0.0636, 0.0318)}
COLOURS = {'fitted': (0, 220, 0), 'refit': (0, 150, 255), 'old': (60, 60, 255)}

PAGE = """<!doctype html><html><head><meta charset=utf-8><title>SO-101 grasp view</title><style>
body{font:14px system-ui;margin:10px;background:#111;color:#ddd}img{max-width:100%;border:1px solid #444}
.row{display:flex;gap:12px;flex-wrap:wrap}.a{flex:3;min-width:480px}.b{flex:2;min-width:360px}
td{padding:2px 8px;vertical-align:top}.k{color:#9cf;white-space:nowrap}</style></head><body>
<h3 style=margin:4px>SO-101 grasp test: what the system thinks</h3><div class=row>
<div class=a><img id=top src=/top.jpg><div style=margin-top:6px>
<b style=color:#0d0>green</b> brick, map in use &middot; <b style=color:#f90>orange</b> refit 09:46 &middot;
<b style=color:#f44>red</b> 09:46 homography &middot; <b style=color:#f0f>magenta</b> IK target &middot;
<b style=color:#ff0>yellow</b> gripper from the joints (FK) &middot; <b style=color:#0ff>cyan</b> path the policy plans
(dot: closes) &middot; grey: 10 cm grid</div></div>
<div class=b><img id=hand src=/hand.jpg><table id=st></table></div></div>
<script>setInterval(()=>{const t=Date.now();for(const n of ['top','hand'])document.getElementById(n).src='/'+n+'.jpg?'+t;
fetch('/status.json?'+t).then(r=>r.json()).then(s=>{document.getElementById('st').innerHTML=
Object.entries(s).map(([k,v])=>`<tr><td class=k>${k}</td><td>${v}</td></tr>`).join('')}).catch(()=>{})},700)</script>
</body></html>"""


class ViewServer:
    """Holds the latest scene; renders the pictures when the page asks (in the server's thread, not the arm loop)."""

    def __init__(self, port=8790, host='127.0.0.1'):
        self.lock, self.scene, self.status = threading.Lock(), {}, {}
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = self.path.split('?')[0]
                try:
                    if path == '/':
                        body, ctype = PAGE.encode(), 'text/html; charset=utf-8'
                    elif path in ('/top.jpg', '/hand.jpg'):
                        img = srv.render(path[1:-4])
                        if img is None:
                            img = np.full((360, 640, 3), 40, np.uint8)
                        body, ctype = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), 'image/jpeg'
                    elif path == '/status.json':
                        with srv.lock:
                            body = json.dumps(srv.status).encode()
                        ctype = 'application/json'
                    else:
                        self.send_error(404)
                        return
                except Exception as ex:  # a drawing error must not kill the test
                    self.send_error(500, str(ex)[:100])
                    return
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def update(self, **scene):
        with self.lock:
            self.scene.update(scene)

    def note(self, **status):
        with self.lock:
            self.status.update(status)

    def render(self, which):
        with self.lock:
            s = dict(self.scene)
        if which == 'top':
            return draw_top(s) if s.get('top') is not None else None
        return draw_hand(s['hand'], s.get('hand_ref')) if s.get('hand') is not None else None

    def close(self):
        self.httpd.shutdown()


def draw_top(s):
    img = cv2.cvtColor(s['top'], cv2.COLOR_RGB2BGR)
    view = s['view']
    P = lambda xyz: tuple(int(round(c)) for c in view.project(xyz))
    for x in (0.1, 0.2, 0.3, 0.4):
        cv2.line(img, P((x, -0.2, 0)), P((x, 0.2, 0)), (110, 110, 110), 1)
        cv2.putText(img, f'x {x:.1f}', P((x, -0.2, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    for y in (-0.2, -0.1, 0.0, 0.1, 0.2):
        cv2.line(img, P((0.05, y, 0)), P((0.45, y, 0)), (110, 110, 110), 1)
        cv2.putText(img, f'y {y:+.1f}', P((0.45, y, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    cv2.drawMarker(img, P((0, 0, 0)), (200, 200, 200), cv2.MARKER_TILTED_CROSS, 16, 2)
    h = s.get('brick_height', 0.0192)
    for name, b in (s.get('bricks') or {}).items():  # one brick per map
        if b is None:
            continue
        L, W = DUPLO.get(b.get('shape'), (0.0318, 0.0318))
        c, sn = np.cos(b['yaw']), np.sin(b['yaw'])
        corners = [(b['xy'][0] + dx * c - dy * sn, b['xy'][1] + dx * sn + dy * c, h)
                   for dx, dy in ((L / 2, W / 2), (-L / 2, W / 2), (-L / 2, -W / 2), (L / 2, -W / 2))]
        col = COLOURS['fitted'] if name == s.get('map') else COLOURS.get(name, (200, 200, 200))
        cv2.polylines(img, [np.int32([P(p) for p in corners])], True, col, 2 if name == s.get('map') else 1)
        cv2.circle(img, P((*b['xy'], h)), 4, col, -1)
        cv2.putText(img, name, P((*b['xy'], h)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    t = s.get('target')
    if t is not None:
        cv2.line(img, P((t[0], t[1], 0)), P(t), (255, 0, 255), 1)
        cv2.drawMarker(img, P(t), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
    path = s.get('path')
    if path is not None and len(path):
        pts = np.int32([P(p) for p in path])
        cv2.polylines(img, [pts], False, (255, 255, 0), 2)
        close = s.get('close_index')
        if close is not None and close < len(pts):
            cv2.circle(img, tuple(int(v) for v in pts[close]), 6, (255, 255, 0), 2)
    g = s.get('gripper')
    if g is not None:
        cv2.line(img, P((g[0], g[1], 0)), P(g), (0, 255, 255), 1)
        cv2.circle(img, P(g), 7, (0, 255, 255), 2)
    for i, line in enumerate(s.get('lines', [])):
        cv2.putText(img, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def hand_blob(rgb):
    """The largest brick-coloured blob in the hand picture: (centre, contour) or None."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 1] >= 110) & (hsv[..., 2] >= 60)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) > 800]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    m = cv2.moments(c)
    return (m['m10'] / m['m00'], m['m01'] / m['m00']), c


def draw_hand(rgb, ref=None):
    """ref: the brick centre (u, v) at the recorded grasp starts (ik_start.hand_ref); else the rough HAND_START."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    tx, ty = (int(ref[0]), int(ref[1])) if ref is not None else (int(HAND_START[0] * w), int(HAND_START[1] * h))
    cv2.drawMarker(img, (tx, ty), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
    found = hand_blob(rgb)
    if found:
        (cx, cy), c = found
        cv2.drawContours(img, [c], -1, (0, 220, 0), 2)
        cv2.circle(img, (int(cx), int(cy)), 5, (0, 220, 0), -1)
        cv2.arrowedLine(img, (tx, ty), (int(cx), int(cy)), (0, 220, 0), 2, tipLength=0.15)
        cv2.putText(img, f'brick {cx - tx:+.0f} px right, {cy - ty:+.0f} px down of the training start', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return img
