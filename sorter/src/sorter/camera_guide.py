"""Live guide for placing the top camera where the simulation has it, with the ChArUco board lying on the table.

Runs on the robot laptop with OpenCV only and serves http://localhost:8091: every camera live, and on each RealSense
the board's pose, with the simulation's bowls, brick area, station and the target camera's view drawn in from it, plus
what to move; the simulation's own view beside it. It replaces cam_stream.py while it runs (both need the cameras).
The final calibration (src/sorter/calibrate.py) follows once the camera is fixed.

    python camera_guide.py [--centre-x 0.23 --centre-y 0 --yaw -90] [--grid 2,3,40,20,20] [--height 0.55]

Board: 7x5 squares of 35 mm, DICT_4X4_50 (assets/calib/charuco_7x5_35mm_A4.pdf), flat on the table. Its origin is
the top-left corner of the printed squares as the page reads; --centre-x/--centre-y put the pattern's centre in
metres from the robot base centre (x forward, y left), and --yaw turns the board's x axis (along the top edge) from the
robot's x. The defaults: centred in the brick area 23 cm forward, readable from behind the robot (top edge away from
it). --grid takes a sheet of plain DICT_4X4_50 markers instead (ids 0.. row by row): columns, rows, marker side and
the gaps between markers across and down, in mm.

--height: if the tripod cannot reach the simulation's 61.6 cm, the target slides down its own line of sight to that
height, so the camera looks at the same point from the same angle, only closer (the page can set it too).

Intrinsics default to a D415 colour stream at 640x480 (f 615 px; the simulation's camera has 604). A few per cent off
there moves the distances by about as much, which is fine for placing the camera.
"""
import argparse
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

SQUARES, SQUARE_M, MARKER_M = (7, 5), 0.035, 0.026
# the simulation's top camera (configs/sim_env.yaml; since 2026-12-05 the Zurich rig as set up): position and MuJoCo
# xyaxes (right, up), base frame, metres
SIM_POS = np.array([0.4444, -0.4525, 0.8816])
SIM_RIGHT, SIM_UP = np.array([0.9963, 0.0721, -0.0471]), np.array([-0.0294, 0.7989, 0.6007])
SIM_F, W, H = 615., 640, 480
BOWLS = {'gut': ((0.23, 0.165), 0.065), 'Ausschuss': ((0.27, -0.165), 0.065), 'Kreis': ((0.395, 0.0), 0.063)}
BRICKS = [[.16, -.04, 0], [.30, -.04, 0], [.30, .04, 0], [.16, .04, 0]]
BGR = {'gut': (60, 200, 60), 'Ausschuss': (60, 60, 230), 'Kreis': (230, 120, 40), 'bricks': (0, 140, 255),
       'base': (0, 230, 255), 'station': (255, 255, 255), 'view': (255, 255, 0), 'aim': (0, 0, 255)}


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


SIM = pose(np.c_[SIM_RIGHT, -SIM_UP, -np.cross(SIM_RIGHT, SIM_UP)], SIM_POS)  # OpenCV optical axes: right, down, ahead


def ground(T):
    """Where the optical axis meets the table (None if it looks up)."""
    p, z = T[:3, 3], T[:3, 2]
    return None if z[2] > -1e-6 else p - z * (p[2] / z[2])


def target(height=None):
    """The simulation's camera, or the same line of sight at a lower height."""
    if height is None:
        return SIM
    return pose(SIM[:3, :3], ground(SIM) - SIM[:3, 2] * (height / -SIM[2, 2]))


def angles(T):
    """Heading of the line of sight (deg, from the robot's x towards its left), tilt below horizontal, roll."""
    x, z = T[:3, 0], T[:3, 2]
    return (float(np.degrees(np.arctan2(z[1], z[0]))), float(np.degrees(np.arcsin(-z[2]))),
            float(np.degrees(np.arctan2(x[2], -T[2, 1]))))


def project(T, K, pts):
    inv = np.linalg.inv(T)
    cam = np.asarray(pts, float) @ inv[:3, :3].T + inv[:3, 3]
    return (cam[:, :2] / cam[:, 2:3]) @ K[:2, :2].T + K[:2, 2], cam[:, 2] > .05


def view_on_table(T, f=SIM_F):
    """The four image corners of a camera at T (simulation intrinsics), traced down onto the table."""
    out = []
    for u, v in ((0, 0), (W, 0), (W, H), (0, H)):
        d = T[:3, :3] @ np.array([(u - W / 2) / f, (v - H / 2) / f, 1.])
        if d[2] > -1e-6:
            return None
        out.append(T[:3, 3] - d * (T[2, 3] / d[2]))
    return np.array(out)


def outlines():
    a = np.linspace(0, 2 * np.pi, 40)
    shapes = {name: np.c_[x + r * np.cos(a), y + r * np.sin(a), np.zeros(40)] for name, ((x, y), r) in BOWLS.items()}
    shapes['bricks'] = np.array(BRICKS)
    shapes['base'] = np.c_[.05 * np.cos(a), .05 * np.sin(a), np.zeros(40)]
    return shapes


def missing(T):
    """What of the work area a camera at T (simulation intrinsics) would not see completely."""
    K = np.array([[SIM_F, 0, W / 2], [0, SIM_F, H / 2], [0, 0, 1]])
    out = []
    for name, pts in outlines().items():
        if name == 'base':
            continue
        uv, front = project(T, K, pts)
        if not (front.all() and (uv[:, 0] >= 0).all() and (uv[:, 0] <= W).all() and (uv[:, 1] >= 0).all()
                and (uv[:, 1] <= H).all()):
            out.append({'bricks': 'Steinfeld'}.get(name, f'Bowl {name}'))
    return out


def advice(T, goal):
    """Moves from pose T to the goal pose, in the goal camera's own directions (standing behind it)."""
    d = (goal[:3, 3] - T[:3, 3]) * 100
    heading = np.radians(angles(goal)[0])
    ahead, right = np.array([np.cos(heading), np.sin(heading)]), np.array([np.sin(heading), -np.cos(heading)])
    along, side = float(d[:2] @ ahead), float(d[:2] @ right)
    (h, t, r), (gh, gt, gr) = angles(T), angles(goal)
    dh = (gh - h + 180) % 360 - 180
    moves = []
    if abs(along) > 1.5:
        moves.append(f'Stativ {abs(along):.0f} cm {"nach vorn (in Blickrichtung)" if along > 0 else "zurück"}')
    if abs(side) > 1.5:
        moves.append(f'Stativ {abs(side):.0f} cm nach {"rechts" if side > 0 else "links"}')
    if abs(d[2]) > 1.5:
        moves.append(f'Kamera {abs(d[2]):.0f} cm {"höher" if d[2] > 0 else "tiefer"}')
    if abs(dh) > 2:
        moves.append(f'{abs(dh):.0f}° nach {"links" if dh > 0 else "rechts"} schwenken')
    if abs(gt - t) > 2:
        moves.append(f'{abs(gt - t):.0f}° {"steiler nach unten" if gt > t else "flacher"} neigen')
    if abs(r - gr) > 2:
        moves.append(f'{abs(r - gr):.0f}° {"im" if r > gr else "gegen den"} Uhrzeigersinn um die Blickachse drehen')
    aim, goal_aim = ground(T), ground(goal)
    cm = lambda v: [round(float(x) * 100, 1) for x in v]
    return {'ok': not moves, 'moves': moves or ['Passt! Stativfüße abkleben, Kamera festziehen.'],
            'pos': cm(T[:3, 3]), 'goal_pos': cm(goal[:3, 3]), 'aim': None if aim is None else cm(aim[:2]),
            'goal_aim': cm(goal_aim[:2]), 'angles': [round(h, 1), round(t, 1), round(r, 1)],
            'goal_angles': [round(gh, 1), round(gt, 1), round(gr, 1)]}


def draw(img, T, K, goal):
    for name, pts in outlines().items():
        uv, front = project(T, K, pts)
        if front.all():
            cv2.polylines(img, [np.round(uv).astype(np.int32)], True, BGR[name], 2, cv2.LINE_AA)
    uv, front = project(T, K, [[.06, -.18, 0], [.06, -.18, .08]])
    if front.all():
        cv2.line(img, *[tuple(int(v) for v in np.round(q)) for q in uv], BGR['station'], 2, cv2.LINE_AA)
    corners = view_on_table(goal)
    if corners is not None:
        uv, front = project(T, K, corners)
        if front.all():
            cv2.polylines(img, [np.round(uv).astype(np.int32)], True, BGR['view'], 1, cv2.LINE_AA)
    uv, front = project(T, K, [ground(goal)])
    if front.all():
        cv2.drawMarker(img, tuple(int(v) for v in np.round(uv[0])), BGR['aim'], cv2.MARKER_CROSS, 28, 2)
    cv2.drawMarker(img, (W // 2, H // 2), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 1)


class Board:
    """The ChArUco board, or with grid=(cols, rows, marker, gap_x, gap_y) in metres a sheet of plain DICT_4X4_50
    markers, ids 0, 1, ... row by row from the top left. Placed by the centre of its pattern; its x axis (along the
    top edge) turned yaw degrees from the robot's x, its y axis to the right of that, z into the table."""

    def __init__(self, cx, cy, yaw, grid=None):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.grid = grid
        if grid:
            cols, rows, m, gx, gy = grid
            obj = [(np.array([[0, 0, 0], [m, 0, 0], [m, m, 0], [0, m, 0]]) + [c * (m + gx), r * (m + gy), 0])
                   .astype(np.float32) for r in range(rows) for c in range(cols)]
            self.board = cv2.aruco.Board(obj, dictionary, np.arange(cols * rows))
            self.detector = cv2.aruco.ArucoDetector(dictionary)
            size = (cols * m + (cols - 1) * gx, rows * m + (rows - 1) * gy)
        else:
            self.board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_M, MARKER_M, dictionary)
            self.detector = cv2.aruco.CharucoDetector(self.board)
            size = (SQUARES[0] * SQUARE_M, SQUARES[1] * SQUARE_M)
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        R = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
        self.base = pose(R, np.array([cx, cy, 0]) - R @ [size[0] / 2, size[1] / 2, 0])

    def camera(self, img, K):
        """The camera's pose in the robot frame from one image, or None; (markers, corners) seen; a drawing step."""
        if self.grid:
            corners, ids, _ = self.detector.detectMarkers(img)
            n = 0 if ids is None else len(ids)
            if n < 2:
                return None, (n, 4 * n), None
            obj, pts = self.board.matchImagePoints(corners, ids)
            seen, enough = (n, len(obj)), len(obj) >= 8
            draw_it = lambda im: cv2.aruco.drawDetectedMarkers(im, corners, ids, (0, 255, 255))
        else:
            pts, ids, _, marker_ids = self.detector.detectBoard(img)
            seen = (0 if marker_ids is None else len(marker_ids), 0 if ids is None else len(ids))
            enough = ids is not None and len(ids) >= 6
            obj = self.board.getChessboardCorners()[ids.ravel()] if enough else None
            draw_it = lambda im: cv2.aruco.drawDetectedCornersCharuco(im, pts, ids, (0, 255, 255))
        if not enough:
            return None, seen, None
        ok, rvec, tvec = cv2.solvePnP(obj, pts, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None, seen, None
        return self.base @ np.linalg.inv(pose(cv2.Rodrigues(rvec)[0], tvec.ravel())), seen, draw_it


class Camera(threading.Thread):
    def __init__(self, node, label, guide, board, K, settings):
        super().__init__(daemon=True)
        self.node, self.label, self.guide, self.board, self.K, self.settings = node, label, guide, board, K, settings
        self.jpeg, self.T = None, None
        self.state = {'label': label, 'guide': guide, 'open': False}

    def smooth(self, T):
        if self.T is None:
            self.T = T
            return T
        R = .7 * self.T[:3, :3] + .3 * T[:3, :3]
        u, _, vt = np.linalg.svd(R)
        self.T = pose(u @ vt, .7 * self.T[:3, 3] + .3 * T[:3, 3])
        return self.T

    def run(self):
        cap = cv2.VideoCapture(self.node, cv2.CAP_V4L2)
        if not self.guide:  # USB cameras send MJPEG; the RealSense RGB stream is raw only
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, 15)  # several cameras behind one USB 2 hub tear frames at 30 fps
        while True:
            ok, img = cap.read()
            if not ok:
                self.state = {'label': self.label, 'guide': self.guide, 'open': False}
                time.sleep(.2)
                continue
            state = {'label': self.label, 'guide': self.guide, 'open': True, 'board': False}
            if self.guide:
                T, seen, det = self.board.camera(img, self.K)
                state.update(markers=seen[0], corners=seen[1])
                if T is None:
                    self.T = None
                else:
                    goal = target(self.settings['height'])
                    T = self.smooth(T)
                    det(img)
                    draw(img, T, self.K, goal)
                    state.update(board=True, T=np.round(T, 5).tolist(), **advice(T, goal))
            self.state = state
            self.jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def cameras():
    """One colour node per USB camera (as cam_stream.py), with its name and whether it is a RealSense."""
    groups = {}
    for node in sorted(glob.glob('/dev/video*'), key=lambda n: int(n[10:])):
        name = open(f'/sys/class/video4linux/{os.path.basename(node)}/name').read().strip()
        if 'HP 5MP' not in name:
            dev = os.path.dirname(os.path.realpath(f'/sys/class/video4linux/{os.path.basename(node)}/device'))
            groups.setdefault(dev, []).append((node, name))
    found = []
    for dev, nodes in groups.items():
        best = None
        if 'RealSense' in nodes[0][1]:  # only the RGB interface: the depth one also streams colour, but lights the IR projector
            nodes = [(n, name) for n, name in nodes if open(f'/sys/class/video4linux/{os.path.basename(n)}/device/interface')
                     .read().strip().endswith('RGB') and open(f'/sys/class/video4linux/{os.path.basename(n)}/index').read().strip() == '0']
        for node, name in nodes:
            cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
            for _ in range(8 if cap.isOpened() else 0):
                ok, f = cap.read()
                if ok and f is not None and f.ndim == 3:
                    score = float(abs(f[..., 0].astype(int) - f[..., 2].astype(int)).mean())
                    best = max(best or (-1, '', ''), (score, node, name))
                    break
            cap.release()
        if best:
            found.append((best[1], f'{best[2].split(":")[0]} | USB {os.path.basename(dev)} | {best[1]}',
                          'RealSense' in best[2]))
    return found


PAGE = """<html><head><meta charset="utf-8"><title>Kamera ausrichten</title><style>
body{margin:12px;font:15px sans-serif;background:#111;color:#eee}.row{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:20px}
img{width:640px;max-width:95vw;border-radius:6px;background:#000}.box{max-width:440px}.moves{font-size:22px;line-height:1.5}
.ok{color:#5f5}.no{color:#fc6}small{color:#aaa}li{margin:3px 0}input{width:70px}</style></head><body>
<div class="row"><div><b>Ziel: Bild der Simulation</b><br><img src="/reference.jpg"></div><div class="box">
<b>Im Livebild</b> (nur wenn das Board erkannt ist und richtig liegt)<ul><li>orange: Steinfeld</li>
<li>grün: Bowl gut, rot: Ausschuss, blau: Kreis</li><li>gelb: Roboterbasis, weißer Strich: Prüfstation (8 cm hoch)</li>
<li>türkis: was die Kamera am Ziel sieht; passt sie, liegt das auf dem Bildrand</li><li>rotes Kreuz: Ziel-Blickpunkt,
weißes x: Bildmitte jetzt</li></ul><b>Richtungen</b>: so, wie man hinter der Kamera steht.<br><br>
<b>Stativ zu kurz?</b> Ziel-Höhe <input id="h" placeholder="61.6"> cm <button onclick="setH()">setzen</button>
<div id="hinfo"></div></div></div><div id="cams"></div><script>
let built=false;
async function setH(){const v=document.getElementById('h').value;await fetch('/height?cm='+encodeURIComponent(v));tick();}
function text(x){if(!x.open)return '<p class="no">Kamera liefert kein Bild (belegt? Studio oder cam_stream.py)</p>';
if(!x.guide)return '<small>nur Livebild</small>';
if(!x.board)return `<p class="no">Board nicht erkannt (Marker ${x.markers}, Ecken ${x.corners}): ganz ins Bild, flach, gut beleuchtet.</p>`;
return `<div class="moves ${x.ok?'ok':'no'}">${x.moves.join('<br>')}</div><br><small>jetzt: Kamera bei ${x.pos.join(' / ')} cm,
Blickpunkt ${x.aim?x.aim.join(' / '):'-'} cm, Richtung / Neigung / Drehung ${x.angles.join(' / ')}°<br>
Ziel: Kamera bei ${x.goal_pos.join(' / ')} cm, Blickpunkt ${x.goal_aim.join(' / ')} cm, ${x.goal_angles.join(' / ')}°<br>
(x vor, y links, z hoch, ab Mitte Roboterbasis)</small>`;}
async function tick(){const s=await (await fetch('/state')).json();const c=document.getElementById('cams');
if(!built){c.innerHTML=s.cams.map((x,i)=>`<div class="row"><div><b>${x.label}</b><br><img src="/stream/${i}"></div><div class="box" id="t${i}"></div></div>`).join('');built=true;}
s.cams.forEach((x,i)=>{document.getElementById('t'+i).innerHTML=text(x);});
document.getElementById('hinfo').innerHTML=`<small>Ziel jetzt ${s.height_cm} cm hoch`+(s.missing.length?`; <span class="no">nicht ganz im Bild: ${s.missing.join(', ')}</span>`:', alles im Bild')+'</small>';}
setInterval(tick,700);tick();</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--centre-x', type=float, default=0.23, help='board pattern centre, metres forward of the base')
    p.add_argument('--centre-y', type=float, default=0., help='metres to the robot\'s left')
    p.add_argument('--yaw', type=float, default=-90., help='board x axis (top edge) from the robot x, degrees')
    p.add_argument('--grid', help='plain marker sheet instead of the ChArUco board: cols,rows,marker_mm,gap_x_mm,gap_y_mm')
    p.add_argument('--height', type=float, help='target camera height in metres, if 0.616 is out of reach')
    p.add_argument('--f', type=float, default=615., help='focal length of the live cameras in pixels at 640x480')
    p.add_argument('--reference', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       'camera_guide_reference.jpg'))
    p.add_argument('--port', type=int, default=8091)
    a = p.parse_args()
    K = np.array([[a.f, 0, W / 2], [0, a.f, H / 2], [0, 0, 1.]])
    settings, board = {'height': a.height}, Board(a.centre_x, a.centre_y, a.yaw, a.grid and [
        int(v) if i < 2 else float(v) / 1000 for i, v in enumerate(a.grid.split(','))])
    cams = [Camera(node, label, guide, board, K, settings) for node, label, guide in cameras()]
    for c in cams:
        c.start()
    reference = open(a.reference, 'rb').read() if os.path.exists(a.reference) else b''

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/state':
                goal = target(settings['height'])
                return self.send(json.dumps({'cams': [c.state for c in cams], 'height_cm': round(goal[2, 3] * 100, 1),
                                             'missing': missing(goal)}).encode(), 'application/json')
            if url.path == '/height':
                v = parse_qs(url.query).get('cm', [''])[0].replace(',', '.').strip()
                settings['height'] = float(v) / 100 if v else None
                return self.send(b'ok', 'text/plain')
            if url.path == '/reference.jpg':
                return self.send(reference, 'image/jpeg')
            if url.path.startswith('/stream/'):
                cam = cams[int(url.path.split('/')[2])]
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while True:
                        if cam.jpeg:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + cam.jpeg + b'\r\n')
                        time.sleep(1 / 15)
                except (BrokenPipeError, ConnectionResetError):
                    return
            return self.send(PAGE.encode(), 'text/html; charset=utf-8')

    for c in cams:
        print(c.label, '(guide)' if c.guide else '', flush=True)
    ThreadingHTTPServer(('0.0.0.0', a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
