"""Share the rig's cameras with other laptops as MJPEG over HTTP, without ever getting in Physical AI Studio's way.

Default: the hub only listens in on what Studio already streams. Studio's camera publishers put every frame into
shared memory (iceoryx2, /dev/shm); the hub attaches a passive reader inside Studio's container, so it opens no camera,
starts no publisher, and cannot slow Studio down (the publisher drops old frames for a slow reader instead of waiting).
A reader runs only while someone watches, and leaves as soon as Studio lets go of the camera.

    python camera_hub.py top=Top side=Side wrist=Hand          # hub name = Studio camera name

--direct: when Studio is not streaming a camera, open it directly instead (USB serial, cat
/sys/bus/usb/devices/*/serial). The hub then releases it within a second once Studio, or anyone else, holds a camera
or an arm port, but if Studio's first step is opening exactly that camera, that one open can fail. Use only when
nobody records.

    python camera_hub.py top=Top wrist=Hand --direct top=318123021706:1280x720@30 wrist=SN0001:640x480@30

Pages: / (all streams), /<name>.mjpg, /<name>.jpg, /status. Every viewer gets the newest frame only, and each frame is
JPEG-encoded once, whatever the number of viewers.
"""
import argparse
import glob
import json
import os
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

CONTAINER = 'physical-ai-studio-xpu'
WATCHED = ('/dev/video', '/dev/ttyACM', '/dev/ttyUSB', '/dev/bus/usb/')

# Runs inside Studio's container with Studio's own libraries: attaches to the publisher of one Studio camera and
# writes length-prefixed JPEG frames to stdout. Exit 2: no such camera, 3: Studio is not streaming it, 4: Studio left.
TAP = r'''
import ctypes, json, struct, sys, time, urllib.request
sys.path.insert(0, "/app/application/backend/src")
import iceoryx2 as iox2
from schemas.project_camera import CameraAdapter
from utils.camera_factory import build_camera_config
from utils.jpeg import encode_jpeg_rgb
from physicalai.capture.transport._spec import derive_service_name, normalize_camera_config
from physicalai.capture.transport._header import decode_header, decode_rgb
name, fps, quality = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
def get(path):
    out = json.load(urllib.request.urlopen("http://localhost:7860" + path, timeout=5))
    return out.get("items", out) if isinstance(out, dict) else out
if name.startswith("service:"):  # an explicit iceoryx2 service, for tests
    service = name[len("service:"):]
else:
    cam = next((c for p in get("/api/projects") for c in get("/api/projects/%s/cameras" % p["id"]) if c["name"] == name), None)
    if cam is None:
        sys.exit(2)
    service = derive_service_name(normalize_camera_config(build_camera_config(CameraAdapter.validate_python(cam))))
iox2.set_log_level(iox2.LogLevel.Error)
node = iox2.NodeBuilder.new().create(iox2.ServiceType.Ipc)
try:
    svc = node.service_builder(iox2.ServiceName.new(service)).publish_subscribe(iox2.Slice[ctypes.c_uint8]).open()
except Exception:
    sys.exit(3)
sub = svc.subscriber_builder().create()
out, period, checked = sys.stdout.buffer, 1.0 / fps, 0.0
while True:
    start = time.monotonic()
    if start - checked > 1:
        checked = start
        if len(svc.nodes) <= 2:  # only the publisher and this reader are left
            sys.exit(4)
    newest = None
    for _ in range(sub.buffer_size):
        sample = sub.receive()
        if sample is None:
            break
        newest, sample = sample, None
    if newest is not None:
        slc = newest.payload()
        payload = memoryview((ctypes.c_uint8 * slc.number_of_elements).from_address(slc.data_ptr)).toreadonly()
        frame = decode_rgb(decode_header(payload), payload)  # a copy, so the sample goes back at once
        newest = slc = payload = None
        data = encode_jpeg_rgb(frame.data, quality)
        out.write(struct.pack(">I", len(data)) + data)
        out.flush()
    time.sleep(max(0.0, period - (time.monotonic() - start)))
'''


def usb_device(selector):
    """The sysfs USB device of a camera given by USB serial or /dev/video path."""
    if selector.startswith('/dev/'):
        return os.path.dirname(os.path.realpath(f'/sys/class/video4linux/{os.path.basename(selector)}/device'))
    for usb in glob.glob('/sys/bus/usb/devices/*'):
        try:
            if open(f'{usb}/serial').read().strip() == selector:
                return usb
        except OSError:
            pass
    return None


def device_paths(usb):
    """Its /dev/video nodes and /dev/bus/usb file, and the node to stream: the RGB interface on a RealSense."""
    nodes = []
    for v in glob.glob(f'{usb}/*/video4linux/video*'):
        iface = os.path.dirname(os.path.dirname(v))
        kind = open(f'{iface}/interface').read().strip() if os.path.exists(f'{iface}/interface') else ''
        nodes.append((not kind.endswith('RGB'), open(f'{v}/index').read().strip() != '0', '/dev/' + os.path.basename(v)))
    bus = '/dev/bus/usb/%03d/%03d' % (int(open(f'{usb}/busnum').read()), int(open(f'{usb}/devnum').read()))
    return {n for *_, n in nodes} | {bus}, (min(nodes)[2] if nodes else None)


class Monitor(threading.Thread):
    """Which cameras and arm ports other processes hold, refreshed every 0.3 s (for --direct only)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.held = set()

    def run(self):
        me = str(os.getpid())
        while True:
            held = set()
            for pid in os.listdir('/proc'):
                if not pid.isdigit() or pid == me:
                    continue
                try:
                    for fd in os.listdir(f'/proc/{pid}/fd'):
                        try:
                            target = os.readlink(f'/proc/{pid}/fd/{fd}')
                        except OSError:
                            continue
                        if target.startswith(WATCHED):
                            held.add(target)
                except OSError:
                    continue
            self.held = held
            time.sleep(.3)


class Camera(threading.Thread):
    def __init__(self, name, studio, fps, quality, direct=None, monitor=None):
        super().__init__(daemon=True)
        self.name, self.studio, self.fps, self.quality, self.direct, self.monitor = name, studio, fps, quality, direct, monitor
        self.frame, self.seq, self.cache, self.viewers, self.paths = None, 0, (-1, None), 0, set()
        self.state, self.last_viewer, self.error = 'idle', 0., None
        self.new_frame, self.encoding, self.counting = threading.Condition(), threading.Lock(), threading.Lock()

    def watch(self, step):
        with self.counting:
            if step > 0 and self.viewers == 0:
                self.error = None  # a new viewer gets a fresh attempt
            self.viewers += step
            self.last_viewer = time.time()

    def wanted(self):
        return self.viewers > 0 or time.time() - self.last_viewer < 3

    def publish(self, frame):
        with self.new_frame:
            self.frame, self.seq = frame, self.seq + 1
            self.new_frame.notify_all()

    def run(self):
        while True:
            if not self.wanted():
                self.state = 'idle'
                time.sleep(.2)
                continue
            code = self.tap()
            if code in (3, 4) and self.direct and not self.blocked():
                self.stream()
            elif code is not None:
                self.state = self.error = {2: f'no Studio camera named {self.studio!r}', 3: 'Studio is not streaming it',
                                           4: 'Studio stopped streaming it'}.get(code, f'reader failed ({code})')
                self.publish(None)
                time.sleep(5)

    def tap(self):
        """Read Studio's frames through a passive reader in its container; its exit code, or None if nobody watches."""
        proc = subprocess.Popen(['docker', 'exec', '-i', CONTAINER, '/app/application/backend/.venv/bin/python', '-u',
                                 '-c', TAP, self.studio, str(self.fps), str(self.quality)],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.state = 'connecting to Studio'

        def stop_when_unwatched():  # the read below blocks while Studio sends nothing
            while proc.poll() is None:
                if not self.wanted():
                    proc.terminate()
                time.sleep(.5)
        threading.Thread(target=stop_when_unwatched, daemon=True).start()
        try:
            while self.wanted():
                head = proc.stdout.read(4)
                if len(head) < 4:
                    break
                data = proc.stdout.read(struct.unpack('>I', head)[0])
                self.state, self.error = 'from Studio', None
                self.publish(np.frombuffer(data, np.uint8))
            else:
                return None
        finally:
            if proc.poll() is None:
                proc.terminate()
            code = proc.wait()
            self.publish(None)
        return code

    def blocked(self):
        held = self.monitor.held
        return bool(held)  # Studio, a teleop or a script holds a camera or an arm: hands off

    def stream(self):
        """--direct: open the camera ourselves, and let go at once when anyone else touches a camera or an arm."""
        selector, size, fps = self.direct
        usb = usb_device(selector)
        self.paths, node = device_paths(usb) if usb else (set(), None)
        if not node:
            self.state = f'{selector} not found'
            time.sleep(2)
            return
        cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # cameras without MJPEG keep their raw format
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand over what the camera sends: JPEG bytes or raw YUYV
        self.actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.state = f'direct {self.actual[0]}x{self.actual[1]}'
        last_frame = time.time()
        while cap.isOpened() and self.wanted() and not self.blocked():
            ok, frame = cap.read()
            if ok and frame is not None:
                last_frame = time.time()
                self.publish(frame)
            elif time.time() - last_frame > 2:
                break
        cap.release()
        self.publish(None)

    def jpeg(self, after=-1, timeout=2.):
        """The newest frame as JPEG once it is newer than `after`, encoded at most once per frame; None if off."""
        with self.new_frame:  # a first call waits for a frame; later ones also wake when the source goes away
            self.new_frame.wait_for(lambda: self.seq != after and (self.frame is not None or after >= 0
                                                                   or self.error is not None), timeout)
            seq, frame = self.seq, self.frame
        if frame is None:
            return seq, None
        with self.encoding:
            if self.cache[0] != seq:
                self.cache = (seq, self.encode(frame))
            return self.cache

    def encode(self, frame):
        flat = frame.ndim == 1 or (frame.ndim == 2 and frame.shape[0] == 1)
        if flat and frame.size > 2 and frame.flat[0] == 0xFF and frame.flat[1] == 0xD8:
            return frame.tobytes()  # already JPEG: from Studio's reader or an MJPEG camera
        w, h = getattr(self, 'actual', (0, 0))
        if flat and frame.size == w * h * 2:
            frame = frame.reshape(h, w, 2)  # raw YUYV handed over as one row
        if frame.ndim == 3 and frame.shape[2] == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUYV)
        if frame.ndim != 3:
            return None
        return cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()


def serve(cams, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, kind, body):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            name, _, kind = self.path.lstrip('/').partition('.')
            cam = cams.get(name)
            if name == 'status':
                return self.reply(200, 'application/json', json.dumps(
                    {n: {'state': c.state, 'viewers': c.viewers} for n, c in cams.items()}).encode())
            if not cam or kind not in ('jpg', 'mjpg'):
                tiles = ''.join(f'<figure><img src="/{n}.mjpg"><figcaption>{n}: /{n}.mjpg</figcaption></figure>'
                                for n in cams)
                return self.reply(200, 'text/html; charset=utf-8', (
                    '<html><head><title>Cameras</title><style>body{margin:10px;background:#111;color:#ddd;font:14px '
                    'sans-serif}main{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0}img{width:640px;max-width:95vw}'
                    '</style></head><body><main>' + tiles + '</main></body></html>').encode())
            cam.watch(1)
            try:
                seq, data = cam.jpeg(after=-1, timeout=8.)  # starting a reader takes a few seconds
                if kind == 'jpg' or data is None:
                    return self.reply(200 if data else 503, 'image/jpeg' if data else 'text/plain',
                                      data or f'{cam.state}\n'.encode())
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                while data is not None:  # ends when the source goes away
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n'
                                     % len(data) + data + b'\r\n')
                    seq, data = cam.jpeg(after=seq)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                cam.watch(-1)

    server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
    server.daemon_threads = True
    server.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cameras', nargs='+', help='name=StudioCameraName')
    p.add_argument('--direct', nargs='*', default=[], help='name=usb_serial[:WIDTHxHEIGHT@FPS] (see above)')
    p.add_argument('--fps', type=float, default=15., help='frame rate taken from Studio')
    p.add_argument('--quality', type=int, default=80, help='JPEG quality')
    p.add_argument('--port', type=int, default=8090)
    a = p.parse_args()
    monitor = None
    direct = {}
    for spec in a.direct:
        name, _, rest = spec.partition('=')
        selector, _, mode = rest.partition(':')
        size, _, fps = (mode or '640x480@30').partition('@')
        direct[name] = (selector, tuple(map(int, size.split('x'))), int(fps or 30))
    if direct:
        monitor = Monitor()
        monitor.start()
    cams = {}
    for spec in a.cameras:
        name, _, studio = spec.partition('=')
        cams[name] = Camera(name, studio or name, a.fps, a.quality, direct.get(name), monitor)
    for cam in cams.values():
        cam.start()
    print(f'port {a.port}: ' + ', '.join(f'/{n}.mjpg' for n in cams) + '; readers start only while watched', flush=True)
    serve(cams, a.port)


if __name__ == '__main__':
    main()
