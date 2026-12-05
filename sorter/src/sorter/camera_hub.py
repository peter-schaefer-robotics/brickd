"""Share the rig's cameras with other laptops while Physical AI Studio is not using them: MJPEG over HTTP.

Studio always has priority. The hub opens a camera only while someone watches it, and releases every camera within a
second as soon as any other program (Studio, a teleop, a script) holds a camera, a RealSense or an arm port. Studio
keeps its direct camera access; nothing of Studio's runs through the hub. Run it as the same user as Studio (intel),
otherwise it cannot see what Studio holds.

    python camera_hub.py top=318123021706:1920x1080@30 side=344223025255:1280x720@15 wrist=SN0001:640x480@30

A camera is given by its USB serial (cat /sys/bus/usb/devices/*/serial) or a /dev/video path; for a RealSense the hub
takes its RGB stream, so the IR projector stays off. --free side: also serve that camera while Studio is busy, as long
as nobody else holds it (for cameras outside Studio's environment).

Pages: / (all streams), /<name>.mjpg, /<name>.jpg, /status. Low overhead: MJPEG cameras pass through undecoded, raw
ones are encoded once per frame whatever the number of viewers, and each viewer gets the newest frame only.
"""
import argparse
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

WATCHED = ('/dev/video', '/dev/ttyACM', '/dev/ttyUSB', '/dev/bus/usb/')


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
    """Which watched devices other processes hold, refreshed every 0.3 s."""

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
    def __init__(self, name, selector, width, height, fps, quality, monitor, free):
        super().__init__(daemon=True)
        self.name, self.selector, self.size, self.fps, self.quality = name, selector, (width, height), fps, quality
        self.monitor, self.free = monitor, free
        self.frame, self.seq, self.cache, self.viewers, self.paths = None, 0, (-1, None), 0, set()
        self.state = 'idle'
        self.new_frame, self.encoding, self.counting = threading.Condition(), threading.Lock(), threading.Lock()

    def watch(self, step):
        with self.counting:
            self.viewers += step

    def blocked(self):
        """Studio (or anyone else) holds this camera, or, unless it is free, any camera or arm."""
        held = self.monitor.held
        return bool(held & self.paths) or (not self.free and bool(held))

    def run(self):
        while True:
            usb = usb_device(self.selector)
            self.paths, node = device_paths(usb) if usb else (set(), None)
            if not node:
                self.state = 'not found'
            elif self.blocked():
                self.state = 'Studio has priority'
            elif self.viewers:
                self.stream(node)
                continue
            else:
                self.state = 'idle'
            time.sleep(.2)

    def stream(self, node):
        cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # cameras without MJPEG keep their raw format
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand over what the camera sends: JPEG bytes or raw YUYV
        self.actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.state = f'streaming {self.actual[0]}x{self.actual[1]} @ {cap.get(cv2.CAP_PROP_FPS):g}'
        last_frame = last_viewer = time.time()
        while cap.isOpened():
            if self.blocked():
                self.state = 'Studio has priority'
                break
            if self.viewers:
                last_viewer = time.time()
            elif time.time() - last_viewer > 3:
                break
            ok, frame = cap.read()
            if ok and frame is not None:
                last_frame = time.time()
                with self.new_frame:
                    self.frame, self.seq = frame, self.seq + 1
                    self.new_frame.notify_all()
            elif time.time() - last_frame > 2:
                break
        cap.release()
        with self.new_frame:
            self.frame = None
            self.new_frame.notify_all()

    def jpeg(self, after=-1, timeout=2.):
        """The newest frame as JPEG once it is newer than `after`, encoded at most once per frame; None if off."""
        with self.new_frame:
            self.new_frame.wait_for(lambda: self.seq != after and self.frame is not None, timeout)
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
            return frame.tobytes()  # MJPEG straight from the camera
        w, h = getattr(self, 'actual', self.size)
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
            if cam.blocked():
                return self.reply(503, 'text/plain', b'Studio has priority: camera in use\n')
            cam.watch(1)
            try:
                seq, data = cam.jpeg(after=-1, timeout=4.)
                if kind == 'jpg' or data is None:
                    return self.reply(200 if data else 503, 'image/jpeg' if data else 'text/plain',
                                      data or f'{cam.state}\n'.encode())
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                while data is not None:  # ends when the camera is released, e.g. because Studio needs it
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
    p.add_argument('cameras', nargs='+', help='name=serial_or_/dev/videoN[:WIDTHxHEIGHT@FPS], default 640x480@30')
    p.add_argument('--free', nargs='*', default=[], help='cameras to serve even while Studio is busy (if not held)')
    p.add_argument('--port', type=int, default=8090)
    p.add_argument('--quality', type=int, default=85, help='JPEG quality for raw streams')
    a = p.parse_args()
    monitor = Monitor()
    monitor.start()
    cams = {}
    for spec in a.cameras:
        name, _, rest = spec.partition('=')
        selector, _, mode = rest.partition(':')
        size, _, fps = (mode or '640x480@30').partition('@')
        width, height = map(int, size.split('x'))
        cams[name] = Camera(name, selector, width, height, int(fps or 30), a.quality, monitor, name in a.free)
    for cam in cams.values():
        cam.start()
    print(f'port {a.port}: ' + ', '.join(f'/{n}.mjpg' for n in cams) + '; cameras open only while watched', flush=True)
    serve(cams, a.port)


if __name__ == '__main__':
    main()
