"""What uses which part of the chip (owner 2026-12-06: "an endpoint to see what part is using how much of which part of
the chip, so we can build a UI showing off how well things use the whole chip").

Intel Core Ultra X9 388H (Panther Lake): 16 CPU cores (grouped by their max clock into P / E / LP-E), the Xe iGPU
(xe driver: render/compute GT `gt0`, media GT `gt1`), the NPU (intel_vpu, /sys/class/accel/accel0), shared memory.

Two kinds of numbers, both in one snapshot (`ChipMonitor.snapshot()`, served as GET /api/chip by the chain server, or
standalone: `python -m src.chain.chipstat --port 18805`):

  measured by the hardware / kernel (sampled every `period` s, deltas over the last period)
    cpu        total %, % per core type, % per process of interest, % per thread of the chain process (Python thread
               names: camera reader, tracker, live video, the sort script, ...; native library threads grouped by name)
    gpu        busy % of each GT (gtidle residency), clock (act_freq), and per process: % of each engine class (render,
               compute, copy, video) from the xe DRM fdinfo cycle counters + shared GPU memory (drm-resident-gtt)
    npu        busy % (npu_busy_time_us), clock, memory; the processes that have the NPU open
    power      W per RAPL zone (package, core, dram) when readable
  measured by the chain itself (`record(name, ms, device)` around every model call)
    components per model / stage: device it runs on, calls/s, mean and last latency, and busy ms per second
               = how much of its device it occupies (e.g. the brick YOLO on the NPU, the grasp policy on the GPU)

Everything is read from /proc and /sys, no extra packages; a part that cannot be read is reported as null.
"""
from __future__ import annotations

import glob
import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

DRM_CARD = next(iter(sorted(glob.glob("/sys/class/drm/card*/device/tile0"))), None)
NPU_DIR = Path("/sys/class/accel/accel0/device")
RAPL = sorted(glob.glob("/sys/class/powercap/intel-rapl:*"))
ENGINE_NAMES = {"rcs": "render", "ccs": "compute", "bcs": "copy", "vcs": "video", "vecs": "video-enhance"}
WINDOW_S = 10.0

# ---- components: timed by the chain ---------------------------------------------------------------------------------
_lock = threading.Lock()
_calls: dict[str, deque] = defaultdict(lambda: deque(maxlen=600))
_device: dict[str, str] = {}


def record(name: str, ms: float, device: str):
    """One call of a model / stage: how long it ran (ms) and on what (e.g. 'NPU (OpenVINO)')."""
    with _lock:
        _calls[name].append((time.time(), float(ms)))
        _device[name] = device


class timed:
    """with timed("brick segmentation (YOLO11n-seg)", "NPU (OpenVINO)"): ..."""

    def __init__(self, name, device):
        self.name, self.device = name, device

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        record(self.name, 1000 * (time.perf_counter() - self.t0), self.device)
        return False


def dev_label(d) -> str:
    d = str(d or "").lower()
    if "npu" in d:
        return "NPU (OpenVINO)"
    if "gpu" in d:
        return "GPU (OpenVINO)"
    if "xpu" in d:
        return "GPU (PyTorch XPU)"
    return "CPU"


def components(window: float = WINDOW_S) -> list[dict]:
    now = time.time()
    out = []
    with _lock:
        for name, dq in _calls.items():
            recent = [ms for t, ms in dq if now - t <= window]
            last = dq[-1] if dq else None
            out.append({"name": name, "device": _device.get(name), "calls_per_s": round(len(recent) / window, 2),
                        "mean_ms": round(sum(recent) / len(recent), 1) if recent else None,
                        "last_ms": round(last[1], 1) if last else None,
                        "last_s_ago": round(now - last[0], 1) if last else None,
                        "busy_ms_per_s": round(sum(recent) / window, 1),
                        "device_share_pct": round(100 * sum(recent) / (1000 * window), 1)})
    return sorted(out, key=lambda c: -c["busy_ms_per_s"])


# ---- readers ------------------------------------------------------------------------------------------------------
def _read(path, cast=str):
    try:
        return cast(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def _cpu_times():
    """Per-cpu (busy, total) jiffies from /proc/stat."""
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu") and line[3:4].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            idle = v[3] + v[4]
            out[int(f[0][3:])] = (sum(v) - idle, sum(v))
    return out


def _core_types():
    """cpu -> 'P' / 'E' / 'LP-E' by max clock (Panther Lake has three core kinds; one level -> 'core')."""
    mx = {}
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*"):
        n = int(d.rsplit("cpu", 1)[1])
        mx[n] = _read(f"{d}/cpufreq/cpuinfo_max_freq", int) or 0
    # P-cores: within 15 % of the top clock (the 388H's favoured cores turbo a bit higher than the other P-cores:
    # 1 + 3 cores), then E-cores, then LP-E cores
    top = max(mx.values() or [0])
    rest = sorted({v for v in mx.values() if v < 0.85 * top}, reverse=True)
    names = ["E", "LP-E"] if len(rest) == 2 else (["E"] if len(rest) == 1 else [f"tier{i + 1}" for i in range(len(rest))])
    return {n: "P" if v >= 0.85 * top else names[rest.index(v)] for n, v in mx.items()}


def _proc_jiffies(pid, tid=None):
    p = f"/proc/{pid}/task/{tid}/stat" if tid else f"/proc/{pid}/stat"
    try:
        s = Path(p).read_text()
    except OSError:
        return None
    rest = s[s.rfind(")") + 2:].split()
    return int(rest[11]) + int(rest[12])


def _comm(pid, tid=None):
    return _read(f"/proc/{pid}/task/{tid}/comm" if tid else f"/proc/{pid}/comm") or "?"


def _drm_clients(pid):
    """xe fdinfo of one process -> {client_id: {engine: (cycles, total_cycles)}, mem_kib}."""
    clients, mem = {}, 0
    for fi in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            txt = Path(fi).read_text()
        except OSError:
            continue
        if "drm-driver:\txe" not in txt:
            continue
        kv = dict(line.split(":\t", 1) for line in txt.splitlines() if ":\t" in line)
        cid = kv.get("drm-client-id")
        if cid in clients:
            continue
        eng = {}
        for k, v in kv.items():
            if k.startswith("drm-cycles-"):
                e = k[len("drm-cycles-"):]
                tot = kv.get(f"drm-total-cycles-{e}")
                if tot is not None:
                    eng[e] = (int(v), int(tot))
        clients[cid] = eng
        mem += int(kv.get("drm-resident-gtt", "0").split()[0]) + int(kv.get("drm-resident-system", "0").split()[0])
    return clients, mem


def _gpu_pids():
    """Processes with the GPU render node or the NPU open."""
    gpu, npu = set(), set()
    for d in glob.glob("/proc/[0-9]*/fd"):
        pid = int(d.split("/")[2])
        try:
            for fd in os.listdir(d):
                try:
                    t = os.readlink(f"{d}/{fd}")
                except OSError:
                    continue
                if t.startswith("/dev/dri/renderD") or t.startswith("/dev/dri/card"):
                    gpu.add(pid)
                elif t.startswith("/dev/accel/"):
                    npu.add(pid)
        except OSError:
            continue
    return gpu, npu


def _label(pid):
    """A readable name for a process: what it is in this project."""
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return "?"
    if "llama-server" in cmd:
        return "Gemma planner (llama.cpp, Vulkan)"
    if "src.chain.server" in cmd:
        return "chain server (sort rig, policy, tracker, inspection)"
    if "serve.py" in cmd and "console" in cmd:
        return "twin console"
    if "firefox" in cmd:
        return "kiosk browser"
    if "gnome-shell" in cmd or "Xorg" in cmd or "Xwayland" in cmd:
        return "desktop"
    return Path(cmd.split()[0]).name if cmd.strip() else _comm(pid)


def _thermals():
    """Temperatures (C): coretemp package + per core, every thermal zone by type, NVMe, Wi-Fi; fans (rpm)."""
    temps, fans = {}, {}
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        name = _read(f"{h}/name") or Path(h).name
        for f in glob.glob(f"{h}/temp*_input"):
            v = _read(f, int)
            if v is None:
                continue
            lab = _read(f.replace("_input", "_label")) or f"{name} {Path(f).name.split('_')[0]}"
            key = lab if name == "coretemp" else f"{name}: {lab}"
            temps[key] = round(v / 1000, 1)
        for f in glob.glob(f"{h}/fan*_input"):
            v = _read(f, int)
            if v is not None:
                fans[f"{name} {Path(f).name.split('_')[0]}"] = v
    zones = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        t = _read(f"{z}/temp", int)
        if t is not None and t > 1000:
            zones[f"{_read(f'{z}/type')} ({Path(z).name})"] = round(t / 1000, 1)
    cores = [v for k, v in temps.items() if k.startswith("Core ")]
    return {"package_c": temps.get("Package id 0"), "cores_max_c": max(cores) if cores else None,
            "cores_mean_c": round(sum(cores) / len(cores), 1) if cores else None, "sensors_c": temps,
            "zones_c": zones, "fans_rpm": fans}


def _battery():
    out = {}
    for b in glob.glob("/sys/class/power_supply/BAT*"):
        pw = _read(f"{b}/power_now", int)
        out[Path(b).name] = {"status": _read(f"{b}/status"), "capacity_pct": _read(f"{b}/capacity", int),
                             "power_w": round(pw / 1e6, 2) if pw is not None else None}
    for a in glob.glob("/sys/class/power_supply/A[CD]*"):
        out["ac_online"] = _read(f"{a}/online") == "1"
    return out or None


def _clocks(types):
    by = defaultdict(list)
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*"):
        n = int(d.rsplit("cpu", 1)[1])
        f = _read(f"{d}/cpufreq/scaling_cur_freq", int)
        if f:
            by[types.get(n, "core")].append(f / 1000)
    return {k: round(sum(v) / len(v)) for k, v in by.items()}


def _memory():
    kv = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        kv[k] = int(v.split()[0])
    tot, av = kv.get("MemTotal", 0), kv.get("MemAvailable", 0)
    return {"total_gib": round(tot / 2 ** 20, 1), "used_gib": round((tot - av) / 2 ** 20, 1),
            "swap_used_gib": round((kv.get("SwapTotal", 0) - kv.get("SwapFree", 0)) / 2 ** 20, 1)}


class ChipMonitor:
    def __init__(self, period: float = 1.0, thread_names: dict | None = None):
        self.period = period
        self.thread_names = thread_names       # callable -> {native tid: name} for the own process (chain server)
        self.types = _core_types()
        self._snap = {"t": None}
        self._prev = None
        self._lock = threading.Lock()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="chipstat")
            self._thread.start()
        return self

    def snapshot(self) -> dict:
        with self._lock:
            snap = dict(self._snap)
        snap["components"] = components()
        return snap

    def _run(self):
        while True:
            try:
                self._sample()
            except Exception as exc:              # telemetry must never take anything down
                with self._lock:
                    self._snap = {**self._snap, "error": f"{type(exc).__name__}: {exc}"}
            time.sleep(self.period)

    def _raw(self):
        gpu_pids, npu_pids = _gpu_pids()
        me = os.getpid()
        own_threads = {}
        for t in glob.glob(f"/proc/{me}/task/*"):
            tid = int(t.rsplit("/", 1)[1])
            own_threads[tid] = _proc_jiffies(me, tid)
        drm = {p: _drm_clients(p) for p in gpu_pids}
        drm = {p: v for p, v in drm.items() if v[0]}           # only real xe GPU clients (not every display handle)
        procs = set(drm) | set(npu_pids) | {me}
        return {
            "t": time.monotonic(), "cpu": _cpu_times(),
            "procs": {p: _proc_jiffies(p) for p in procs},
            "threads": own_threads,
            "drm": drm,
            "gpu_pids": gpu_pids, "npu_pids": npu_pids,
            "gt_idle": {gt: _read(f"{DRM_CARD}/{gt}/gtidle/idle_residency_ms", int) for gt in ("gt0", "gt1")} if DRM_CARD else {},
            "npu_busy_us": _read(NPU_DIR / "npu_busy_time_us", int),
            "rapl": {(_read(f"{z}/name") or z): _read(f"{z}/energy_uj", int) for z in RAPL},
        }

    def _sample(self):
        cur = self._raw()
        prev, self._prev = self._prev, cur
        if prev is None:
            return
        dt = cur["t"] - prev["t"]
        hz = os.sysconf("SC_CLK_TCK")
        ncpu = max(1, len(cur["cpu"]))
        # CPU
        per = {}
        for c, (b, t) in cur["cpu"].items():
            pb, pt = prev["cpu"].get(c, (b, t))
            per[c] = 100.0 * (b - pb) / max(1, t - pt)
        by_type = defaultdict(list)
        for c, v in per.items():
            by_type[self.types.get(c, "core")].append(v)
        procs = []
        for p, j in cur["procs"].items():
            pj = prev["procs"].get(p)
            if j is None or pj is None:
                continue
            procs.append({"pid": p, "name": _label(p), "cpu_pct_of_one_core": round(100.0 * (j - pj) / hz / dt, 1)})
        names = self.thread_names() if self.thread_names else {}
        threads = defaultdict(float)
        for tid, j in cur["threads"].items():
            pj = prev["threads"].get(tid)
            if j is None or pj is None:
                continue
            nm = names.get(tid) or f"{_comm(os.getpid(), tid)} (native)"
            threads[nm] += 100.0 * (j - pj) / hz / dt
        # GPU
        gpu_procs = []
        for p, (clients, mem) in cur["drm"].items():
            pc = prev["drm"].get(p, ({}, 0))[0]
            eng = defaultdict(float)
            for cid, e in clients.items():
                for k, (cyc, tot) in e.items():
                    pcy, ptot = pc.get(cid, {}).get(k, (cyc, tot))
                    if tot > ptot:
                        eng[ENGINE_NAMES.get(k, k)] += 100.0 * (cyc - pcy) / (tot - ptot)
            gpu_procs.append({"pid": p, "name": _label(p), "engines_pct": {k: round(v, 1) for k, v in eng.items() if v > 0.05},
                              "shared_mem_mib": round(mem / 1024, 1)})
        gts = {}
        for gt, idle in cur["gt_idle"].items():
            pidle = prev["gt_idle"].get(gt)
            if idle is not None and pidle is not None:
                gts[{"gt0": "render+compute", "gt1": "media"}[gt]] = {
                    "busy_pct": round(max(0.0, 100.0 - 100.0 * (idle - pidle) / (1000 * dt)), 1),
                    "clock_mhz": _read(f"{DRM_CARD}/{gt}/freq0/act_freq", int) or _read(f"{DRM_CARD}/{gt}/freq0/cur_freq", int)}
        # NPU
        npu = None
        if cur["npu_busy_us"] is not None and prev["npu_busy_us"] is not None:
            npu = {"busy_pct": round(min(100.0, 100.0 * (cur["npu_busy_us"] - prev["npu_busy_us"]) / (1e6 * dt)), 1),
                   "clock_mhz": _read(NPU_DIR / "npu_current_frequency_mhz", int),
                   "max_clock_mhz": _read(NPU_DIR / "npu_max_frequency_mhz", int),
                   "memory_mib": round((_read(NPU_DIR / "npu_memory_utilization", int) or 0) / 2 ** 20, 1),
                   "processes": [{"pid": p, "name": _label(p)} for p in sorted(cur["npu_pids"])]}
        # power (RAPL; "package minus cores" = the rest of the SoC: GPU, NPU, memory controller, uncore)
        power = {}
        for z, e in cur["rapl"].items():
            pe = prev["rapl"].get(z)
            if e is not None and pe is not None and e >= pe:
                power[z] = round((e - pe) / 1e6 / dt, 2)
        if "package-0" in power and "core" in power:
            power["package minus cores (GPU, NPU, uncore)"] = round(max(0.0, power["package-0"] - power["core"]), 2)
        snap = {
            "t": round(time.time(), 2), "period_s": round(dt, 2),
            "cpu": {"total_pct": round(sum(per.values()) / ncpu, 1),
                    "by_core_type": {k: {"cores": len(v), "mean_pct": round(sum(v) / len(v), 1)} for k, v in by_type.items()},
                    "per_core_pct": {str(c): round(v, 1) for c, v in sorted(per.items())},
                    "processes": sorted(procs, key=lambda x: -x["cpu_pct_of_one_core"]),
                    "chain_threads_pct_of_one_core": {k: round(v, 1) for k, v in sorted(threads.items(), key=lambda kv: -kv[1]) if v >= 0.1}},
            "gpu": {"gts": gts, "processes": sorted(gpu_procs, key=lambda x: -sum(x["engines_pct"].values()))},
            "npu": npu,
            "power_w": power or None,
            "thermal": _thermals(),
            "battery": _battery(),
            "cpu_clock_mhz_by_core_type": _clocks(self.types),
            "memory": _memory(),
        }
        with self._lock:
            self._snap = snap


def python_thread_names() -> dict:
    """native thread id -> Python thread name, for the chain server's own threads."""
    return {t.native_id: t.name for t in threading.enumerate() if getattr(t, "native_id", None)}


if __name__ == "__main__":                       # standalone: system-level numbers without the chain
    import argparse
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=18805)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--once", action="store_true", help="print one snapshot and exit")
    a = ap.parse_args()
    mon = ChipMonitor(thread_names=python_thread_names).start()
    if a.once:
        time.sleep(2.2)
        print(json.dumps(mon.snapshot(), indent=1))
        raise SystemExit(0)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(mon.snapshot()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    ThreadingHTTPServer((a.bind, a.port), H).serve_forever()
