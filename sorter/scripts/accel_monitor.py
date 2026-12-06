#!/usr/bin/env python3
"""Live accelerator view of the demo loop on the Intel laptop: what runs on the CPU, the Arc iGPU and the NPU, how
busy each is, power, temperature and the models' latency. JSON for other pages, plus its own page.

    systemd-run --user --unit=so101-accel -p MemoryMax=512M -p Nice=10 -p CPUAffinity=12-15 \
        ~/so101-vla-env/bin/python ~/so101-accel/accel_monitor.py --port 18805 \
        --bench ~/so101-accel/bench/latest/bench.json

    page  http://<laptop>:18805/            JSON  /api/now  (latest sample, per process, models)
                                                  /api/history?since=<unix s>  (compact timeline samples)

Passive: it reads /proc, sysfs, the journal and two read-only HTTP endpoints. It opens no device and loads no model.
- CPU: /proc/stat, overall and per core type (P / E / LP-E from cpu_core/cpu_atom and the cores' max frequency).
- Arc iGPU (xe driver): the DRM fdinfo of every process that has the GPU open. drm-cycles-<engine> over
  drm-total-cycles-<engine> is that client's busy share of the engine class (as nvtop/qmassa compute it). ccs is
  compute: OpenVINO, PyTorch XPU and llama.cpp's Vulkan compute all run there. rcs is render: desktop and video.
  Frequency comes from tile0/gt0/freq0/act_freq; memory per process from drm-resident-*.
- NPU (intel_vpu): /sys/class/accel/accel0/device/npu_busy_time_us gives the busy share; frequency and memory are
  read there too, and fdinfo gives memory per process.
- Power: RAPL package-0 (the whole SoC: CPU + iGPU + NPU) and psys (the platform). Temperature: coretemp package.
- What runs where, live: the chain's journal (the policy backend line, the YOLO device line, the inspection device line).
- SmolVLA latency: the sort script's per-trial steps.csv (~/so101-data/grasp_tests/<date>/<trial>/). The pause between
  two chunks is the time the arm waits: hand-camera grab, pre-processing, inference, post-processing, one control tick.
- Gemma: the chain's /api/state plan events (wall time, tokens/s); llama-server /slots says whether it is generating.
- Per-model benchmark table (p50/p95 per device), from --bench (accel_bench.py's bench.json).
Each sample also goes to --log-dir/<date>.jsonl, for charts after the demo.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def rd(path, default=None):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return default


def rd_int(path):
    v = rd(path)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def cpulist(text):
    out = []
    for part in (text or '').split(','):
        if '-' in part:
            a, b = part.split('-')
            out += range(int(a), int(b) + 1)
        elif part.strip():
            out.append(int(part))
    return out


# ------------------------------------------------------------------------------------------------ device samplers
class Cpu:
    def __init__(self):
        self.prev = None
        n = os.cpu_count() or 1
        core, atom = cpulist(rd('/sys/devices/cpu_core/cpus')), cpulist(rd('/sys/devices/cpu_atom/cpus'))
        if core and atom:
            fmax = {c: rd_int(f'/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq') or 0 for c in atom}
            low = min(fmax.values())
            lp = [c for c in atom if fmax[c] == low] if len(set(fmax.values())) > 1 else []
            self.groups = {'P': core, 'E': [c for c in atom if c not in lp]}
            if lp:
                self.groups['LP-E'] = lp
        else:
            self.groups = {'CPU': list(range(n))}

    @staticmethod
    def _read():
        out = {}
        for ln in Path('/proc/stat').read_text().splitlines():
            if not ln.startswith('cpu'):
                break
            p = ln.split()
            v = [int(x) for x in p[1:9]]
            out[p[0]] = (sum(v), v[3] + v[4])
        return out

    def sample(self):
        try:
            now = self._read()
        except OSError:
            return {}
        out = {}
        if self.prev:
            def util(k):
                (t0, i0), (t1, i1) = self.prev[k], now[k]
                return round(100 * (1 - (i1 - i0) / (t1 - t0)), 1) if t1 > t0 else 0.0
            per = {int(k[3:]): util(k) for k in now if k != 'cpu' and k in self.prev}
            out = {'util': util('cpu'), 'cores': [per[c] for c in sorted(per)],
                   'groups': {g: round(sum(per.get(c, 0) for c in cs) / len(cs), 1) for g, cs in self.groups.items()}}
        self.prev = now
        return out


class Npu:
    def __init__(self, base='/sys/class/accel/accel0/device'):
        self.base, self.prev = base, None
        self.max_mhz = rd_int(f'{base}/npu_max_frequency_mhz')

    def sample(self, t):
        busy = rd_int(f'{self.base}/npu_busy_time_us')
        if busy is None:
            return {}
        out = {'mhz': rd_int(f'{self.base}/npu_current_frequency_mhz'), 'max_mhz': self.max_mhz,
               'mem_mb': round((rd_int(f'{self.base}/npu_memory_utilization') or 0) / 2 ** 20, 1)}
        if self.prev:
            dt = t - self.prev[0]
            out['util'] = round(min(100.0, 100 * (busy - self.prev[1]) / 1e6 / dt), 2) if dt > 0 else 0.0
        self.prev = (t, busy)
        return out


class Gpu:
    """xe: frequency of the primary GT (render/compute)."""
    def __init__(self):
        cands = sorted(glob.glob('/sys/class/drm/card*/device/tile0/gt0/freq0'))
        self.freq = cands[0] if cands else None
        self.max_mhz = rd_int(f'{self.freq}/rp0_freq') if self.freq else None

    def sample(self):
        return {'mhz': rd_int(f'{self.freq}/act_freq'), 'max_mhz': self.max_mhz} if self.freq else {}


class Rapl:
    NAMES = {'package-0': 'package_W', 'psys': 'psys_W', 'core': 'cores_W'}

    def __init__(self):
        self.dom = {}
        for d in sorted(glob.glob('/sys/class/powercap/intel-rapl:*')):
            name = rd(f'{d}/name')
            if name in self.NAMES and self.NAMES[name] not in self.dom and rd_int(f'{d}/energy_uj') is not None:
                self.dom[self.NAMES[name]] = (f'{d}/energy_uj', rd_int(f'{d}/max_energy_range_uj') or 2 ** 32)
        self.prev = None

    def sample(self, t):
        e = {k: rd_int(p) for k, (p, _) in self.dom.items()}
        out = {}
        if self.prev:
            t0, e0 = self.prev
            for k, v in e.items():
                if v is None or e0.get(k) is None or t <= t0:
                    continue
                de = v - e0[k]
                out[k] = round((de + (self.dom[k][1] if de < 0 else 0)) / 1e6 / (t - t0), 2)
        self.prev = (t, e)
        return out


def temperature():
    for h in glob.glob('/sys/class/hwmon/hwmon*'):
        if rd(f'{h}/name') == 'coretemp':
            v = rd_int(f'{h}/temp1_input')
            return round(v / 1000, 1) if v else None
    return None


# ------------------------------------------------------------------------------------------------ per process
LABELS = [  # (pattern in the command line, label, role)
    ('src.chain.server', 'chain server + sort script', 'SmolVLA policy, PatchCore, YOLO detector/classifier'),
    ('smolvla_grasp_test', 'sort script', 'SmolVLA grasp/release'),
    ('llama-server', 'Gemma 4 E4B planner', 'llama.cpp, Vulkan backend'),
    ('physicalai-studio', 'Physical AI Studio', 'Pi0.5 (not in the loop)'),
    ('accel_bench', 'benchmark', 'accel_bench.py'),
    ('smolvla_ov_export', 'export', 'smolvla_ov_export.py'),
    ('station_capture', 'station capture', 'PatchCore + classifier'),
    ('gnome-shell', 'desktop', 'compositor'), ('Xwayland', 'desktop', 'compositor'),
    ('pi05_server', 'Pi0.5 server (Studio)', 'Pi0.5 policy, PyTorch XPU'),
    ('grasp_pi05', 'grasp script: Pi0.5', 'client of the Pi0.5 server'),
    ('pi05_studio_policy', 'Pi0.5 client', 'pi05_studio_policy.py'),
    ('policy_compare', 'HIL comparison', 'policy_compare.py (operator prompts)'),
    ('studio_import', 'Studio import', 'model import into Studio'),
    ('gemma_backend_bench', 'Gemma comparison', 'llama.cpp vs OpenVINO GenAI'),
    ('gemma_micro', 'Gemma comparison', 'llama.cpp vs OpenVINO GenAI'),
    ('ov_f16_probe', 'f16 probe', 'ov_f16_probe.py'),
    ('accel_monitor', 'accelerator monitor', 'this page'),
    ('localsearch', 'file indexer', 'GNOME LocalSearch'),
    ('firefox', 'browser', 'pages'), ('chrome', 'browser', 'pages'),
]


def label_of(pid):
    cmd = (rd(f'/proc/{pid}/cmdline', '') or '').replace('\0', ' ')
    for pat, name, role in LABELS:
        if pat in cmd:
            if pat == 'smolvla_grasp_test':           # which checkpoint: the HIL runs differ only in -c
                args = cmd.split()
                ck = next((args[i + 1] for i, x in enumerate(args[:-1]) if x in ('-c', '--checkpoint')), None)
                if ck:
                    return f'grasp script: {Path(ck).name}', name
            return name, role
    comm = rd(f'/proc/{pid}/comm') or str(pid)
    if comm.startswith('python'):                     # an unknown Python job: name it by its script
        script = next((Path(x).name for x in cmd.split() if x.endswith('.py')), None)
        if script:
            return script, ''
    return comm, ''


class Top:
    """Every process: CPU % since the last call and resident memory, summed per label (what uses the CPU and RAM)."""
    def __init__(self):
        self.prev, self.hz, self.page = {}, os.sysconf('SC_CLK_TCK'), os.sysconf('SC_PAGE_SIZE')
        self.names = {}

    def sample(self, t):
        cpu, rss, cur = {}, {}, {}
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                st = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                jiff, pages = int(st[11]) + int(st[12]), int(st[21])
            except (OSError, IndexError, ValueError):
                continue
            cur[pid] = jiff
            prev = self.prev.get(pid)
            busy = (jiff - prev) / self.hz / (t - self.t0) * 100 if prev is not None and t > self.t0 else 0.0
            gb = pages * self.page / 2 ** 30
            if busy < 2 and gb < 0.5:
                continue
            name = self.names.get(pid) or self.names.setdefault(pid, label_of(pid)[0])
            cpu[name] = cpu.get(name, 0.0) + busy
            rss[name] = rss.get(name, 0.0) + gb
        self.prev, self.t0 = cur, t
        self.names = {p: n for p, n in self.names.items() if p in cur}
        top_cpu = dict(sorted(((n, round(v, 1)) for n, v in cpu.items() if v >= 5), key=lambda x: -x[1])[:6])
        top_rss = dict(sorted(((n, round(v, 1)) for n, v in rss.items() if v >= 1), key=lambda x: -x[1])[:6])
        return top_cpu, top_rss

    t0 = 0.0


def memory():
    m = {}
    for ln in (rd('/proc/meminfo', '') or '').splitlines():
        k, _, v = ln.partition(':')
        if k in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
            m[k] = int(v.split()[0]) / 2 ** 20
    if not m:
        return {}
    return {'mem_used_gb': round(m['MemTotal'] - m['MemAvailable'], 1), 'mem_avail_gb': round(m['MemAvailable'], 1),
            'swap_used_gb': round(m.get('SwapTotal', 0) - m.get('SwapFree', 0), 1)}


class Clients:
    """DRM clients per process (fdinfo): GPU engine busy share and memory; NPU memory."""
    def __init__(self, rescan_s=5.0):
        self.rescan_s, self.t_scan, self.fds, self.prev, self.cpu_prev = rescan_s, 0.0, {}, {}, {}
        self.hz = os.sysconf('SC_CLK_TCK')

    def scan(self):
        fds = {}
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            try:
                for fd in os.listdir(f'/proc/{pid}/fd'):
                    try:
                        t = os.readlink(f'/proc/{pid}/fd/{fd}')
                    except OSError:
                        continue
                    if t.startswith('/dev/dri/renderD') or t.startswith('/dev/dri/card'):
                        fds.setdefault(int(pid), []).append((fd, 'gpu'))
                    elif t.startswith('/dev/accel/'):
                        fds.setdefault(int(pid), []).append((fd, 'npu'))
            except OSError:
                continue
        self.fds, self.t_scan = fds, time.monotonic()

    @staticmethod
    def _fdinfo(pid, fd):
        d = {}
        try:
            for ln in open(f'/proc/{pid}/fdinfo/{fd}'):
                k, _, v = ln.partition(':')
                if k.startswith('drm-'):
                    d[k] = v.strip()
        except OSError:
            pass
        return d

    @staticmethod
    def _kib(v):
        p = v.split()
        try:
            n = float(p[0])
        except (ValueError, IndexError):
            return 0.0
        return n * {'KiB': 1, 'MiB': 1024, 'GiB': 1024 ** 2}.get(p[1] if len(p) > 1 else 'KiB', 1 / 1024)

    def sample(self, t):
        if time.monotonic() - self.t_scan > self.rescan_s:
            self.scan()
        procs, seen, dev = [], set(), {}
        for pid, fds in self.fds.items():
            gpu_mem = npu_mem = 0.0
            eng = {}
            for fd, kind in fds:
                info = self._fdinfo(pid, fd)
                cid = (info.get('drm-pdev'), info.get('drm-client-id'))
                if not info or cid in seen:
                    continue
                seen.add(cid)
                if kind == 'npu':
                    npu_mem += sum(self._kib(v) for k, v in info.items() if k.startswith('drm-resident-'))
                    continue
                gpu_mem += sum(self._kib(v) for k, v in info.items() if k.startswith('drm-resident-'))
                for k, v in info.items():
                    m = re.fullmatch(r'drm-cycles-(\w+)', k)
                    if not m:
                        continue
                    c = m.group(1)
                    try:
                        cyc, tot = int(v), int(info.get(f'drm-total-cycles-{c}', '0'))
                    except ValueError:
                        continue
                    cap = int(info.get(f'drm-engine-capacity-{c}', '1') or 1)
                    p = self.prev.get((cid, c))
                    self.prev[(cid, c)] = (cyc, tot)
                    if p and tot > p[1]:
                        eng[c] = eng.get(c, 0.0) + 100.0 * max(0, cyc - p[0]) / (tot - p[1]) / cap
            try:
                st = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                jiff = int(st[11]) + int(st[12])
            except (OSError, IndexError, ValueError):
                continue
            pc = self.cpu_prev.get(pid)
            self.cpu_prev[pid] = (t, jiff)
            cpu = round(100 * (jiff - pc[1]) / self.hz / (t - pc[0]), 1) if pc and t > pc[0] else None
            name, role = label_of(pid)
            procs.append({'pid': pid, 'name': name, 'role': role, 'cpu': cpu,
                          'gpu': {c: round(u, 1) for c, u in eng.items() if u > 0.05},
                          'gpu_mem_mb': round(gpu_mem / 1024), 'npu_mem_mb': round(npu_mem / 1024, 1)})
            for c, u in eng.items():
                dev[c] = dev.get(c, 0.0) + u
        procs.sort(key=lambda p: -(sum(p['gpu'].values()) + (p['cpu'] or 0) / 100))
        return procs, {c: round(min(100.0, u), 1) for c, u in dev.items()}


# ------------------------------------------------------------------------------------------------ models and latency
def steps_pauses(path, tick_s=1 / 30):
    """Per chunk of one trial: the time the arm waited between the last action of a chunk and the first of the next."""
    import csv
    rows = list(csv.DictReader(open(path)))
    out, prev = [], None
    for r in rows:
        if r.get('step') == '0' and prev is not None:
            try:
                out.append(round((float(r['t']) - float(prev['t'])) * 1000))
            except (KeyError, ValueError):
                pass
        prev = r
    return out, len({r.get('prediction') for r in rows})


class Policy:
    def __init__(self, root):
        self.root, self.cache = Path(root).expanduser(), {}

    def latest(self):
        days = sorted(d for d in self.root.glob('20??-??-??') if d.is_dir())[-1:]
        files = [f for d in days for f in d.glob('*/steps.csv')]
        if not files:
            return None
        f = max(files, key=lambda p: p.stat().st_mtime)
        m = f.stat().st_mtime
        if self.cache.get(f, (None,))[0] != m:
            try:
                pauses, chunks = steps_pauses(f)
            except Exception:
                return None
            srt = sorted(pauses)
            self.cache = {f: (m, {'trial': f'{f.parent.parent.name}/{f.parent.name}', 'updated': m, 'chunks': chunks,
                                  'pause_ms': pauses[-12:],
                                  'pause_median_ms': srt[len(srt) // 2] if srt else None})}
        return self.cache[f][1]


class Journal:
    """What the chain loaded, from its journal since the unit started: the policy backend, the detector's and the
    inspection's devices, and the sort script's own per-trial chunk time ("N predictions (X s each)": pre-processing
    + inference + post-processing, the first chunk after a load included)."""
    PAT = r'policy smolvla on|auto inspection:|inference on (NPU|GPU|CPU)|predictions \('

    def __init__(self, unit):
        self.unit, self.found, self.t = unit, {}, 0.0

    def poll(self):
        if time.monotonic() - self.t < 15:
            return self.found
        self.t = time.monotonic()
        try:
            since = subprocess.run(['systemctl', '--user', 'show', self.unit, '-p', 'ActiveEnterTimestamp', '--value'],
                                   capture_output=True, text=True, timeout=3).stdout.strip()
            cmd = ['journalctl', '--user', '-u', self.unit, '-g', self.PAT, '-o', 'short-iso', '--no-pager', '-n', '300']
            out = subprocess.run(cmd + (['--since', since] if since else ['-b']), capture_output=True, text=True,
                                 timeout=5).stdout
        except Exception:
            return self.found
        found, chunks = {}, []
        for ln in out.splitlines():
            m = re.search(r'policy (\w+) on (.+?), cameras', ln)
            if m:
                b = m.group(2)
                b = ('PyTorch ' + b.replace(' (bf16 True)', ' bf16').replace(' (bf16 False)', '')
                     if not b.startswith('OpenVINO') else b.replace(' (bf16 False)', ''))
                if b != found.get('policy_backend'):
                    chunks = []                   # another backend: the trials before it ran the old one
                found['policy_backend'] = b
            m = re.search(r'inference on (NPU|GPU|CPU)', ln)
            if m:
                found['detector_device'] = m.group(1)
            m = re.search(r'auto inspection: (.+?) \(clean', ln)
            if m:
                found['inspection'] = m.group(1)
            m = re.search(r'T(\d\d:\d\d:\d\d).*?(\d+) predictions \(([\d.]+) s each\)', ln)
            if m:
                chunks.append({'clock': m.group(1), 'n': int(m.group(2)), 'ms': round(float(m.group(3)) * 1000)})
        found['chunk_ms'] = chunks[-10:]
        self.found = found
        return found


class Chain:
    def __init__(self, url, llama):
        self.url, self.llama, self.rev, self.state, self.plans, self.ids = url, llama, None, {}, deque(maxlen=20), set()
        self.gemma_busy, self.t_state, self.t_slots = None, 0.0, 0.0

    def poll(self):
        now = time.monotonic()
        if self.url and now - self.t_state >= 2.0:
            self.t_state = now
            try:
                q = f'?after={self.rev}' if self.rev is not None else ''
                with urllib.request.urlopen(f'{self.url}/api/state{q}', timeout=2) as r:
                    if r.status == 200:
                        d = json.load(r)
                        self.rev = d.get('rev')
                        self.state = {'phase': d.get('phase'), 'mode': d.get('mode'), 'ok': True,
                                      'stages': [{k: s.get(k) for k in ('id', 'backend', 'status', 'latency_ms', 'runs')}
                                                 for s in d.get('stages', [])]}
                        for e in d.get('events', []):
                            if e.get('stage') == 'plan' and e.get('id') not in self.ids:
                                self.ids.add(e.get('id'))
                                self.plans.append(plan_event(e))
            except Exception as exc:
                self.state = {**(self.state or {}), 'ok': False, 'error': type(exc).__name__}
                self.rev = None
        if self.llama and now - self.t_slots >= 1.0:
            self.t_slots = now
            try:
                with urllib.request.urlopen(f'{self.llama}/slots', timeout=1) as r:
                    self.gemma_busy = any(s.get('is_processing') for s in json.load(r))
            except Exception:
                self.gemma_busy = None


def plan_event(e):
    d = e.get('data') or {}
    out = {'clock': e.get('clock'), 'kind': e.get('kind'), 'text': (e.get('text') or '')[:120]}
    m = re.search(r'\((\d+) ms, (\d+) tok at ([\d.]+)/s', e.get('text') or '')
    if m:
        out.update(ms=int(m.group(1)), tokens=int(m.group(2)), tok_s=float(m.group(3)))
    for k in ('wall_ms', 'ms', 'tok_s', 'tokens_per_s', 'completion_tokens', 'prompt_new', 'prompt_cached'):
        if isinstance(d.get(k), (int, float)):
            out[k] = d[k]
    return out


class Hil:
    """The hardware-in-the-loop comparison while it runs (policy_compare.py's log + the grasp script's own log): per
    policy counted runs, successes (operator: held, no intervention), inside / outside the zone, ms per prediction."""
    def __init__(self, root):
        self.root, self.t, self.data = Path(root).expanduser(), 0.0, None

    def poll(self):
        if time.monotonic() - self.t < 10:
            return self.data
        self.t = time.monotonic()
        import csv
        from datetime import datetime
        day = time.strftime('%Y-%m-%d')
        comp = self.root / f'policy_compare_{day}.csv'
        if not comp.exists():
            self.data = None
            return None
        try:
            runs = list(csv.DictReader(open(comp)))
            glog = list(csv.DictReader(open(self.root / f'{day}.csv'))) if (self.root / f'{day}.csv').exists() else []
        except OSError:
            return self.data
        gt = [(datetime.fromisoformat(g['time']).timestamp(), g) for g in glog if g.get('time')]
        pol = {}
        for r in runs:
            if '(repeated)' in (r.get('intervention') or '') or r.get('block') == 'warmup':
                continue
            q = pol.setdefault(r['policy'], {'policy': r['policy'], 'runs': 0, 'success': 0, 'inside': [0, 0],
                                             'outside': [0, 0], '_ms': []})
            ok = r.get('operator') == 'held' and not (r.get('intervention') or '').strip()
            q['runs'] += 1
            q['success'] += ok
            z = q['inside' if r.get('spot', '').startswith('Z') else 'outside']
            z[0] += ok
            z[1] += 1
            try:
                t0, t1 = datetime.fromisoformat(r['start']).timestamp(), datetime.fromisoformat(r['end']).timestamp()
                m = [g for t, g in gt if t0 - 1 <= t <= t1 + 2]
                if m and m[-1].get('prediction_s'):
                    q['_ms'].append(float(m[-1]['prediction_s']) * 1000)
            except (KeyError, ValueError):
                pass
        for q in pol.values():
            ms = sorted(q.pop('_ms'))
            q['prediction_ms_median'] = round(ms[len(ms) // 2]) if ms else None
        last = [{k: r.get(k) for k in ('policy', 'spot', 'brick', 'operator', 'intervention', 'end')} for r in runs[-4:]]
        self.data = {'log': comp.name, 'policies': list(pol.values()), 'last': last[::-1]}
        return self.data


# ------------------------------------------------------------------------------------------------ the monitor
class Monitor:
    def __init__(self, a):
        self.a = a
        self.cpu, self.npu, self.gpu, self.rapl, self.clients, self.top = Cpu(), Npu(), Gpu(), Rapl(), Clients(), Top()
        self.policy, self.journal, self.chain = Policy(a.grasp_logs), Journal(a.unit), Chain(a.chain, a.llama)
        self.hil = Hil(a.grasp_logs)
        self.hist = deque(maxlen=int(a.keep_s * a.hz))
        self.now, self.lock = {}, threading.Lock()
        self.bench = self._bench()
        Path(a.log_dir).expanduser().mkdir(parents=True, exist_ok=True)
        log = Path(a.log_dir).expanduser() / f'{time.strftime("%Y-%m-%d")}.jsonl'
        if log.exists():                         # a restart keeps the timeline: the last keep_s seconds of the log
            cut = time.time() - a.keep_s
            for ln in log.read_text().splitlines()[-int(a.keep_s * a.hz * 2):]:
                try:
                    s = json.loads(ln)
                except ValueError:
                    continue
                if s.get('t', 0) >= cut:
                    self.hist.append(s)

    def _bench(self):
        if not self.a.bench:
            return None
        try:
            return json.loads(Path(self.a.bench).expanduser().read_text())
        except (OSError, ValueError):
            return None

    def tick(self):
        t, wall = time.monotonic(), time.time()
        procs, eng = self.clients.sample(t)
        cpu, npu, gpu, power = self.cpu.sample(), self.npu.sample(t), self.gpu.sample(), self.rapl.sample(t)
        gpu.update(util=eng.get('ccs', 0.0), render=eng.get('rcs', 0.0), engines=eng,
                   mem_mb=sum(p['gpu_mem_mb'] for p in procs))
        self.chain.poll()
        cpu_by, rss_by = self.top.sample(t)
        mem = memory()
        sample = {'t': round(wall, 2), 'cpu': cpu.get('util'), 'gpu': gpu.get('util'), 'gpu_render': gpu.get('render'),
                  'npu': npu.get('util'), 'gpu_mhz': gpu.get('mhz'), 'npu_mhz': npu.get('mhz'), **power,
                  'temp_C': temperature(), 'phase': (self.chain.state or {}).get('phase'), 'gemma': self.chain.gemma_busy,
                  'gpu_by': {p['name']: p['gpu']['ccs'] for p in procs if p['gpu'].get('ccs', 0) >= 1},
                  'cpu_by': cpu_by, 'rss_by': rss_by, **mem}
        now = {'t': wall, 'host': os.uname().nodename, 'cpu': cpu, 'gpu': gpu, 'npu': npu, 'power': power,
               'temp_C': sample['temp_C'], 'procs': [p for p in procs if p['gpu'] or p['npu_mem_mb'] or (p['cpu'] or 0) >= 5][:10],
               'chain': self.chain.state, 'gemma_busy': self.chain.gemma_busy, 'plans': list(self.chain.plans)[-6:],
               'policy': self.policy.latest(), 'loaded': self.journal.poll(), 'bench': self.bench,
               'mem_avail_gb': mem.get('mem_avail_gb'), 'mem_used_gb': mem.get('mem_used_gb'), 'cpu_by': cpu_by, 'rss_by': rss_by,
               'hil': self.hil.poll(),
               'running': next((n for n in list(sample['gpu_by']) + list(cpu_by)
                                if n.startswith(('grasp script', 'Pi0.5 server'))), None)}
        with self.lock:
            self.hist.append(sample)
            self.now = now
        with open(Path(self.a.log_dir).expanduser() / f'{time.strftime("%Y-%m-%d")}.jsonl', 'a') as f:
            f.write(json.dumps(sample) + '\n')

    @staticmethod
    def _mem_avail():
        for ln in (rd('/proc/meminfo', '') or '').splitlines():
            if ln.startswith('MemAvailable:'):
                return round(int(ln.split()[1]) / 2 ** 20, 1)
        return None

    def run(self):
        period = 1 / self.a.hz
        while True:
            t0 = time.monotonic()
            try:
                self.tick()
            except Exception as exc:  # keep sampling whatever one source does
                print('tick failed:', repr(exc), flush=True)
            time.sleep(max(0.05, period - (time.monotonic() - t0)))


def serve(mon, bind, port):
    page = PAGE.encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype='application/json'):
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ('/', '/index.html'):
                return self._send(page, 'text/html; charset=utf-8')
            with mon.lock:
                if u.path == '/api/now':
                    return self._send(json.dumps(mon.now).encode())
                if u.path == '/api/history':
                    since = float(parse_qs(u.query).get('since', ['0'])[0] or 0)
                    return self._send(json.dumps([s for s in mon.hist if s['t'] > since]).encode())
            self.send_error(404)
    ThreadingHTTPServer((bind, port), H).serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=18805)
    p.add_argument('--bind', default='0.0.0.0')
    p.add_argument('--hz', type=float, default=2.0)
    p.add_argument('--keep-s', type=float, default=900, help='timeline kept in memory')
    p.add_argument('--chain', default='http://127.0.0.1:18800', help="the chain server ('' = none)")
    p.add_argument('--llama', default='http://<robot-laptop-ip>:18790', help="llama-server ('' = none)")
    p.add_argument('--unit', default='so101-chain', help='systemd user unit of the chain (journal)')
    p.add_argument('--grasp-logs', default='~/so101-data/grasp_tests')
    p.add_argument('--bench', help="accel_bench.py's bench.json: per-model latency per device")
    p.add_argument('--log-dir', default='~/so101-accel/telemetry')
    p.add_argument('--once', action='store_true', help='two samples, print the second, exit')
    a = p.parse_args()
    mon = Monitor(a)
    if a.once:
        mon.tick()
        time.sleep(1.0)
        mon.tick()
        print(json.dumps(mon.now, indent=1))
        return
    threading.Thread(target=mon.run, daemon=True).start()
    print(f'accelerator monitor on http://{a.bind}:{a.port}/', flush=True)
    serve(mon, a.bind, a.port)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>SO-101 on Intel Core Ultra: accelerators</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark;--bg:#0b0b0b;--card:#191919;--line:#303030;--axis:#474747;--fg:#efefef;--mut:#9c9c9c;
 --cpu:#338ced;--gpu:#e76624;--npu:#00a888;--run:#1f3350;--gem:#9887ef}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.35 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;align-items:baseline;gap:16px;padding:14px 22px;border-bottom:1px solid var(--line);flex-wrap:wrap}
h1{font-size:20px;margin:0;font-weight:650}.sub{color:var(--mut)}.pill{margin-left:auto;padding:3px 10px;border-radius:999px;background:#242424;color:var(--mut)}
.pill b{color:var(--fg)}main{padding:16px 22px;display:grid;gap:16px}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}@media(max-width:1000px){.row{grid-template-columns:1fr!important}}
.card{background:var(--card);border:1px solid rgba(255,255,255,.10);border-radius:10px;padding:14px 16px;position:relative}
.card h2{margin:0 0 2px;font-size:15px;font-weight:600;color:var(--mut)}
.big{font-size:44px;font-weight:700;line-height:1.05}.big small{font-size:16px;color:var(--mut);font-weight:500;margin-left:6px}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:baseline}
.kv{color:var(--mut);font-size:13px}.kv b{color:var(--fg);font-weight:600}
.runs{margin-top:8px;font-size:13px}.runs div{padding:3px 0;border-top:1px dashed var(--line)}.runs .m{color:var(--fg)}.runs .d{color:var(--mut)}
svg{display:block;width:100%;overflow:visible}.bars{display:flex;gap:6px;margin-top:6px}.bars div{flex:1}
.bar{height:6px;background:#2a2a2a;border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;border-radius:3px}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:500}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.dev{display:inline-block;padding:1px 7px;border-radius:4px;font-size:12px;font-weight:600;color:#fff}
.dCPU{background:var(--cpu)}.dGPU{background:var(--gpu)}.dNPU{background:var(--npu)}.dno{background:#555}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin:4px 0 6px}.legend span{color:var(--mut);font-size:13px}
.legend i{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle;border-radius:2px}
.legend i.blk{height:10px;width:12px}.note{color:var(--mut);font-size:12.5px}
#tip{position:absolute;pointer-events:none;background:#242424;border:1px solid rgba(255,255,255,.12);border-radius:6px;padding:6px 9px;
 font-size:12.5px;display:none;white-space:nowrap;box-shadow:0 4px 14px rgba(0,0,0,.4);z-index:3}#tip b{font-variant-numeric:tabular-nums}
</style></head><body>
<header><h1>SO-101 sorter on one Intel laptop: what runs where</h1><span class="sub">Core Ultra X9 388H · Arc B390 iGPU · NPU 5 · OpenVINO 2026.5</span>
<span class="pill" id="phase">chain: <b>–</b></span></header>
<main>
<div class="row">
 <div class="card"><h2><span class="sw" style="background:var(--cpu)"></span>CPU · 4 P + 8 E + 4 LP-E cores</h2><div class="big" id="vCPU">–</div>
  <svg id="sCPU" height="44"></svg><div class="bars" id="gCPU"></div><div class="kv" id="kCPU"></div><div class="runs" id="rCPU"></div></div>
 <div class="card"><h2><span class="sw" style="background:var(--gpu)"></span>Arc B390 iGPU · compute engine</h2><div class="big" id="vGPU">–</div>
  <svg id="sGPU" height="44"></svg><div class="kv" id="kGPU"></div><div class="runs" id="rGPU"></div></div>
 <div class="card"><h2><span class="sw" style="background:var(--npu)"></span>NPU 5 · AI Boost</h2><div class="big" id="vNPU">–</div>
  <svg id="sNPU" height="44"></svg><div class="kv" id="kNPU"></div><div class="runs" id="rNPU"></div></div>
</div>
<div class="card" id="tlcard"><h2>Last 5 minutes</h2>
 <div class="legend"><span><i style="background:var(--cpu)"></i>CPU busy %</span><span><i style="background:var(--gpu)"></i>iGPU compute busy %</span>
 <span><i style="background:var(--npu)"></i>NPU busy %</span><span><i class="blk" style="background:var(--run)"></i>arm running a task</span>
 <span><i class="blk" style="background:var(--gem)"></i>Gemma generating</span></div>
 <svg id="tl" height="190"></svg><div class="note" style="margin:8px 0 2px">SoC power (RAPL package: CPU + iGPU + NPU), W</div><svg id="pw" height="64"></svg>
 <div id="tip"></div></div>
<div class="card" id="hilcard" style="display:none"><h2>Hardware in the loop: policies on the real arm (live)</h2>
 <div class="kv" id="hilrun"></div><table id="hil"></table><div class="note" id="hilnote" style="margin-top:6px"></div></div>
<div class="row" style="grid-template-columns:1.35fr 1fr">
 <div class="card"><h2>Models in the loop: device, precision, latency</h2><table id="models"></table><div class="note" id="mnote" style="margin-top:6px"></div></div>
 <div class="card"><h2>Who uses the accelerators right now</h2><table id="procs"></table>
  <div class="note" style="margin-top:6px">iGPU % = share of the compute (ccs) engine, from each process's DRM fdinfo (xe driver); NPU memory from the NPU driver.</div></div>
</div>
</main>
<script>
const $=id=>document.getElementById(id);let hist=[],last=Date.now()/1000-320,now={};  // first fetch: the timeline's 5 min only
const C={cpu:'#338ced',gpu:'#e76624',npu:'#00a888',grid:'#303030',axis:'#474747',mut:'#9c9c9c',fg:'#efefef',run:'#1f3350',gem:'#9887ef'};
const fmt=(v,d=0)=>v==null||isNaN(v)?'–':Number(v).toFixed(d);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function spark(svg,vals,color){const W=svg.clientWidth||300,H=44,n=vals.length;if(n<2){svg.innerHTML='';return}
 const pts=vals.map((v,i)=>`${(i/(n-1)*W).toFixed(1)},${(H-2-Math.min(v??0,100)/100*(H-4)).toFixed(1)}`).join(' ');
 svg.innerHTML=`<line x1="0" x2="${W}" y1="${H-1}" y2="${H-1}" stroke="${C.axis}"/><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>`}
const SPAN=300;
function frame(svg,H,ymax,ticks,unit,key){const W=svg.clientWidth||900,L=34,R=86,t1=Date.now()/1000,t0=t1-SPAN,iw=W-L-R;
 const x=t=>L+(t-t0)/SPAN*iw,y=v=>H-16-Math.min(v,ymax)/ymax*(H-24);const h=hist.filter(s=>s.t>=t0-2);let o='';
 for(let i=0;i<h.length-1;i++){const s=h[i],e=h[i+1],a=Math.max(L,x(s.t)),w=Math.max(1,x(e.t)-a);
  if(s.phase==='running')o+=`<rect x="${a}" y="4" width="${w}" height="${H-20}" fill="${C.run}"/>`;
  if(s.gemma)o+=`<rect x="${a}" y="${H-27}" width="${w}" height="10" fill="${C.gem}" opacity=".85"/>`}
 for(const g of ticks){o+=`<line x1="${L}" x2="${L+iw}" y1="${y(g)}" y2="${y(g)}" stroke="${g?C.grid:C.axis}"/><text x="${L-6}" y="${y(g)+4}" fill="${C.mut}" font-size="11" text-anchor="end">${g}${unit}</text>`}
 for(const m of [-300,-240,-180,-120,-60,0])o+=`<text x="${x(t1+m)}" y="${H-2}" fill="${C.mut}" font-size="11" text-anchor="middle">${m?(m/60)+' min':'now'}</text>`;
 return {o,h,x,y,L,iw,t0,W}}
function series(f,h,key,color,label,ymax,ends){const pts=h.filter(s=>s[key]!=null&&s.t>=f.t0);if(!pts.length)return '';
 const p=pts.map(s=>`${f.x(s.t).toFixed(1)},${f.y(Math.min(s[key],ymax)).toFixed(1)}`).join(' ');const e=pts[pts.length-1];
 if(label&&ends)ends.push({x:f.x(e.t)+6,y:f.y(Math.min(e[key],ymax))+4,t:`${label} ${fmt(e[key],e[key]<10?1:0)}`});
 else if(label)return `<polyline points="${p}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/><text x="${f.x(e.t)+6}" y="${f.y(Math.min(e[key],ymax))+4}" fill="${C.fg}" font-size="12">${label} ${fmt(e[key],e[key]<10?1:0)}</text>`;
 return `<polyline points="${p}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>`}
function labels(ends){ends.sort((a,b)=>b.y-a.y);for(let i=1;i<ends.length;i++)ends[i].y=Math.min(ends[i].y,ends[i-1].y-13);  // keep them 13 px apart
 return ends.map(e=>`<text x="${e.x}" y="${e.y}" fill="${C.fg}" font-size="12">${e.t}</text>`).join('')}
function timeline(){const tl=$('tl'),f=frame(tl,190,100,[0,50,100],'%'),ends=[];
 tl.innerHTML=f.o+series(f,f.h,'npu',C.npu,'NPU',100,ends)+series(f,f.h,'cpu',C.cpu,'CPU',100,ends)+series(f,f.h,'gpu',C.gpu,'iGPU',100,ends)+labels(ends)+'<g id="xh"></g>';
 const pw=$('pw'),vals=f.h.map(s=>s.package_W||0),mx=Math.max(60,...vals),g=frame(pw,64,mx,[0,Math.round(mx/2)],' W');
 pw.innerHTML=g.o+series(g,g.h,'package_W','#c8c8c8','SoC',mx)+'<g id="xh2"></g>';tl._f=f;pw._f=g}
function hover(ev){const tl=$('tl'),f=tl._f;if(!f)return;const r=tl.getBoundingClientRect(),mx=ev.clientX-r.left;
 if(mx<f.L||mx>f.L+f.iw){$('tip').style.display='none';$('xh').innerHTML='';$('xh2').innerHTML='';return}
 const t=f.t0+(mx-f.L)/f.iw*SPAN;let best=null;for(const s of f.h)if(!best||Math.abs(s.t-t)<Math.abs(best.t-t))best=s;if(!best)return;
 const X=f.x(best.t);$('xh').innerHTML=`<line x1="${X}" x2="${X}" y1="4" y2="174" stroke="${C.mut}" stroke-dasharray="3 3"/>`+
  ['cpu','gpu','npu'].filter(k=>best[k]!=null).map(k=>`<circle cx="${X}" cy="${f.y(best[k])}" r="4" fill="${C[k]}" stroke="#191919" stroke-width="2"/>`).join('');
 $('xh2').innerHTML=`<line x1="${$('pw')._f.x(best.t)}" x2="${$('pw')._f.x(best.t)}" y1="4" y2="48" stroke="${C.mut}" stroke-dasharray="3 3"/>`;
 const d=new Date(best.t*1000).toLocaleTimeString();const tip=$('tip');
 tip.innerHTML=`<div style="color:${C.mut}">${d} · ${esc(best.phase||'')}${best.gemma?' · Gemma generating':''}</div>`+
  `<div><span class="sw" style="background:${C.cpu}"></span>CPU <b>${fmt(best.cpu)}%</b></div><div><span class="sw" style="background:${C.gpu}"></span>iGPU <b>${fmt(best.gpu,1)}%</b> @ ${fmt(best.gpu_mhz)} MHz</div>`+
  `<div><span class="sw" style="background:${C.npu}"></span>NPU <b>${fmt(best.npu,1)}%</b></div><div>SoC <b>${fmt(best.package_W,1)} W</b> · ${fmt(best.temp_C)} °C</div>`;
 const cr=$('tlcard').getBoundingClientRect();tip.style.display='block';const tw=tip.offsetWidth;
 tip.style.left=Math.min(cr.width-tw-8,ev.clientX-cr.left+14)+'px';tip.style.top=(ev.clientY-cr.top+12)+'px'}
$('tl').addEventListener('mousemove',hover);$('tl').addEventListener('mouseleave',()=>{$('tip').style.display='none';$('xh').innerHTML='';$('xh2').innerHTML=''});
function devtag(d){const u=(d||'').toUpperCase();const k=u.includes('NPU')?'NPU':u.includes('GPU')||u.includes('XPU')?'GPU':u.includes('CPU')?'CPU':'no';
 return `<span class="dev d${k}">${k==='GPU'?'iGPU':esc(u||'?')}</span>`}
const med=a=>{if(!a.length)return null;const s=[...a].sort((x,y)=>x-y);return s[Math.floor(s.length/2)]};
function polname(n){const s=((n.chain||{}).stages||[]).find(s=>s.id==='policy');return s?String(s.backend||'').replace('sort:',''):''}
function models(n){const b=n.bench&&n.bench.mapping||[];const L=n.loaded||{};const rows=[];
 const pol=n.policy;const pl=(n.plans||[]).filter(p=>p.tok_s).slice(-1)[0];const ch=(L.chunk_ms||[]).slice(1);
 for(const m of b){let live='';
  if(m.live==='policy'&&(ch.length||pol))live=(ch.length?`<b>${fmt(med(ch.map(c=>c.ms)))} ms</b>/chunk in the loop <span class="note">(${[polname(n),L.policy_backend||'?'].filter(Boolean).map(esc).join(', ')}, ${ch.length} trials)</span><br>`:'')+
   (pol?`arm waits <b>${fmt(pol.pause_median_ms)} ms</b> between chunks <span class="note">(${esc(pol.trial.split('/')[1])})</span>`:'');
  if(m.live==='gemma'&&pl)live=`<b>${fmt(pl.tok_s,1)} tok/s</b>, ${fmt(pl.ms/1000,1)} s per tool call <span class="note">(${esc(pl.clock)})</span>`;
  if(m.live==='detector'&&L.detector_device)live=`loaded on ${esc(L.detector_device)}`;
  rows.push(`<tr><td>${esc(m.model)}</td><td>${devtag(m.device)}</td><td>${esc(m.precision||'')}</td><td class="n">${fmt(m.p50_ms,1)}</td><td class="n">${fmt(m.p95_ms,1)}</td><td class="n">${esc(m.speedup||'')}</td><td>${live}</td></tr>`)}
 $('models').innerHTML=`<tr><th>model</th><th>device</th><th>runtime, precision</th><th class="n">p50 ms</th><th class="n">p95 ms</th><th class="n">vs CPU</th><th>live</th></tr>`+rows.join('');
 $('mnote').textContent=(n.bench&&n.bench.note)||'';
 const per={CPU:[],GPU:[],NPU:[]};for(const m of b)(per[m.device]||[]).push(m);
 for(const d of ['CPU','GPU','NPU'])$('r'+d).innerHTML=(per[d]||[]).map(m=>`<div><span class="m">${esc(m.model)}</span> <span class="d">· ${esc(m.precision||'')}${m.p50_ms!=null?' · '+fmt(m.p50_ms,1)+' ms':''}</span></div>`).join('')+(d==='CPU'?`<div class="d">control loop 30 Hz, IK, cameras, planner logic</div>`:'');
 if(L.policy_backend)$('rGPU').innerHTML+=`<div class="d">loaded now: SmolVLA ${esc(polname(n))} on <b>${esc(L.policy_backend)}</b></div>`;
 if(L.detector_device)$('r'+(['CPU','GPU','NPU'].includes(L.detector_device)?L.detector_device:'CPU')).innerHTML+=`<div class="d">loaded now: brick detector on <b>${esc(L.detector_device)}</b></div>`;
 if(L.inspection)$('rNPU').innerHTML+=`<div class="d">loaded now: ${esc(L.inspection)}</div>`}
function procs(n){$('procs').innerHTML=`<tr><th>process</th><th class="n">CPU %</th><th class="n">iGPU %</th><th class="n">GPU mem GB</th><th class="n">NPU mem MB</th></tr>`+
 (n.procs||[]).map(p=>`<tr><td>${esc(p.name)}<div class="note">${esc(p.role||'')}</div></td><td class="n">${fmt(p.cpu)}</td><td class="n">${fmt((p.gpu||{}).ccs||0,1)}</td><td class="n">${fmt((p.gpu_mem_mb||0)/1024,1)}</td><td class="n">${p.npu_mem_mb?fmt(p.npu_mem_mb,1):''}</td></tr>`).join('')}
function hil(n){const d=n.hil;$('hilcard').style.display=d?'':'none';if(!d)return;
 $('hilrun').innerHTML=`running now: <b>${esc(n.running||'nothing')}</b> · RAM used <b>${fmt(n.mem_used_gb,1)} GB</b> · log ${esc(d.log)}`;
 const pc=(a)=>a[1]?`${a[0]}/${a[1]}`:'–';
 $('hil').innerHTML=`<tr><th>policy</th><th class="n">success</th><th class="n">rate</th><th class="n">inside zone</th><th class="n">outside</th><th class="n">ms per prediction</th></tr>`+
  d.policies.map(q=>`<tr><td>${esc(q.policy)}</td><td class="n">${q.success}/${q.runs}</td><td class="n">${q.runs?Math.round(100*q.success/q.runs)+' %':'–'}</td><td class="n">${pc(q.inside)}</td><td class="n">${pc(q.outside)}</td><td class="n">${fmt(q.prediction_ms_median)}</td></tr>`).join('');
 $('hilnote').textContent='last runs: '+d.last.map(r=>`${r.policy} ${r.spot}: ${r.operator}${r.intervention?' ('+r.intervention+')':''}`).join(' · ')}
function render(){const n=now;if(!n.t)return;const h=hist.slice(-240);hil(n);
 $('vCPU').innerHTML=`${fmt(n.cpu.util)}<small>% busy</small>`;$('vGPU').innerHTML=`${fmt(n.gpu.util,1)}<small>% busy</small>`;$('vNPU').innerHTML=`${fmt(n.npu.util,1)}<small>% busy</small>`;
 spark($('sCPU'),h.map(s=>s.cpu),C.cpu);spark($('sGPU'),h.map(s=>s.gpu),C.gpu);spark($('sNPU'),h.map(s=>s.npu),C.npu);
 const g=n.cpu.groups||{};$('gCPU').innerHTML=Object.entries(g).map(([k,v])=>`<div><div class="kv">${k} <b>${fmt(v)}%</b></div><div class="bar"><i style="width:${v}%;background:var(--cpu)"></i></div></div>`).join('');
 const p=n.power||{};$('kCPU').innerHTML=`SoC <b>${fmt(p.package_W,1)} W</b> · platform <b>${fmt(p.psys_W,1)} W</b> · package <b>${fmt(n.temp_C)} °C</b> · free RAM <b>${fmt(n.mem_avail_gb,1)} GB</b>`;
 $('kGPU').innerHTML=`clock <b>${fmt(n.gpu.mhz)}</b> / ${fmt(n.gpu.max_mhz)} MHz · GPU memory <b>${fmt((n.gpu.mem_mb||0)/1024,1)} GB</b> · render engine <b>${fmt(n.gpu.render,1)}%</b>`;
 $('kNPU').innerHTML=`clock <b>${fmt(n.npu.mhz)}</b> / ${fmt(n.npu.max_mhz)} MHz · memory <b>${fmt(n.npu.mem_mb)} MB</b>`;
 const c=n.chain||{};$('phase').innerHTML=`chain: <b>${c.ok===false?'not reachable':esc(c.phase||'–')}</b>${n.gemma_busy?' · <b>Gemma generating</b>':''}`;
 models(n);procs(n);timeline()}
async function poll(){try{const r=await fetch('/api/history?since='+last);const add=await r.json();if(add.length){hist=hist.concat(add);last=add[add.length-1].t;if(hist.length>2000)hist=hist.slice(-2000)}
 now=await (await fetch('/api/now')).json();render()}catch(e){console.error(e)}setTimeout(poll,1000)}
poll();
</script></body></html>
"""

if __name__ == '__main__':
    main()
