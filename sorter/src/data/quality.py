"""Speed/decisiveness + execution-quality judge for pick-and-place demonstrations and rollouts.

One numeric trace format serves simulation (``SimTraceRecorder``) and real teleoperation
(build a ``Trace`` from recorded joints, commands, FK and servo load; sim-only fields stay None).

``judge(trace)`` returns metrics, flag/reject reasons, a 0-100 score and per-frame
chunk weights from analytic task progress. Phases come from the gripper command:

    approach  : start -> first close onset
    grasp     : close onset -> TCP lifted 20 mm
    transport : lift -> release (open) onset
    release   : release onset -> end of recorded frames

Protected windows (close onset +0.4 s, open onset +0.3 s) are never penalised as stalls.
Thresholds are explicit in ``JudgeConfig``; calibrate them on accepted teacher demos.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class Trace:
    fps: float
    q: np.ndarray                      # (N, 6) measured joints (rad); gripper last
    action: np.ndarray                 # (N, 6) commanded joints
    tcp: np.ndarray                    # (N, 3) TCP position (m) from FK
    gripper_open: float
    gripper_closed: float
    recorded: np.ndarray | None = None  # (N,) bool; False = unrecorded verification frames
    exempt: np.ndarray | None = None    # (N,) bool; recorded but deliberately waiting (e.g. yielding to a human hand)
    tcp_rot: np.ndarray | None = None   # (N, 3, 3) TCP frame (x approach, z jaw-closing axis)
    target_pos: np.ndarray | None = None  # (N, 3) target brick position
    target_rot: np.ndarray | None = None  # (N, 3, 3)
    target_size: np.ndarray | None = None  # (3,)
    target_xyz0: np.ndarray | None = None  # (3,) target estimate at episode start (real: detector)
    jaw_contacts: np.ndarray | None = None  # (N,) jaws touching the target (0..2)
    robot_force: np.ndarray | None = None   # (N,) max contact force on non-jaw robot links (N)
    jaw_table_force: np.ndarray | None = None  # (N,) max jaw-to-environment force, excluding the target (N)
    others_pos: np.ndarray | None = None    # (N, M, 3) non-target bricks
    others_yaw: np.ndarray | None = None    # (N, M)
    bin_pos: np.ndarray | None = None       # (3,) destination receptacle origin
    bin_half: np.ndarray | None = None      # (2,) inner half extent (box) or (r, r) for a bowl
    tracking_error: np.ndarray | None = None  # (N, 6) command - measured (rad)
    load_residual: np.ndarray | None = None   # (N, 6) torque - gravity model (N m)


@dataclass
class JudgeConfig:
    still_speed: float = 0.005        # m/s TCP
    still_grip_speed: float = 0.05    # rad/s
    protect_close_s: float = 0.4
    protect_open_s: float = 0.3
    dead_hold_s: tuple = (0.4, 1.0)           # flag, reject
    idle_fraction: tuple = (0.10, 0.25)
    approach_dwell_s: tuple = (1.2, 2.5)
    oscillation_s: tuple = (0.5, 1.5)
    osc_amplitude_deg: tuple = (0.3, 3.0)
    submovements: tuple = (3, 5)              # per approach / transport phase
    fumbles: tuple = (1, 2)                   # extra close events before lift
    progress_reversals: tuple = (1, 2)
    pace_ratio: tuple = (1.8, 2.8)
    path_efficiency: tuple = (1.6, 2.2)
    grasp_lateral_mm: tuple = (6.0, 12.0)     # square; oblong uses x1.6 along its long axis
    grasp_yaw_deg: tuple = (8.0, 15.0)
    lift_lag_mm: tuple = (5.0, 10.0)
    slip_mm: tuple = (3.0, 8.0)
    slip_deg: tuple = (5.0, 15.0)
    robot_force_n: tuple = (1.5, 5.0)
    jaw_table_force_n: tuple = (3.0, 8.0)
    load_residual_nm: tuple = (0.8, 1.4)
    tracking_error_rad: tuple = (0.15, 0.25)
    collateral_mm: tuple = (5.0, 15.0)
    collateral_deg: tuple = (5.0, 20.0)
    jerk_rms: tuple = (60.0, 150.0)           # rad/s^3 over arm joints, smoothed
    release_height_mm: tuple = (60.0, 90.0)   # teacher clears bowl rims (~50 mm drop)
    settle_s: tuple = (0.5, 1.0)
    bounce_mm: tuple = (8.0, 20.0)
    tilt_deg: tuple = (15.0, 35.0)
    # ("fork" picks): the brick must be clamped by BOTH jaws while carried and stay level right
    # after the lift; a brick hanging on one jaw / skewered and tilting is rejected, not taught.
    carry_one_jaw_frac: tuple = (0.03, 0.10)
    carry_tilt_deg: tuple = (12.0, 20.0)
    bin_offset: tuple = (0.6, 0.9)
    drag_mm: tuple = (3.0, 8.0)
    # Reference phase durations (s) of a decisive demo; recalibrate with reference_phase_s().
    reference_phase_s: dict = field(default_factory=lambda: {
        'approach': 1.9, 'grasp': 0.6, 'transport': 1.55, 'release': 0.7})   # teacher, fastest 40 %
    chunk: int = 20
    chunk_min_pace: float = 0.2
    chunk_max_weight: float = 3.0
    # Hard gates: metrics whose 'reject' threshold drops a demonstration.
    # Collateral bumps are a soft penalty only: close-packed scenes legitimately nudge neighbours
    # (knocking one into a bin / off the table already fails the physical success check).
    gates: tuple = ('dead_hold_s', 'pace_ratio', 'fumbles', 'robot_force_n', 'slip_mm',
                    'grasp_lateral_mm', 'tracking_error_rad', 'oscillation_s', 'carry_one_jaw_frac')
    weights: dict = field(default_factory=lambda: {
        'dead_hold_s': 2.0, 'idle_fraction': 1.5, 'approach_dwell_s': 1.0, 'oscillation_s': 1.5,
        'carry_one_jaw_frac': 2.0,   # carry_tilt_deg is logged only: clean bilateral grasps pivot 8-27 deg in the jaws
        'submovements': 1.0, 'fumbles': 2.0, 'progress_reversals': 1.0, 'pace_ratio': 2.0,
        'path_efficiency': 1.0, 'grasp_lateral_mm': 1.5, 'grasp_yaw_deg': 1.0, 'lift_lag_mm': 1.0,
        'slip_mm': 1.5, 'slip_deg': 1.0, 'robot_force_n': 2.0, 'jaw_table_force_n': 1.0,
        'load_residual_nm': 1.0, 'tracking_error_rad': 1.0, 'collateral_mm': 2.0, 'collateral_deg': 1.0,
        'jerk_rms': 1.0, 'release_height_mm': 1.0, 'settle_s': 1.0, 'bounce_mm': 1.0, 'tilt_deg': 1.0,
        'bin_offset': 1.0, 'drag_mm': 1.0})


# ---------------------------------------------------------------- helpers

def _smooth(x: np.ndarray, window: int = 7) -> np.ndarray:
    """Savitzky-Golay smoothing along time; identity for very short traces."""
    from scipy.signal import savgol_filter
    n = len(x)
    if n < 5:
        return np.asarray(x, float)
    w = min(window, n if n % 2 else n - 1)
    return savgol_filter(np.asarray(x, float), w, min(2, w - 1), axis=0)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of True runs."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i)); start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _angle(R0: np.ndarray, R1: np.ndarray) -> float:
    c = (np.trace(R0.T @ R1) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def phases(trace: Trace) -> dict:
    """Gripper-command events and phase boundaries (frame indices)."""
    n = len(trace.action)
    cmd = trace.action[:, 5]
    mid = (trace.gripper_open + trace.gripper_closed) / 2
    closed = cmd < mid

    def onset(k: int, direction: int) -> int:
        # Walk back from a mid-range crossing to where the command started moving that way.
        while k > 0 and direction * (cmd[k] - cmd[k - 1]) > 1e-3:
            k -= 1
        return k

    crossings = np.flatnonzero(np.diff(closed.astype(int)) == 1) + 1
    edges = np.array([onset(int(k), -1) for k in crossings], int)
    if closed[0]:
        edges = np.r_[0, edges]; crossings = np.r_[0, crossings]
    close = int(edges[0]) if len(edges) else None
    lift = None
    if close is not None:
        # Lift is measured from where the jaws actually crossed to closed: the onset walk-back can run
        # through a pre-shape that merges with the close (e.g. a re-approach after a disturbance) and
        # land at hover height, which made every later lift invisible.
        z0 = trace.tcp[int(crossings[0]), 2]
        up = np.flatnonzero((trace.tcp[close:, 2] > z0 + 0.02) & closed[close:])
        lift = int(close + up[0]) if len(up) else None
    release = None
    if lift is not None:
        opened = np.flatnonzero(~closed[lift:])
        release = max(lift, onset(int(lift + opened[0]), 1)) if len(opened) else None
    close_events = edges if lift is None else edges[edges <= lift]
    bounds = {'approach': (0, close if close is not None else n)}
    if close is not None:
        bounds['grasp'] = (close, lift if lift is not None else n)
    if lift is not None:
        bounds['transport'] = (lift, release if release is not None else n)
    if release is not None:
        bounds['release'] = (release, n)
    return {'close': close, 'lift': lift, 'release': release, 'close_events': [int(e) for e in close_events],
            'bounds': bounds, 'closed': closed}


def oscillation_mask(q: np.ndarray, fps: float, amp_deg=(0.3, 3.0), window_s: float = 1.0) -> np.ndarray:
    """Frames inside a 1 s window holding >=3 small velocity reversals on any arm joint."""
    n = len(q)
    events = np.zeros(n, bool)
    qs = _smooth(q[:, :5])
    dq = np.gradient(qs, axis=0) * fps
    for j in range(qs.shape[1]):
        moving = np.abs(dq[:, j]) > 0.02
        sign = np.sign(dq[:, j]) * moving
        idx = [i for i in range(1, n) if sign[i] != 0]
        last_i, last_s = None, 0
        turns = []
        for i in idx:
            if last_s and sign[i] != last_s:
                turns.append(i)
            last_i, last_s = i, sign[i]
        for a, b in zip(turns, turns[1:]):
            amp = np.degrees(abs(qs[b, j] - qs[a, j]))
            if amp_deg[0] <= amp <= amp_deg[1]:
                events[b] = True
    w = max(1, int(round(window_s * fps)))
    counts = np.convolve(events.astype(int), np.ones(w, int), mode='same')
    return counts >= 3


def _count_peaks(speed: np.ndarray, prominence: float = 0.03) -> int:
    from scipy.signal import find_peaks
    if len(speed) < 3:
        return 0
    return int(len(find_peaks(np.r_[0., speed, 0.], prominence=prominence)[0]))


def _reversals(distance: np.ndarray, step: float = 0.015) -> int:
    count, best = 0, np.inf
    for d in distance:
        best = min(best, d)
        if d > best + step:
            count += 1; best = d
    return count


def _path_ratio(points: np.ndarray, chord_extra: float = 0.0) -> float | None:
    if len(points) < 2:
        return None
    path = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    chord = float(np.linalg.norm(points[-1] - points[0])) + chord_extra
    return path / chord if chord > 0.02 else None


# ---------------------------------------------------------------- judge

def judge(trace: Trace, cfg: JudgeConfig | None = None, *, success: bool | None = None) -> dict:
    """Judge only the frames that are actual demonstration behaviour.

    Dropped for pace / dead-hold / phase timing: unrecorded frames in the MIDDLE (phase_mode='vla'
    scripted inspection between the recorded PICK and PLACE segments) and recorded-but-exempt frames
    (deliberately yielding while a human hand is in the workspace). Trailing unrecorded verification
    frames are kept. Chunk weights are returned for every recorded frame; exempt frames get the median.
    """
    N = len(trace.q)
    rec = np.ones(N, bool) if trace.recorded is None else np.asarray(trace.recorded, bool)
    ex = np.zeros(N, bool) if trace.exempt is None else np.asarray(trace.exempt, bool)
    n = int(np.flatnonzero(rec)[-1] + 1) if rec.any() else 0
    idx = np.arange(N)
    drop = ((~rec) | ex) & (idx < n)
    if not drop.any():
        return _judge_core(trace, cfg, success=success)
    keep = ~drop
    kw = {k: (np.asarray(v)[keep] if isinstance(v, (np.ndarray, list)) and np.ndim(v) >= 1 and len(v) == N else v)
          for k, v in vars(trace).items()}
    out = _judge_core(Trace(**kw), cfg, success=success)
    w = list(out.get('chunk_weights') or [])
    if w:
        med = float(np.median(w)); it = iter(w); full = []
        for i in idx[rec & (idx < n)]:
            full.append(med if ex[i] else next(it, med))
        out['chunk_weights'] = full
    return out


def _judge_core(trace: Trace, cfg: JudgeConfig | None = None, *, success: bool | None = None) -> dict:
    cfg = cfg or JudgeConfig()
    fps = float(trace.fps)
    rec = np.ones(len(trace.q), bool) if trace.recorded is None else np.asarray(trace.recorded, bool)
    n = int(np.flatnonzero(rec)[-1] + 1) if rec.any() else 0
    if n < 3:
        return {'score': 0.0, 'rejected': True, 'reject_reasons': ['empty trace'], 'flags': [], 'metrics': {},
                'chunk_weights': [], 'phases': {}}
    q, act, tcp = trace.q[:n], trace.action[:n], trace.tcp[:n]
    ph = phases(Trace(fps, q, act, tcp, trace.gripper_open, trace.gripper_closed))
    m: dict = {}
    # ---- speed / decisiveness
    tcp_s = _smooth(tcp)
    speed = np.linalg.norm(np.gradient(tcp_s, axis=0), axis=1) * fps
    grip_speed = np.abs(np.gradient(_smooth(q[:, 5]))) * fps
    protected = np.zeros(n, bool)
    for e in ph['close_events']:
        protected[e:e + int(cfg.protect_close_s * fps)] = True
    if ph['release'] is not None:
        protected[ph['release']:ph['release'] + int(cfg.protect_open_s * fps)] = True
    idle = (speed < cfg.still_speed) & (grip_speed < cfg.still_grip_speed) & ~protected
    runs = _runs(idle)
    m['dead_hold_s'] = max((b - a for a, b in runs), default=0) / fps
    m['idle_fraction'] = float(idle.mean())
    osc = oscillation_mask(q, fps, cfg.osc_amplitude_deg)
    m['oscillation_s'] = max((b - a for a, b in _runs(osc)), default=0) / fps
    m['episode_s'] = n / fps
    for name, (a, b) in ph['bounds'].items():
        m[f'{name}_s'] = (b - a) / fps
    m['fumbles'] = max(0, len(ph['close_events']) - 1)
    a0, a1 = ph['bounds']['approach']
    m['submovements'] = _count_peaks(speed[a0:a1])
    if 'transport' in ph['bounds']:
        t0, t1 = ph['bounds']['transport']
        m['submovements'] = max(m['submovements'], _count_peaks(speed[t0:t1]))
    ref = cfg.reference_phase_s
    ratios = [m[f'{k}_s'] / ref[k] for k in ph['bounds'] if k in ref and ref[k] > 0
              and not (k == 'release' and ph['release'] is None)]
    m['pace_ratio'] = float(max(ratios)) if ratios else None
    goal = trace.target_xyz0 if trace.target_xyz0 is not None else (
        trace.target_pos[0] if trace.target_pos is not None else None)
    if goal is not None:
        goal = np.asarray(goal, float)
        d_xy = np.linalg.norm(tcp[:a1, :2] - goal[:2], axis=1)
        near = np.flatnonzero((d_xy < 0.03) & (tcp[:a1, 2] < goal[2] + 0.06))
        m['approach_dwell_s'] = (a1 - near[0]) / fps if len(near) and ph['close'] is not None else None
        d_goal = np.linalg.norm(tcp[:a1] - (goal + [0, 0, 0.01]), axis=1)
        reversals = _reversals(d_goal)
    else:
        m['approach_dwell_s'] = None
        reversals = 0
    if trace.bin_pos is not None and 'transport' in ph['bounds']:
        t0, t1 = ph['bounds']['transport']
        reversals += _reversals(np.linalg.norm(tcp[t0:t1, :2] - np.asarray(trace.bin_pos)[:2], axis=1))
    m['progress_reversals'] = reversals
    eff = [_path_ratio(tcp[a0:a1])]
    if 'transport' in ph['bounds']:
        t0, t1 = ph['bounds']['transport']
        eff.append(_path_ratio(tcp[t0:t1], chord_extra=0.10))
    eff = [e for e in eff if e is not None]
    m['path_efficiency'] = float(max(eff)) if eff else None
    qs = _smooth(q[:, :5], 9)
    jerk = np.gradient(np.gradient(np.gradient(qs, axis=0), axis=0), axis=0) * fps ** 3
    m['jerk_rms'] = float(np.sqrt(np.mean(jerk[5:-5] ** 2))) if n > 12 else None
    m['decisiveness'] = float(1.0 - m['idle_fraction'])
    # ---- execution quality (fields present only where measurable)
    if trace.tracking_error is not None:
        te = np.abs(trace.tracking_error[:n, :5]).max(axis=1)
        m['tracking_error_rad'] = _sustained_max(te, 5)
    if trace.load_residual is not None:
        lr = np.abs(trace.load_residual[:n, :5]).max(axis=1)
        mask = ~protected
        m['load_residual_nm'] = _sustained_max(np.where(mask, lr, 0.), 3)
    if trace.robot_force is not None:
        m['robot_force_n'] = float(np.max(trace.robot_force[:n]))
    if trace.jaw_table_force is not None:
        m['jaw_table_force_n'] = float(np.max(trace.jaw_table_force[:n]))
    if trace.others_pos is not None and trace.others_pos.shape[1]:
        disp = np.linalg.norm(trace.others_pos[:, :, :2] - trace.others_pos[:1, :, :2], axis=2)
        m['collateral_mm'] = float(disp.max() * 1000)
        if trace.others_yaw is not None:
            dyaw = np.abs((trace.others_yaw - trace.others_yaw[:1] + np.pi) % (2 * np.pi) - np.pi)
            m['collateral_deg'] = float(np.degrees(dyaw.max()))
    if trace.target_pos is not None and trace.tcp_rot is not None and ph['lift'] is not None:
        _grasp_metrics(trace, ph, m, n)
    if trace.target_pos is not None and ph['release'] is not None:
        _release_metrics(trace, ph, m, fps)
    # ---- flags, gates, score
    flags, rejects, penalty, total = [], [], 0.0, 0.0
    lateral = cfg.grasp_lateral_mm
    for key, w in cfg.weights.items():
        value = m.get(key)
        if value is None:
            continue
        good, bad = getattr(cfg, key)
        if key == 'grasp_lateral_mm' and m.get('oblong'):
            good, bad = lateral[0] * 1.6, lateral[1] * 1.6
        frac = float(np.clip((value - good) / max(bad - good, 1e-9), 0, 1)) if value > good else 0.0
        penalty += w * frac; total += w
        if value > good:
            flags.append(f'{key}={value:.3g}>{good:g}')
        if key in cfg.gates and value > bad:
            rejects.append(f'{key}={value:.3g}>{bad:g}')
    if success is False:
        rejects.append('task failed')
    if ph['close'] is None:
        flags.append('no grasp event')
    score = 100.0 * (1 - penalty / total) if total else 0.0
    return {'score': round(score, 2), 'rejected': bool(rejects), 'reject_reasons': rejects, 'flags': flags,
            'metrics': {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()},
            'phases': {k: ph[k] for k in ('close', 'lift', 'release', 'close_events')},
            'chunk_weights': chunk_weights(trace, ph, n, cfg).round(3).tolist()}


def _sustained_max(x: np.ndarray, frames: int) -> float:
    """Largest value held for at least `frames` consecutive frames (rolling minimum)."""
    if len(x) < frames:
        return float(np.min(x)) if len(x) else 0.0
    from numpy.lib.stride_tricks import sliding_window_view
    return float(sliding_window_view(x, frames).min(axis=1).max())


def _grasp_metrics(trace: Trace, ph: dict, m: dict, n: int) -> None:
    lift, close = ph['lift'], ph['close']
    k = min(lift + 3, n - 1)
    R = trace.tcp_rot[k]
    rel = R.T @ (trace.target_pos[k] - trace.tcp[k])
    size = np.asarray(trace.target_size if trace.target_size is not None else (0.0318, 0.0318, 0.0237))
    oblong = size[0] > 1.3 * size[1]
    m['oblong'] = bool(oblong)
    m['grasp_lateral_mm'] = float(abs(rel[1]) * 1000)   # along finger width (brick long axis)
    m['grasp_depth_mm'] = float(rel[0] * 1000)          # along approach
    if trace.target_rot is not None:
        closing = R[:, 2][:2]
        short_axis = trace.target_rot[k][:, 1][:2]          # brick body y = short (grasped) axis
        a = np.arctan2(closing[1], closing[0]) - np.arctan2(short_axis[1], short_axis[0])
        period = np.pi if oblong else np.pi / 2
        m['grasp_yaw_deg'] = float(np.degrees(abs((a + period / 2) % period - period / 2)))
    if trace.jaw_contacts is not None:
        m['bilateral_frames'] = int(np.sum(trace.jaw_contacts[close:lift] >= 2))
        # Carry = lift .. release (or the end of a PICK-only segment): share of frames without both jaws on the brick.
        c1 = ph['release'] if ph.get('release') is not None else n
        if c1 > lift: m['carry_one_jaw_frac'] = float(np.mean(trace.jaw_contacts[lift:c1] < 2))
    if trace.target_rot is not None:
        # Tilt in the first second after lifting only (scripted inspection later rotates the brick on purpose).
        t1 = min(n, lift + int(round(trace.fps)))
        # Relative to the brick's own vertical axis at the close: slopes/curves are not level in their body frame.
        if t1 > lift:
            z0 = trace.target_rot[close][:, 2]
            m['carry_tilt_deg'] = float(np.degrees(np.arccos(np.clip(np.abs(trace.target_rot[lift:t1, :, 2] @ z0), -1, 1))).max())
    end = min(lift + 5, n - 1)
    dz_tcp = trace.tcp[end, 2] - trace.tcp[close, 2]
    dz_brick = trace.target_pos[end, 2] - trace.target_pos[close, 2]
    m['lift_lag_mm'] = float(max(0.0, dz_tcp - dz_brick) * 1000)
    if 'transport' in ph['bounds']:
        t0, t1 = ph['bounds']['transport']
        t1 = min(t1, n)
        rel = np.einsum('nji,nj->ni', trace.tcp_rot[t0:t1], trace.target_pos[t0:t1] - trace.tcp[t0:t1])
        m['slip_mm'] = float(np.max(np.linalg.norm(rel - rel[0], axis=1)) * 1000) if len(rel) else 0.0
        if trace.target_rot is not None and t1 > t0:
            rel_r = [trace.tcp_rot[i].T @ trace.target_rot[i] for i in range(t0, t1)]
            m['slip_deg'] = float(max(_angle(rel_r[0], r) for r in rel_r))


def _release_metrics(trace: Trace, ph: dict, m: dict, fps: float) -> None:
    r = ph['release']
    pos = trace.target_pos
    size = np.asarray(trace.target_size if trace.target_size is not None else (0.0318, 0.0318, 0.0237))
    if trace.bin_pos is not None:
        floor = float(trace.bin_pos[2]) + 0.004
        extent = size[2] / 2
        if trace.target_rot is not None:
            extent = float(np.abs(trace.target_rot[r][2]) @ (size / 2))
        m['release_height_mm'] = float(max(0.0, pos[r, 2] - extent - floor) * 1000)
    vel = np.linalg.norm(np.gradient(pos[r:], axis=0), axis=1) * fps if len(pos) - r > 2 else np.zeros(1)
    still = np.flatnonzero(vel < 0.02)
    lag = int(round(0.1 * fps))
    m['settle_s'] = float(still[still > lag][0] / fps) if np.any(still > lag) else float(len(vel) / fps)
    z = pos[r:, 2]
    if len(z) > 3:
        dz = np.diff(z)
        rising = np.flatnonzero((dz[:-1] < 0) & (dz[1:] >= 0))
        k = int(rising[0] + 1) if len(rising) else len(z) - 1
        m['bounce_mm'] = float(max(0.0, z[k:].max() - z[k]) * 1000)
    if trace.target_rot is not None:
        Rf = trace.target_rot[-1]
        m['tilt_deg'] = float(np.degrees(np.arccos(np.clip(abs(Rf[2, 2]), -1, 1))))
        m['flipped'] = bool(Rf[2, 2] < 0)
    if trace.bin_pos is not None and trace.bin_half is not None:
        off = np.abs(pos[-1, :2] - np.asarray(trace.bin_pos)[:2]) / np.maximum(np.asarray(trace.bin_half), 1e-6)
        m['bin_offset'] = float(np.max(off))
    settle_k = r + int(round(m['settle_s'] * fps))
    if settle_k < len(pos) - 1:
        m['drag_mm'] = float(np.max(np.linalg.norm(pos[settle_k:, :2] - pos[settle_k, :2], axis=1)) * 1000)


def chunk_weights(trace: Trace, ph: dict, n: int, cfg: JudgeConfig) -> np.ndarray:
    """Per-frame weights from analytic progress pace (WARP-BC style, analytic progress).

    Approach progress: TCP distance to the grasp point; transport: horizontal distance to the bin.
    Pace = progress rate / reference rate (1 / reference phase duration). Each frame gets the mean
    pace of the chunk starting there, clipped to [0, chunk_max_weight]; chunks slower than
    chunk_min_pace get 0, grasp / release / protected frames get at least 1, and a phase that would
    be dropped entirely keeps weight 0.5 (coverage floor).
    """
    fps = trace.fps
    w = np.ones(n)
    pace = np.full(n, np.nan)
    goal = trace.target_xyz0 if trace.target_xyz0 is not None else (
        trace.target_pos[0] if trace.target_pos is not None else None)
    spans = []
    if goal is not None:
        a0, a1 = ph['bounds']['approach']
        d = np.linalg.norm(trace.tcp[a0:a1] - (np.asarray(goal) + [0, 0, 0.01]), axis=1)
        spans.append(('approach', a0, a1, d))
    if trace.bin_pos is not None and 'transport' in ph['bounds']:
        t0, t1 = ph['bounds']['transport']
        d = np.linalg.norm(trace.tcp[t0:t1, :2] - np.asarray(trace.bin_pos)[:2], axis=1)
        spans.append(('transport', t0, t1, d))
    for name, a, b, d in spans:
        if b - a < 3 or d[0] < 1e-3:
            continue
        progress = 1 - _smooth(d) / d[0]
        rate = np.gradient(progress) * fps
        ref_rate = 1.0 / max(cfg.reference_phase_s.get(name, 1.0), 1e-3)
        pace[a:b] = rate / ref_rate
    for i in range(n):
        window = pace[i:i + cfg.chunk]
        window = window[np.isfinite(window)]
        if len(window):
            v = float(np.mean(window))
            w[i] = 0.0 if v < cfg.chunk_min_pace else min(v, cfg.chunk_max_weight)
    for e in ph['close_events'] + ([ph['release']] if ph['release'] is not None else []):
        w[max(0, e - int(0.3 * fps)):e + int(0.4 * fps)] = np.maximum(w[max(0, e - int(0.3 * fps)):e + int(0.4 * fps)], 1.0)
    for a, b in ph['bounds'].values():
        # Coverage floor: never drop a whole phase (the policy must still see every stage).
        if b > a and not np.any(w[a:b] > 0):
            w[a:b] = 0.5
    return w


def reference_phase_s(results: list[dict], fraction: float = 0.4) -> dict:
    """Median phase durations of the fastest `fraction` of accepted judged episodes."""
    if not results:
        return {}
    ranked = sorted(results, key=lambda r: r['metrics'].get('episode_s', np.inf))
    top = ranked[:max(1, int(len(ranked) * fraction))]
    out = {}
    for k in ('approach', 'grasp', 'transport', 'release'):
        vals = [r['metrics'][f'{k}_s'] for r in top if f'{k}_s' in r['metrics']]
        if vals:
            out[k] = float(np.median(vals))
    return out


def summary(result: dict) -> dict:
    """Compact per-episode record for manifests / eval rows."""
    keys = ('carry_one_jaw_frac', 'carry_tilt_deg', 'episode_s', 'dead_hold_s', 'idle_fraction', 'oscillation_s', 'approach_dwell_s', 'submovements',
            'fumbles', 'pace_ratio', 'path_efficiency', 'grasp_lateral_mm', 'grasp_yaw_deg', 'slip_mm',
            'robot_force_n', 'collateral_mm', 'release_height_mm', 'settle_s', 'bin_offset', 'decisiveness')
    met = result.get('metrics', {})
    return {'quality_score': result.get('score'), 'quality_rejected': result.get('rejected'),
            'quality_reject_reasons': result.get('reject_reasons', []), 'quality_flags': result.get('flags', []),
            **{'q_' + k: met.get(k) for k in keys}}


def config_from(cfg: dict | None) -> JudgeConfig:
    """JudgeConfig with overrides from a YAML `quality:` mapping."""
    out = JudgeConfig()
    for k, v in (cfg or {}).items():
        if not hasattr(out, k):
            raise ValueError(f'unknown quality setting {k}')
        cur = getattr(out, k)
        setattr(out, k, tuple(v) if isinstance(cur, tuple) else ({**cur, **v} if isinstance(cur, dict) else v))
    return out


# ---------------------------------------------------------------- simulation recorder

class SimTraceRecorder:
    """Capture a Trace from SO101Env each control tick (cheap: no rendering)."""

    def __init__(self, env, target: str | None, destination: str | None):
        self.e = env
        self.target = target
        self.dest = destination
        m = env.model
        self.robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == m.body('base').id}
        self.base_id = m.body('base').id
        self.target_id = m.body(target).id if target else None
        self.others = [b.name for b in env.rnd.bricks if b.name != target]
        self.rows: dict[str, list] = {k: [] for k in ('q', 'action', 'tcp', 'tcp_rot', 'target_pos', 'target_rot',
                                                      'jaw_contacts', 'robot_force', 'jaw_table_force', 'others_pos',
                                                      'others_yaw', 'tracking_error', 'load_residual', 'recorded')}

    def capture(self, command, recorded: bool = True, exempt: bool = False) -> None:
        import mujoco as mj
        e, m, d = self.e, self.e.model, self.e.data
        r = self.rows
        r['q'].append(e.q); r['action'].append(np.asarray(command, float).copy()); r['tcp'].append(e.xyz)
        r['tcp_rot'].append(d.site_xmat[e.site].reshape(3, 3).copy()); r['recorded'].append(bool(recorded)); r.setdefault('exempt', []).append(bool(exempt))
        if self.target_id is not None:
            r['target_pos'].append(d.xpos[self.target_id].copy())
            r['target_rot'].append(d.xmat[self.target_id].reshape(3, 3).copy())
        r['others_pos'].append([d.body(o).xpos.copy() for o in self.others])
        r['others_yaw'].append([float(np.arctan2(d.body(o).xmat[3], d.body(o).xmat[0])) for o in self.others])
        r['tracking_error'].append(e.full_state[6:12].copy() if len(e.full_state) >= 12 else np.zeros(6))
        r['load_residual'].append(e.full_state[12:18].copy() if len(e.full_state) >= 18 else np.zeros(6))
        jaws, robot_f, jaw_env_f = set(), 0.0, 0.0
        force = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = b1 in self.robot_bodies, b2 in self.robot_bodies
            if r1 == r2:
                continue
            robot, other = (b1, b2) if r1 else (b2, b1)
            if other == self.target_id and robot in e.jaw_bodies:
                jaws.add(e.jaw_bodies[robot]); continue
            if robot == self.base_id:
                continue
            mj.mj_contactForce(m, d, i, force)
            f = float(abs(force[0]))
            if robot in e.jaw_bodies:
                jaw_env_f = max(jaw_env_f, f)
            else:
                robot_f = max(robot_f, f)
        r['jaw_contacts'].append(len(jaws)); r['robot_force'].append(robot_f); r['jaw_table_force'].append(jaw_env_f)

    def trace(self) -> Trace:
        e = self.e
        r = {k: np.asarray(v) for k, v in self.rows.items()}
        brick = next((b for b in e.rnd.bricks if b.name == self.target), None)
        bin_pos = e.bin_position(self.dest) if self.dest else None
        bin_half = None
        if self.dest:
            spec = e.rnd.bin_specs[self.dest]
            bin_half = (np.full(2, spec['radius']) if spec['kind'] == 'bowl'
                        else np.asarray(e.cfg['bins']['inner_half'], float))
        n_others = len(self.others)
        return Trace(
            fps=float(e.fps), q=r['q'], action=r['action'], tcp=r['tcp'], tcp_rot=r['tcp_rot'],
            gripper_open=float(e.cfg['robot']['open']), gripper_closed=float(e.cfg['robot']['closed']),
            recorded=r['recorded'], exempt=r.get('exempt'),
            target_pos=r['target_pos'] if self.target_id is not None else None,
            target_rot=r['target_rot'] if self.target_id is not None else None,
            target_size=None if brick is None else np.asarray(brick.size, float),
            target_xyz0=r['target_pos'][0] if self.target_id is not None and len(r['target_pos']) else None,
            jaw_contacts=r['jaw_contacts'], robot_force=r['robot_force'], jaw_table_force=r['jaw_table_force'],
            others_pos=r['others_pos'].reshape(len(r['q']), n_others, 3) if n_others else None,
            others_yaw=r['others_yaw'].reshape(len(r['q']), n_others) if n_others else None,
            bin_pos=bin_pos, bin_half=bin_half, tracking_error=r['tracking_error'], load_residual=r['load_residual'])


def as_dict(cfg: JudgeConfig) -> dict:
    return asdict(cfg)
