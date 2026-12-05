#!/usr/bin/env python3
"""Check the IK teacher's raw episodes from their own pictures and joints, without the arm (CPU only).

    ~/so101-vla-env/bin/python ~/ik_teacher/ik_teacher_review.py ~/so101-data/ik_teacher/2026-12-05_2237 [more sessions]

Per episode: did the hand camera see the brick at the start (a blob of the prompt's colour; the policy has to see what
it corrects towards), was it between the jaws when they closed (near where the operators' bricks sat at their grasp
starts, and big), is it still in the hand picture at the end of the lift (held), how far did the jaw tips sag below
the plan while moving sideways, how old were the camera frames, how far did the commands lead the measured joints.
Writes review.json next to the episodes; ik_teacher_dataset.py build --review leaves out the flagged ones.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ik_teacher_lib as L  # noqa: E402


def blob(img_path, colour):
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return None
    b = L.find_blobs(bgr, colours=(colour,), min_area=800, max_area=250000, plates=False)
    return max(b, key=lambda x: x['area']) if b else None


def review(ep, ref):
    m = json.loads((ep / 'meta.json').read_text())
    s = np.load(ep / 'steps.npz')
    ph = s['phase']
    colour = L.BRICKS[m['brick']][0]
    n = len(ph)
    last = lambda name: int(np.where(ph == name)[0][-1]) if (ph == name).any() else None
    first = 0
    b0 = blob(ep / 'hand' / f'{first:06d}.jpg', colour)
    i_close = last('close')
    bc = blob(ep / 'hand' / f'{i_close:06d}.jpg', colour) if i_close is not None else None
    be = blob(ep / 'hand' / f'{n - 1:06d}.jpg', colour)
    moving = np.isin(ph, ['correct', 'descend', 'lift'])
    lead = np.abs(s['action'] - s['state'])[moving, :5] if moving.any() else np.zeros((1, 5))
    out = {
        'episode': ep.name, 'brick': m['brick'], 'success': m.get('success'), 'frames': n, 'offset_cm': round(m.get('offset_cm', 0), 1),
        'low_start': m.get('low_start', False), 'slow': m.get('slow', False),
        'seen_at_start': b0 is not None, 'start_px': None if b0 is None else [round(v) for v in b0['centre']],
        'at_close_px': None if bc is None else [round(v) for v in bc['centre']], 'at_close_area': None if bc is None else bc['area'],
        'held_in_view': be is not None and be['area'] > 0.5 * ref[2],
        'dip_correct_cm': m.get('dip_correct_cm'), 'stale_frames': m.get('stale_frames'), 'contact_stop': m.get('contact_stop'),
        'lead_m100_p90': np.round(np.percentile(lead, 90, axis=0), 1).tolist(),
    }
    flags = []
    if not out['seen_at_start']:
        flags.append('brick not in the hand picture at the start')
    if bc is None:
        flags.append('brick not in the hand picture when the jaws closed')
    elif np.hypot(bc['centre'][0] - ref[0], bc['centre'][1] - ref[1]) > 120:
        flags.append(f"brick {np.hypot(bc['centre'][0] - ref[0], bc['centre'][1] - ref[1]):.0f} px from the jaws' middle when they closed")
    if m.get('success') and not out['held_in_view']:
        flags.append('gripper says held, but the brick is not big in the hand picture after the lift')
    if (m.get('dip_correct_cm') or 0) < -0.8:
        flags.append(f"sagged {-m['dip_correct_cm']:.1f} cm below the plan while moving sideways")
    out['flags'] = flags
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('sessions', nargs='+', type=Path)
    p.add_argument('--teacher-calib', type=Path, default=HERE / 'ik_teacher_calib.json')
    a = p.parse_args()
    calib = json.loads(a.teacher_calib.read_text())
    for sess in a.sessions:
        rows = []
        for ep in sorted(sess.expanduser().glob('ep_*')):
            if not (ep / 'meta.json').exists():
                continue
            m = json.loads((ep / 'meta.json').read_text())
            ref = calib['hand_ref']['per_brick'].get(m['brick'], calib['hand_ref']['all'])
            r = review(ep, ref)
            rows.append(r)
            print(f"{r['episode']} {r['brick']:10s} {'held' if r['success'] else 'MISS'} off {r['offset_cm']:3.1f} cm "
                  f"{'low ' if r['low_start'] else ''}{'slow ' if r['slow'] else ''}start-seen {r['seen_at_start']} close-px "
                  f"{r['at_close_px']} held-in-view {r['held_in_view']} dip {r['dip_correct_cm']} stale {r['stale_frames']}/"
                  f"{r['frames']} lead p90 {r['lead_m100_p90']}" + (f"  FLAGS: {'; '.join(r['flags'])}" if r['flags'] else ''), flush=True)
        (sess.expanduser() / 'review.json').write_text(json.dumps(rows, indent=1))
        ok = [r for r in rows if r['success'] and not r['flags'] and not r['slow']]
        print(f'{sess}: {len(rows)} episodes, {sum(bool(r["success"]) for r in rows)} held, {len(ok)} clean and unflagged', flush=True)


if __name__ == '__main__':
    main()
