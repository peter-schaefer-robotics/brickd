#!/usr/bin/env python3
"""~/grasp (or ~/grasp_pi05.py with --pi05) that sees only the brick nearest a given spot, so several bricks can lie on
the table and each run takes the one asked for.

    ~/so101-vla-env/bin/python ~/compare/grasp_at.py --at 25.6 -4.5 -c s4 --go --trials 1 --no-rescue-close orange 2x4
    ~/so101-vla-env/bin/python ~/compare/grasp_at.py --at 33.1 0.6 --pi05 --go --trials 1 --no-rescue-close green 2x4

--at X Y in cm (x out from the base's turning axis, y to its left). The top camera's bricks are filtered to the one
nearest that spot within 4 cm (none: the run waits, as for an empty table). Everything else is the grasp test as it is
on the laptop (~/smolvla_grasp_test.py, or ~/grasp_pi05.py for Studio's Pi0.5).
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
sys.path.insert(0, str(HOME))
RADIUS = 0.04
COLOURS = {'orange': 'orange', 'red': 'red', 'green': 'green', 'blue': 'blue', 'cyan': 'blue', 'yellow': 'yellow'}


def main():
    args = sys.argv[1:]
    i = args.index('--at')
    at = np.array([float(args[i + 1]), float(args[i + 2])]) / 100
    del args[i:i + 3]
    pi05 = '--pi05' in args
    if pi05:
        args.remove('--pi05')
    # the brick's colour from its words (the detector calls cyan blue): found by colour wherever it lies now (the grasp
    # test sets a held brick down up to 1.5 cm off and clips far ones inwards), else the nearest within RADIUS
    want = next((COLOURS[w] for w in args if w in COLOURS), None)
    import ik_start as iks  # the module the grasp test uses; patched before it runs
    find = iks.find_bricks

    def nearest(*a, **k):
        bricks, td, mask = find(*a, **k)
        dist = lambda b: np.linalg.norm(np.asarray(b['xy'], float) - at)
        near = sorted((b for b in bricks if b['colour'] == want), key=dist) if want else []
        if not near:
            near = sorted((b for b in bricks if dist(b) < RADIUS), key=dist)
        return near[:1], td, mask
    iks.find_bricks = nearest
    script = HOME / ('grasp_pi05.py' if pi05 else 'smolvla_grasp_test.py')
    print(f'grasp_at: the {want or "any"} brick nearest ({at[0] * 100:.1f}, {at[1] * 100:.1f}) cm; {script.name}', flush=True)
    sys.argv = [str(script), *args]
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
