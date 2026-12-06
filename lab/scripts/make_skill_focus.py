"""Post-train focus for GRAB+: which brick kinds and table spots it fails, from its grid evals -> a focus JSON that
gen_skill_segments.py reads for scene 'focus:<name>' (configs/skill_focus/<name>.json).

Kind weights: fail rate x (1 / share of grasp demos the kind had in sk1), normalised, with a floor so every kind stays in.
Hot cells: grid cells weighted by failures (all given evals; with and without plates). The generator places the
focus target at a hot cell + N(0, sigma) with p_hot, else anywhere in reach with p_far of it at r 30-40 cm.

    python3 scripts/make_skill_focus.py --name grabplus_v1 runs/skill_segments/evals/sk1_grabplus_all_s4init_26k_step_*_grid_ik*.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
# grasp demos per kind in sk1 (runs/skill_segments/coverage.json, real scene) as a share; kinds not in the grid keep a floor
SK1_SHARE = {"brick_2x2": .205, "brick_2x4": .176, "brick_1x2": .145, "brick_1x2_tall": .066, "brick_1x4": .127,
             "plate_2x4": .061, "plate_2x2": .060, "slope_2x2": .047, "curved_2x2": .037, "curved_2x3": .038,
             "curved_2x4": .037}
NOT_IN_GRID = {"slope_2x2": .05, "curved_2x2": .05, "curved_2x4": .05}   # untested: kept at about their sk1 weight


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals", nargs="+")
    ap.add_argument("--name", default="grabplus_v1")
    ap.add_argument("--floor", type=float, default=.03)
    ap.add_argument("--sigma", type=float, default=.025)
    ap.add_argument("--p-hot", type=float, default=.6)
    ap.add_argument("--p-far", type=float, default=.4)
    a = ap.parse_args()
    kind, cell = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for f in a.evals:
        for r in json.load(open(f))["rows"]:
            if r.get("skip"):
                continue
            fail = not r.get("grasp_ok")
            kind[r["kind"]][0] += 1
            kind[r["kind"]][1] += fail
            cell[(r["x"], r["y"])][0] += 1
            cell[(r["x"], r["y"])][1] += fail
    raw = {k: (v[1] / v[0]) / SK1_SHARE[k] for k, v in kind.items()}
    tot = sum(raw.values())
    left = 1 - sum(NOT_IN_GRID.values())
    w = {k: max(a.floor, left * x / tot) for k, x in raw.items()}
    w.update(NOT_IN_GRID)
    s = sum(w.values())
    w = {k: round(v / s, 4) for k, v in sorted(w.items(), key=lambda kv: -kv[1])}
    hot = [[x, y, v[1]] for (x, y), v in sorted(cell.items()) if v[1]]
    out = {"name": a.name, "made_from": [Path(f).name for f in a.evals], "kinds": w,
           "kind_fail": {k: f"{v[1]}/{v[0]}" for k, v in kind.items()}, "hot_cells": hot, "sigma": a.sigma,
           "p_hot": a.p_hot, "p_far": a.p_far, "far": [.30, .40], "p_tight": .35}
    path = LAB / "configs" / "skill_focus" / f"{a.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(path)
    print(json.dumps({k: out[k] for k in ("kinds", "kind_fail")}, indent=1), f"\n{len(hot)} hot cells, {sum(h[2] for h in hot)} failures")


if __name__ == "__main__":
    main()
