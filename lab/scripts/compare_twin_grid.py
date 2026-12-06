"""Compare the twin SmolVLA grid eval (scripts/modal_twin_grid_eval.py --plates ours) with our s4 / GRAB+ grid evals
on the cells all three evaluated. s4/GRAB+ "grasp" = lift > 1.5 cm with both jaws on the brick (IK brings them to
the hover first); twin "lifted" = >= 3 cm (it drives from the home pose itself), "secure" = lifted + side clamp.

    python3 scripts/compare_twin_grid.py runs/twin_grid/twin_pick_kin_017500_grid_ours_*.json [...]
"""
import json
import sys
from collections import defaultdict

S4 = "runs/skill_segments/evals/s4_grid_ik.json"
GP = "runs/skill_segments/evals/sk1_grabplus_all_s4init_26k_step_10000_grid_ik.json"
TRAIN_Y = (-0.069, 0.194)      # twin_pick_kin brick_y
TRAIN_X = (0.127, 0.324)


def load(path):
    return {r["seed"]: r for r in json.load(open(path))["rows"]}


def region(r):
    return "in twin train area" if TRAIN_X[0] - .02 <= r["x"] <= TRAIN_X[1] + .02 and TRAIN_Y[0] - .02 <= r["y"] <= TRAIN_Y[1] + .02 else "outside"


def ybin(r):
    return "y<-0.07 (right)" if r["y"] < -0.07 else ("y>+0.14 (far left)" if r["y"] > 0.14 else "-0.07..+0.14 (middle)")


def main(paths):
    s4, gp = load(S4), load(GP)
    for p in paths:
        tw = load(p)
        step = next(iter(tw.values()))["step"]
        common = [k for k in tw if "stage" in tw[k] and not s4[k].get("skip") and not gp[k].get("skip")]
        print(f"\n### twin {step}: {len(common)} common cells (twin evaluated {sum('stage' in r for r in tw.values())}, "
              f"s4/GRAB+ {sum(not r.get('skip') for r in s4.values())})")
        def row(keys, label):
            n = len(keys)
            if not n:
                return
            a = sum(bool(s4[k].get("grasp_ok")) for k in keys)
            b = sum(bool(gp[k].get("grasp_ok")) for k in keys)
            c = sum(tw[k]["lifted"] for k in keys)
            d = sum(tw[k]["secure_lift"] for k in keys)
            print(f"| {label} | {n} | {a} ({a/n:.0%}) | {b} ({b/n:.0%}) | {c} ({c/n:.0%}) | {d} ({d/n:.0%}) |")
        print("| group | n | s4 grasp | GRAB+ 10k grasp | twin lifted | twin secure |\n|---|---|---|---|---|---|")
        row(common, "all common")
        for name, fn in (("kind", lambda r: r["kind"]), ("region", region), ("y band", ybin)):
            groups = defaultdict(list)
            for k in common:
                groups[fn(tw[k])].append(k)
            for g in sorted(groups):
                row(groups[g], f"{name}: {g}")
        stages = defaultdict(int)
        for k in common:
            stages[tw[k]["stage"]] += 1
        print("twin stages:", dict(stages))
        inside = [k for k in common if region(tw[k]) == "in twin train area"]
        st_in = defaultdict(int)
        for k in inside:
            st_in[tw[k]["stage"]] += 1
        print("twin stages inside its train area:", dict(st_in))
        skips = defaultdict(int)
        for k, r in tw.items():
            if "stage" not in r and not s4[k].get("skip"):
                skips[r.get("skip") or r.get("error", "?")] += 1
        print("cells s4/GRAB+ ran but twin could not:", dict(skips))


if __name__ == "__main__":
    main(sys.argv[1:])
