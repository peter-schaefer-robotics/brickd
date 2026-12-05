"""In-hand inspection crops for Anomalib, captured with the orchestrator's own IK investigate routine.

Table crops (train_anomalib.py collect) show small, far-away bricks; "IK investigate" sees the held brick close up.
This collector picks every pickable box brick, runs the v2 routine (wider rolls + wrist pitch) and saves each frame:
``normal/`` when no defect mark is visible in that frame, ``abnormal/`` when >= 8 mark pixels are visible
(segmentation ground truth, so a side defect seen from its clean side is correctly normal).

    python scripts/collect_inspection_crops.py --root ~/.cache/so101-anomalib/inhand --seeds 60 --seed0 8000
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


class Recorder:
    """Scorer stand-in: saves the crop instead of scoring it; labels come from the current segmentation."""
    name = "recorder"

    def __init__(self, root):
        self.root = Path(root)
        self.counts = {"normal": 0, "abnormal": 0}
        self.label = None
        self.tag = ""

    def score(self, crop):
        kind = self.label()
        path = self.root / kind / f"{self.tag}_{sum(self.counts.values()):06d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        self.counts[kind] += 1
        return 0.0, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--seed0", type=int, default=8000)
    ap.add_argument("--bricks", type=int, default=4)
    args = ap.parse_args()
    import mujoco as mj

    from src.orchestrator.executor import SimIKExecutor
    from src.orchestrator.scene import from_env
    from src.sim.env import SO101Env

    for kind in ("normal", "abnormal"):
        (args.root / kind).mkdir(parents=True, exist_ok=True)
    rec = Recorder(args.root)
    env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
    env.cfg["brick"]["kinds"] = {"brick_2x2": 1.0, "brick_2x4": 1.0}
    geom = int(mj.mjtObj.mjOBJ_GEOM)
    failures = 0
    for seed in range(args.seed0, args.seed0 + args.seeds):
        env.reset(seed=seed, options={"task": 4, "brick_count": args.bricks})
        ids = from_env(env)
        targets = [b for b in ids.bricks if b.pickable and b.kind in ("brick_2x2", "brick_2x4")]
        for b in targets:
            env.reset(seed=seed, options={"task": 4, "brick_count": args.bricks})   # fresh scene per brick
            marks = [g for g in range(env.model.ngeom) if (env.model.geom(g).name or "").startswith(b.source_id + "_mark")]

            def label(marks=marks):
                _, _, seg, _, _ = env.camera("inspect", noise=False)
                visible = np.count_nonzero(np.isin(seg[..., 0], marks) & (seg[..., 1] == geom)) if marks else 0
                return "abnormal" if visible >= 8 else "normal"

            rec.label, rec.tag = label, f"{seed}_{b.source_id}"
            ex = SimIKExecutor(env, rec, frames_per_view=2)
            task = {"brick": b.id, "brick_source": b.source_id}
            if not ex.pick(task)["ok"]:
                failures += 1
                continue
            ex.investigate(b.id, b.source_id, version=2)
        print(f"seed {seed}: {rec.counts} (pick failures {failures})", flush=True)
    env.close()


if __name__ == "__main__":
    main()
