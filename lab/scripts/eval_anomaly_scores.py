"""Score labelled crops with an Anomalib OpenVINO export and suggest the orchestrator's clean/reject thresholds.

    python scripts/eval_anomaly_scores.py --model <dir>/weights/openvino/model.xml --root ~/.cache/so101-anomalib/inhand

Prints AUROC, score quantiles per class, and thresholds: clean = the normal 90th percentile (clean frames rarely
look anomalous), reject = the abnormal 25th percentile, bounded so that clean < reject. Frames between the two are
"uncertain", which is what makes Gemma rerun the inspection.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="folder with normal/ and abnormal/")
    ap.add_argument("--limit", type=int, default=400, help="max crops per class")
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    from sklearn.metrics import roc_auc_score

    from src.orchestrator.inspection import AnomalibScorer

    scorer = AnomalibScorer(args.model, args.device)
    rng = np.random.default_rng(0)
    scores = {}
    for kind in ("normal", "abnormal"):
        files = sorted((args.root / kind).glob("*.png"))
        files = [files[i] for i in sorted(rng.choice(len(files), min(args.limit, len(files)), replace=False))]
        scores[kind] = [scorer.score(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB))[0] for f in files]
    n, a = np.array(scores["normal"]), np.array(scores["abnormal"])
    auroc = float(roc_auc_score(np.r_[np.zeros(len(n)), np.ones(len(a))], np.r_[n, a]))
    clean = float(np.quantile(n, .90))
    reject = float(np.quantile(a, .25))
    if reject <= clean:
        mid = (clean + reject) / 2
        clean, reject = mid - .02, mid + .02
    q = lambda x: {p: round(float(np.quantile(x, p / 100)), 3) for p in (5, 25, 50, 75, 90, 95)}  # noqa: E731
    result = {"model": str(args.model), "root": str(args.root), "n_normal": len(n), "n_abnormal": len(a),
              "auroc": round(auroc, 4), "normal_quantiles": q(n), "abnormal_quantiles": q(a),
              "suggested": {"clean": round(clean, 3), "reject": round(reject, 3)},
              "frame_rates_at_suggested": {
                  "normal_clean": round(float(np.mean(n <= clean)), 3), "normal_uncertain": round(float(np.mean((n > clean) & (n < reject))), 3),
                  "normal_defect": round(float(np.mean(n >= reject)), 3),
                  "abnormal_defect": round(float(np.mean(a >= reject)), 3), "abnormal_clean": round(float(np.mean(a <= clean)), 3)}}
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
