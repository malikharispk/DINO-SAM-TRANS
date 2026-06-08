from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
from dino_sam_trans.metrics import segmentation_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--config", required=False)
    args = ap.parse_args()

    scores = []
    for p in sorted(Path(args.pred).glob("*.png")):
        g = Path(args.gt) / p.name
        if not g.exists():
            continue
        pred = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127
        gt = cv2.imread(str(g), cv2.IMREAD_GRAYSCALE) > 127
        scores.append(segmentation_metrics(pred, gt))
    if not scores:
        print("No matching prediction/ground-truth masks found.")
        return
    avg = {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}
    print(avg)


if __name__ == "__main__":
    main()
