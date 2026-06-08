from __future__ import annotations

import argparse
from pathlib import Path
import yaml
import cv2
import numpy as np
from PIL import Image

from dino_sam_trans.dino_features import DINOv2FeatureExtractor
from dino_sam_trans.anomaly import RoadPrototypeAnomalyScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGB")
    extractor = DINOv2FeatureExtractor(cfg["model"]["dino_variant"], cfg.get("device", "cuda"))
    scorer = RoadPrototypeAnomalyScorer(
        k=cfg["anomaly"]["k_prototypes"],
        lower_fraction=cfg["anomaly"]["road_lower_fraction"],
        tau=cfg["anomaly"]["temperature_tau"],
        ema=cfg["anomaly"]["ema_momentum"],
        buffer_size=cfg["anomaly"]["buffer_size"],
    )
    features = extractor(image).numpy()
    heat = scorer.score(features)
    heat_big = cv2.resize(heat, image.size, interpolation=cv2.INTER_CUBIC)
    mask = (heat_big > cfg["anomaly"]["threshold"]).astype(np.uint8) * 255

    cv2.imwrite(str(out / "anomaly_heatmap.png"), (heat_big * 255).astype(np.uint8))
    cv2.imwrite(str(out / "coarse_mask.png"), mask)
    print(f"Saved outputs to {out}")


if __name__ == "__main__":
    main()
