from __future__ import annotations

import numpy as np
from PIL import Image


def compute_threat(mask: np.ndarray, anomaly: np.ndarray, cfg: dict) -> float:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0.0
    h, w = mask.shape[:2]
    xc = float(xs.mean())
    yb = float(ys.max())
    width = float(xs.max() - xs.min() + 1)

    delta_x = abs(xc - w / 2.0) / (w / 2.0)
    t_spatial = max(0.0, 1.0 - delta_x)

    f = cfg.get("focal_px", 900)
    hcam = cfg.get("camera_height_m", 1.2)
    yh = cfg.get("horizon_y", h * 0.4)
    alpha = cfg.get("alpha_width", 0.4)
    z = (f * hcam) / max(1.0, yb - yh)
    t_scale = min(1.0, width / max(1e-6, alpha * z))

    small_anom = np.array(Image.fromarray((anomaly * 255).astype(np.uint8)).resize((w, h))) / 255.0
    t_feature = float(small_anom[mask > 0].mean()) if np.any(mask > 0) else 0.0

    return float(cfg.get("spatial_weight", 0.4) * t_spatial +
                 cfg.get("scale_weight", 0.3) * t_scale +
                 cfg.get("feature_weight", 0.3) * t_feature)
