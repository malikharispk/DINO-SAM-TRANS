from __future__ import annotations

import numpy as np


def segmentation_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    iou = tp / max(1, tp + fp + fn)
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def steering_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    err = pred - gt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    max_error = float(np.max(np.abs(err)))
    r = float(np.corrcoef(pred, gt)[0, 1]) if len(pred) > 1 else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    r2 = 1.0 - ss_res / max(1e-9, ss_tot)
    return {"rmse": rmse, "mae": mae, "max_error": max_error, "pearson_r": r, "r2": r2}
