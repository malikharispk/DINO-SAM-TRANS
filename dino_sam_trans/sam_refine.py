from __future__ import annotations

import numpy as np
from PIL import Image


def sample_prompt_points(heatmap: np.ndarray, pos_thr: float = 0.8, neg_thr: float = 0.2,
                         max_pos: int = 32, max_neg: int = 32) -> tuple[np.ndarray, np.ndarray]:
    pos = np.argwhere(heatmap >= pos_thr)
    neg = np.argwhere(heatmap <= neg_thr)
    if len(pos) > max_pos:
        pos = pos[np.linspace(0, len(pos) - 1, max_pos).astype(int)]
    if len(neg) > max_neg:
        neg = neg[np.linspace(0, len(neg) - 1, max_neg).astype(int)]
    # SAM expects x,y points; np.argwhere returns y,x
    points = np.concatenate([pos[:, ::-1], neg[:, ::-1]], axis=0) if len(pos) and len(neg) else np.empty((0, 2))
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))], axis=0).astype(np.int32)
    return points.astype(np.float32), labels


class SAMRefiner:
    """Wrapper for Segment Anything. Install segment-anything separately."""

    def __init__(self, checkpoint: str, model_type: str = "vit_h", device: str = "cuda") -> None:
        from segment_anything import SamPredictor, sam_model_registry
        import torch
        self.device = device if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(self.device)
        self.predictor = SamPredictor(sam)

    def refine(self, image_rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        heat_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h))) / 255.0
        points, labels = sample_prompt_points(heat_resized)
        self.predictor.set_image(image_rgb)
        if len(points) == 0:
            return (heat_resized > 0.5).astype(np.uint8)
        masks, scores, _ = self.predictor.predict(point_coords=points, point_labels=labels, multimask_output=True)
        best = int(np.argmax(scores))
        return masks[best].astype(np.uint8)
