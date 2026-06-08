from __future__ import annotations

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


class DINOv2FeatureExtractor(nn.Module):
    """Frozen DINOv2 feature extractor using torch.hub.

    Requires internet on first model download or a cached torch hub model.
    For offline experiments, replace this class with a local DINOv2 import.
    """

    def __init__(self, model_name: str = "dinov2_vitl14", device: str = "cuda") -> None:
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.preprocess = transforms.Compose([
            transforms.Resize((518, 518)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    @torch.no_grad()
    def forward(self, image: Image.Image) -> torch.Tensor:
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        features = self.model.forward_features(x)["x_norm_patchtokens"]
        h = w = int(features.shape[1] ** 0.5)
        return features.reshape(1, h, w, -1).squeeze(0).cpu()
