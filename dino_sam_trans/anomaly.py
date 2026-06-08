from __future__ import annotations

from collections import deque
import numpy as np
from sklearn.cluster import KMeans


class RoadPrototypeAnomalyScorer:
    def __init__(self, k: int = 5, lower_fraction: float = 0.30, tau: float = 0.5,
                 ema: float = 0.90, buffer_size: int = 100) -> None:
        self.k = k
        self.lower_fraction = lower_fraction
        self.tau = tau
        self.ema = ema
        self.buffer = deque(maxlen=buffer_size)
        self.prototypes: np.ndarray | None = None

    def _road_tokens(self, features: np.ndarray) -> np.ndarray:
        h = features.shape[0]
        start = int(h * (1.0 - self.lower_fraction))
        return features[start:, :, :].reshape(-1, features.shape[-1])

    def update(self, features: np.ndarray) -> None:
        road = self._road_tokens(features)
        self.buffer.append(road)
        all_road = np.concatenate(list(self.buffer), axis=0)
        km = KMeans(n_clusters=self.k, n_init="auto", random_state=42).fit(all_road)
        new_proto = km.cluster_centers_.astype(np.float32)
        if self.prototypes is None:
            self.prototypes = new_proto
        else:
            self.prototypes = self.ema * self.prototypes + (1.0 - self.ema) * new_proto

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.prototypes is None:
            self.update(features)
        flat = features.reshape(-1, features.shape[-1])
        d = np.linalg.norm(flat[:, None, :] - self.prototypes[None, :, :], axis=-1).min(axis=1)
        s = 1.0 - np.exp(-d / self.tau)
        return s.reshape(features.shape[:2]).astype(np.float32)
