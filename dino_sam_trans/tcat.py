from __future__ import annotations

import torch
import torch.nn as nn


class TCAT(nn.Module):
    def __init__(self, feature_dim: int = 1024, hidden_dim: int = 512, num_layers: int = 6,
                 num_heads: int = 8, ff_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(feature_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                               dim_feedforward=ff_dim, dropout=dropout,
                                               batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1), nn.Tanh()
        )

    def forward(self, current_features: torch.Tensor, previous_features: torch.Tensor | None = None,
                mask_weights: torch.Tensor | None = None) -> torch.Tensor:
        # current_features: B,N,D
        if previous_features is not None:
            x = torch.cat([current_features, previous_features], dim=1)
        else:
            x = current_features
        x = self.proj(x)
        if mask_weights is not None:
            # simple obstacle-aware bias by scaling token embeddings
            mw = torch.cat([mask_weights, mask_weights], dim=1) if previous_features is not None else mask_weights
            x = x * (0.2 + mw.unsqueeze(-1))
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        y = self.encoder(x)[:, 0]
        return self.head(y).squeeze(-1)
