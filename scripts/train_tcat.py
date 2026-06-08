from __future__ import annotations

import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dino_sam_trans.tcat import TCAT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    # Placeholder tensors. Replace with extracted DINOv2 feature tensors from your dataset.
    n_samples, n_tokens, d = 256, 37 * 37, cfg["model"]["dino_feature_dim"]
    x = torch.randn(n_samples, n_tokens, d)
    prev = torch.randn(n_samples, n_tokens, d)
    masks = torch.ones(n_samples, n_tokens)
    y = torch.randn(n_samples).clamp(-1, 1)

    loader = DataLoader(TensorDataset(x, prev, masks, y), batch_size=cfg["training"]["batch_size"], shuffle=True)
    model = TCAT(feature_dim=d,
                 hidden_dim=cfg["tcat"]["hidden_dim"],
                 num_layers=cfg["tcat"]["num_layers"],
                 num_heads=cfg["tcat"]["num_heads"],
                 ff_dim=cfg["tcat"]["ff_dim"],
                 dropout=cfg["tcat"]["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    loss_fn = nn.MSELoss()

    for epoch in range(cfg["training"]["epochs"]):
        total = 0.0
        for xb, pb, mb, yb in loader:
            pred = model(xb, pb, mb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss)
        print(f"epoch={epoch+1} loss={total/len(loader):.4f}")

    torch.save(model.state_dict(), "tcat.pt")
    print("Saved tcat.pt")


if __name__ == "__main__":
    main()
