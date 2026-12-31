"""Build matched draft labels on one device, independently of the sparse policy fit."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import decks
from .improve import read_trials
from .model import device_for, load_policy


def predict(tables, scores, folds, device, blend):
    # Train on real deals. The second projection removes the opponent, turn
    # order and luck of the draw for a separate diagnostic, never a new label.
    x = tables[:, 0].contiguous().to(device)
    y = scores.to(device)
    values = torch.empty_like(tables[:, :, 0])
    for fold in range(5):
        test = folds == fold
        if not test.any():
            continue
        ix = (~test).nonzero().flatten().to(device)
        train, truth = x.index_select(0, ix), y.index_select(0, ix)
        valid = tables[test].flatten(0, 1).to(device)
        gram = (train.T @ train).cpu().double()
        gram.diagonal().add_(72)
        coef = torch.linalg.solve(gram, (train.T @ truth).cpu().double()).float().to(device)
        linear = valid @ coef
        net = nn.Sequential(nn.Linear(x.shape[1], 80), nn.SiLU(), nn.Linear(80, 1)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.08)
        for _ in range(4):
            for batch in torch.randperm(len(train), device=device).split(512):
                pred = net(train.index_select(0, batch)).flatten()
                loss = (pred - truth.index_select(0, batch)).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            forecasts = torch.stack((linear, net(valid).flatten())).cpu()
            if not torch.isfinite(forecasts).all():
                raise ValueError("non-finite deck forecast")
            linear, neural = forecasts.clamp_(-.5, .5)
            values[test] = torch.lerp(linear, neural, blend).view(-1, 2)
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--positions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--blend", nargs=2, type=float, default=(14., 9.), metavar=("LINEAR", "NEURAL"))
    a = p.parse_args()
    if a.output.exists() or min(a.blend) <= 0 or not math.isfinite(sum(a.blend)):
        p.error("use a new output and two positive blend weights")
    policy = load_policy(a.init)
    device = device_for(a.device)
    profiles = {}
    rows = [decks.intervention(r, profiles) for r in read_trials([a.trials], policy, one_step=True)]
    tables, scores, folds, pairs = decks.pack([a.positions], rows, profiles, True)
    torch.manual_seed(611)
    values = predict(tables, scores, folds, device, a.blend[1] / sum(a.blend))
    gains = values[pairs[:, 1]] - values[pairs[:, 0]]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.output, "xt", encoding="utf-8", compresslevel=2) as out:
        for r, v in zip(rows, gains[:, 0].tolist(), strict=True):
            record = [r[k] for k in ("seed", "original", "other", "control", "treatment")]
            out.write(json.dumps(record + [v], allow_nan=False) + "\n")
    print(json.dumps(dict(trials=len(rows), deals=len(scores), seeds=len({r["seed"] for r in rows}),
                          blend=a.blend, device=a.device, fingerprint=policy.fingerprint,
                          mean_gain=gains[:, 0].mean().item(), mean_isolated_gain=gains[:, 1].mean().item())))


if __name__ == "__main__":
    main()
