"""Fit a small, regularized policy correction from paired decisions."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .features import FORMAT


def paired_result(trial):
    row = {k: trial[k] for k in ("seed", "original", "other", "control", "treatment")}
    if "rival_control" in trial or "rival_treatment" in trial:
        if any(trial.get(k) not in (0, .5, 1) for k in ("rival_control", "rival_treatment")):
            raise ValueError("invalid opponent continuation")
        row["rival_gain"] = trial["rival_treatment"] - trial["rival_control"]
    return row


def blend(rows, target, weight):
    # Two paired differences at the same menu are one observation.
    if not weight:
        return target
    if any("rival_gain" not in row for row in rows):
        raise ValueError("every decision needs a paired opponent continuation")
    rival = target.new_tensor([row["rival_gain"] for row in rows])
    return torch.lerp(target, rival, weight)


def estimates(path, rows, *, dtype=torch.float32):
    """Verify a transferred forecast against every intervention before fitting."""
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        result = []
        for row, values in zip(rows, map(json.loads, f), strict=True):
            if (not isinstance(values, list) or len(values) != 6
                    or values[:-1] != [row[k] for k in ("seed", "original", "other", "control", "treatment")]
                    or type(values[-1]) not in (int, float) or not -1 <= values[-1] <= 1):
                raise ValueError("mismatched forecast")
            result.append(values[-1])
    return torch.tensor(result, dtype=dtype)


def train(description, objective, training, configure, *, ridge, threshold, prior=None):
    from .model import device_for, digest_of, load_policy
    from .train import save_epoch
    from .value import gains

    p = argparse.ArgumentParser(description=description)
    p.add_argument("trials", type=Path)
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    forecast = p.add_mutually_exclusive_group()
    forecast.add_argument("--positions", type=Path)
    forecast.add_argument("--estimates", type=Path, help="checked out-of-fold differences from another host")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ridge", type=float, default=ridge)
    p.add_argument("--threshold", type=float, default=threshold)
    p.add_argument("--position-weight", type=float, default=.65)
    p.set_defaults(prior_weight=0., continuation_weight=0.)
    if prior is not None:
        p.add_argument("--prior-weight", type=float, help="center ridge on this fraction of the previous fit")
        p.add_argument("--continuation-weight", type=float, help="weight of the second opponent's paired return")
    a = p.parse_args()
    if not 0 <= a.prior_weight <= 1 or not 0 <= a.continuation_weight <= 1:
        p.error("prior and continuation weights must be in [0,1]")
    if (a.output.exists() or not 0 < a.ridge < math.inf or not 0 < a.threshold < 1
            or not 0 < a.position_weight <= 1 or (a.device != "cpu" and not a.positions)):
        p.error("use a new output, positive ridge, a threshold in (0,1) and position weight in (0,1]")
    policy = load_policy(a.init)
    rows, keys, x = training(policy, a.trials, positions=bool(a.positions))
    target = torch.tensor([r["treatment"] - r["control"] for r in rows], dtype=torch.float32)
    if a.positions or a.estimates:
        value = (gains([a.positions], rows, 1., device_for(a.device)) if a.positions
                 else estimates(a.estimates, rows))
        target = torch.lerp(target, value, a.position_weight)
    target = blend(rows, target, a.continuation_weight)
    # Each comparison may be sampled at a different rate (e.g. four slots out of six).
    if "weight" in rows[0]:
        scale = torch.tensor([r["weight"] for r in rows], dtype=torch.float64).sqrt()
        x = x * scale[:, None]
        target = target * scale
    gram = x.T @ x
    gram.diagonal().add_(a.ridge)
    rhs = x.T @ target
    if a.prior_weight:
        rhs += a.ridge * a.prior_weight * prior(policy, keys)
    w = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram)).flatten().float()
    spec = configure(policy, keys, w, a.threshold)
    info = dict(trials=len(rows), seeds=len({r["seed"] for r in rows}), ridge=a.ridge, threshold=a.threshold,
                position_weight=a.position_weight if a.positions or a.estimates else 0)
    if a.prior_weight or a.continuation_weight:
        info.update(prior_weight=a.prior_weight, continuation_weight=a.continuation_weight)
    weights = policy.net.state_dict()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    digest = digest_of(weights, spec.get("tactics"), spec.get("draft_comparison"))
    save_epoch(a.output, dict(weights=weights, digest=digest, parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective=objective,
                              opponent_view="full", train=info, **spec))
    print(json.dumps(info))
