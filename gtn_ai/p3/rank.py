"""Learn a small conditional advantage over alternatives played through by the Rust engine."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from . import tactics
from .features import FORMAT, SCORE_TOLERANCE
from .positions import snapshot


class Ranker(nn.Module):
    """Compare the best two distinct actions when their policy scores are close."""

    def __init__(self, data):
        super().__init__()
        self.labels = {tuple(key): i for i, key in enumerate(data["labels"])}
        self.margin = data["margin"]
        self.threshold = data["threshold"]
        shape = [tactics.MOVE + tactics.TRADE, len(self.labels), tactics.MOVE * tactics.CONTEXT]
        w = data["coefficients"]
        if (w.shape != (sum(shape),) or w.dtype != torch.float32 or not torch.isfinite(w).all()
                or not 0 < self.margin < math.inf or not 0 <= self.threshold < 1):
            raise ValueError("invalid tactical comparison")
        scale, ids, cross = w.split(shape)
        self.register_buffer("scale", scale)
        self.register_buffer("identity", nn.functional.pad(ids, (0, 1)))
        self.register_buffer("cross", cross.view(tactics.CONTEXT, tactics.MOVE))

    def finalists(self, logits, groups):
        def pick(scores):
            top = scores.amax(-1, keepdim=True) - SCORE_TOLERANCE
            return (scores >= top).float().argmax(-1, keepdim=True)

        first = pick(logits)
        other = groups != groups.gather(-1, first)
        alternative = logits.masked_fill(~other, -1e9)
        second = pick(alternative)
        limit = logits.gather(-1, first) - self.margin - SCORE_TOLERANCE
        close = other.gather(-1, second) & (alternative.amax(-1, keepdim=True) >= limit)
        return first, second, close

    def gain(self, context, delta, left, right):
        delta = delta.clamp(-3, 3)
        gain = delta @ self.scale + self.identity[right] - self.identity[left]
        return gain + ((context @ self.cross) * delta[..., :tactics.MOVE]).sum(-1)

    def forward(self, logits, context, moves, kinds, groups):
        first, second, close = self.finalists(logits, groups)
        gain = self.gain(context, moves[second] - moves[first], kinds[first], kinds[second])
        slots = torch.arange(logits.shape[0], device=logits.device)
        choose = close & (gain > self.threshold) & (slots == second)
        return torch.where(choose, logits.max() + 1, logits)

    def revise(self, rows, logits, groups):
        # During rollouts only compute the two contenders on eligible menus.
        width = logits.shape[1]
        ids = torch.tensor([g + [0] * (width - len(g)) for g in groups])
        first, second, close = self.finalists(logits, ids)
        cases = close[:, 0].nonzero().flatten()
        if not len(cases):
            return logits
        states, moves, keys = [], [], []
        slots = torch.cat((first[cases], second[cases]), 1)
        for i, pair in zip(cases.tolist(), slots.tolist(), strict=True):
            row = rows[i]
            menu = tactics.Menu(row["observation"])
            states.append(menu.context)
            for slot in pair:
                move, key = menu.features(row["legal_actions"][slot])
                moves.append(move)
                keys.append(self.labels.get(key, len(self.labels)))
        x = torch.tensor(moves, dtype=torch.float32)
        kinds = torch.tensor(keys)
        context = torch.tensor(states, dtype=torch.float32).clamp_(-3, 3)
        gain = self.gain(context, x[1::2] - x[::2], kinds[::2], kinds[1::2])
        replace = cases[gain > self.threshold]
        logits[replace, second[replace, 0]] = logits[replace].amax(-1) + 1
        return logits


def examples(paths, policy, positions):
    from .improve import read_trials

    ids, rows, moves, states, choices = {}, [], [], [], []
    for r in read_trials(paths, policy, one_step=True):
        if r["stage"] != "battle":
            raise ValueError("expected paired battle choices")
        menu = tactics.Menu(r["observation"])
        (a, left), (b, right) = (menu.features(r["legal_actions"][r[k]]) for k in ("original", "other"))
        moves.append([y - x for x, y in zip(a, b, strict=True)])
        states.append(menu.context)
        choices.append([ids.setdefault(k, len(ids)) for k in (left, right)])
        rows.append({k: r[k] for k in ("seed", "control", "treatment")})
        if positions:
            rows[-1]["snapshot"] = snapshot(r["observation"])
    if not rows:
        raise ValueError("no paired decisions")
    x = torch.tensor(moves, dtype=torch.float32).clamp_(-3, 3)
    state = torch.tensor(states, dtype=torch.float32).clamp_(-3, 3)
    cross = (state[:, :, None] * x[:, None, :tactics.MOVE]).flatten(1)
    hot = nn.functional.one_hot(torch.tensor(choices), len(ids))
    return rows, list(ids), torch.cat((x, (hot[:, 1] - hot[:, 0]).float(), cross), 1)


def fit(rows, matrix, paths, weight, ridge, device):
    if paths:
        from .value import gains
        score = gains(paths, rows, weight, device)
    else:
        score = torch.tensor([r["treatment"] - r["control"] for r in rows])
    gram = matrix.T @ matrix
    gram.diagonal().add_(ridge)
    return torch.linalg.solve(gram, matrix.T @ score)


def main(argv=None):
    from .model import device_for, digest_of, load_policy
    from .train import save_epoch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--positions", type=Path, nargs="+")
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--position-weight", type=float, default=.65)
    p.add_argument("--ridge", type=float, default=120.)
    p.add_argument("--margin", type=float, default=3.2, help="maximum policy logit gap")
    p.add_argument("--threshold", type=float, default=.01, help="minimum predicted score gain")
    a = p.parse_args(argv)
    if a.output.exists() or not 0 < a.ridge < math.inf or not 0 < a.position_weight <= 1:
        p.error("use a new output path, positive ridge and a weight in (0,1]")
    if not 0 < a.margin < math.inf or not 0 <= a.threshold < 1:
        p.error("use a positive margin and a threshold in [0,1)")
    if a.positions and len(a.positions) != len(a.trials):
        p.error("supply one position trace per trial file")
    policy = load_policy(a.init, trainable=True)
    if policy.opponent_view != "full":
        p.error("this comparison requires a full-view battle policy")
    rows, labels, x = examples(a.trials, policy, a.positions)
    coefficients = fit(rows, x, a.positions, a.position_weight, a.ridge, device_for(a.device))
    spec = dict(labels=labels, coefficients=coefficients, margin=a.margin, threshold=a.threshold)
    Ranker(spec)
    weights = policy.net.state_dict()
    summary = dict(trials=len(rows), seeds=len({r["seed"] for r in rows}), coefficients=len(coefficients),
                   ridge=a.ridge, position_weight=a.position_weight if a.positions else 0, device=a.device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=weights, digest=digest_of(weights, spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="tactics",
                              opponent_view="full", train=summary, tactics=spec))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
