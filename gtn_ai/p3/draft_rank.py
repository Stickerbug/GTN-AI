"""Review a draft pick against the current policy's preference margin."""
from __future__ import annotations

import argparse
import json
import math
from array import array
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import composition
from .rank import Ranker


class DraftRanker(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.labels = {tuple(k): i for i, k in enumerate(spec["labels"])}
        weights = spec["coefficients"]
        self.threshold = spec["threshold"]
        if (len(self.labels) != len(spec["labels"]) or weights.shape != (len(self.labels) + 3,)
                or weights.dtype != torch.float32 or not torch.isfinite(weights).all()
                or not 0 < self.threshold < 1):
            raise ValueError("invalid draft comparison")
        self.register_buffer("weight", weights)
        self.exchange = None
        if "exchange" in spec:
            from .exchange import Exchange
            self.exchange = Exchange(spec["exchange"])

    def forward(self, logits, data):
        active = data[..., 0] > 0
        top = logits.amax(-1, keepdim=True)
        gap = (logits - top) / 12.
        scores = data[..., 2:] @ self.weight[3:]
        scores = scores + gap * (self.weight[0] + self.weight[2] * data[..., 1])
        scores = scores + (3 * gap).clamp_min(-1.) * (.55 * self.weight[1])
        scores = scores.masked_fill(~active, -1e9)
        original = Ranker._pick(logits)
        candidate = scores.argmax(-1, keepdim=True)
        change = scores.gather(-1, candidate) > scores.gather(-1, original) + self.threshold
        selected = torch.arange(logits.shape[-1], device=logits.device) == candidate
        return torch.where(change & selected & active, top + 1., logits)

    def revise(self, rows, logits):
        if self.exchange is not None:
            logits = self.exchange.revise(rows, logits)
        chosen = [i for i, r in enumerate(rows) if r["legal_actions"][0]["kind"] == "draft_pick"]
        if not chosen:
            return logits
        # A simultaneous mulligan may have hundreds of legal subsets.
        # The short draft offers in the same batch do not need that padding.
        width = max(len(rows[i]["legal_actions"]) for i in chosen)
        inputs = np.zeros((len(chosen), width, len(self.labels) + 2), np.float32)
        for buf, i in zip(inputs, chosen):
            composition.fill(rows[i], self.labels, buf)
        logits[chosen, :width] = self(logits[chosen, :width], torch.from_numpy(inputs))
        return logits


def examples(policy, sources, position_weight):
    """One sparse difference per actual intervention, without labeling untested cards."""
    from scipy.sparse import csr_matrix

    from . import decks
    from .improve import read_trials

    labels, seeds, targets, sizes = {}, set(), [], []
    values, indices, starts = array("f"), array("i"), array("i", [0])
    for trials, trace in sources:
        rows, profiles = [], {}
        stream = read_trials([trials], policy, one_step=True)
        while batch := list(islice(stream, 192)):
            for row, (scores, _) in zip(batch, policy.predict(batch), strict=True):
                if row["stage"] != "draft" or row["seed"] in seeds:
                    raise ValueError("expected independent draft sources")
                obs = row["observation"]
                events = tuple(obs[side]["opening_event"]["id"] for side in ("self", "opponent"))
                rows.append(dict(seed=row["seed"], openings=events, control=row["control"], treatment=row["treatment"]))
                for cards in (obs["self"]["draft_picks"], obs["self"]["draft_options"], obs["opponent"]["draft_picks"]):
                    for card in cards:
                        if card["def_id"] not in profiles:
                            profiles[card["def_id"]] = decks.profile(card)
                progress, choices = composition.terms(row)
                top = max(scores)
                for index, sign in ((row["original"], -1), (row["other"], 1)):
                    gap = (scores[index] - top) / 12.
                    indices.extend((0, 1, 2))
                    values.extend((sign * gap, sign * .55 * max(-1., 3 * gap), sign * gap * progress))
                    for key, value in choices[index]:
                        if value:
                            indices.append(labels.setdefault(key, len(labels)) + 3)
                            values.append(sign * value)
                starts.append(len(values))
        if not rows:
            raise ValueError("empty draft source")
        seeds.update(r["seed"] for r in rows)
        sizes.append(len(rows))
        targets.append(decks.gains([trace], rows, profiles, position_weight))
    matrix = csr_matrix((values, indices, starts), shape=(sum(sizes), len(labels) + 3))
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return list(labels), matrix, torch.cat(targets).numpy(), sizes, len(seeds)


def fit(matrix, target, weights, ridge):
    """Diagonally preconditioned ridge. Do not materialize a dense card-pair Gram matrix."""
    from scipy.sparse.linalg import LinearOperator, cg

    n = matrix.shape[1]
    # CG uses double precision. Convert once, not twice in every sparse product.
    matrix = matrix.astype(weights.dtype, copy=False)
    transposed = matrix.T

    def multiply(vector):
        return transposed @ (weights * (matrix @ vector)) + ridge * vector

    d = matrix.power(2).T @ weights + ridge
    op = LinearOperator((n, n), matvec=multiply, dtype=weights.dtype)
    scale = LinearOperator((n, n), matvec=lambda x: x / d, dtype=weights.dtype)
    coef, status = cg(op, transposed @ (target * weights), M=scale, rtol=1.e-7, maxiter=1024)
    if status:
        raise RuntimeError(f"draft comparison fit did not converge (CG status {status})")
    return torch.from_numpy(coef).float()


def main(argv=None):
    from .features import FORMAT
    from .model import digest_of, load_policy
    from .train import save_epoch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--positions", type=Path, required=True, nargs="+")
    p.add_argument("--source-weights", type=float, nargs="+", help="per-comparison multipliers in file order")
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ridge", type=float, default=110.)
    p.add_argument("--threshold", type=float, default=.02)
    p.add_argument("--position-weight", type=float, default=.72)
    a = p.parse_args(argv)
    if (a.output.exists() or not 0 < a.ridge < math.inf or not 0 < a.threshold < 1
            or not 0 < a.position_weight <= 1):
        p.error("use a new output, positive ridge, threshold in (0,1) and position weight in (0,1]")
    multipliers = a.source_weights or [1.] * len(a.trials)
    if not len(multipliers) == len(a.trials) == len(a.positions) or not all(0 < w < math.inf for w in multipliers):
        p.error("supply one position trace and one positive multiplier per trial file")

    policy = load_policy(a.init, trainable=True)
    if policy.opponent_view != "full":
        p.error("expected a full-view neural opening policy")
    sources = zip(a.trials, a.positions, strict=True)
    keys, matrix, target, sizes, count = examples(policy, sources, a.position_weight)
    coef = fit(matrix, target, np.repeat(multipliers, sizes), a.ridge)
    spec = dict(labels=keys, threshold=a.threshold, coefficients=coef)
    DraftRanker(spec)
    summary = dict(seeds=count, trials=len(target), source_sizes=sizes, source_weights=multipliers,
                   ridge=a.ridge, threshold=a.threshold, coefficients=len(coef), position_weight=a.position_weight)
    weights = policy.net.state_dict()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=weights, digest=digest_of(weights, draft=spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="draft_comparison",
                              opponent_view="full", train=summary, draft_comparison=spec))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
