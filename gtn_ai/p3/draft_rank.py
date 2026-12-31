"""Review a draft pick against the current policy's preference margin."""
from __future__ import annotations

import argparse
import json
import math
from array import array
from copy import copy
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


def examples(policy, sources, position_weight, *, transferred=False, first_mana=False):
    """One sparse difference per actual intervention, without labeling untested cards."""
    from scipy.sparse import csr_matrix

    from . import decks
    from .comparison import estimates, paired_result
    from .improve import read_trials

    # We fit the replacement in the original logit coordinates. Applying
    # the old correction first would change the margin it was trained on.
    labels = policy.composer.labels.copy() if policy.composer is not None else {}
    mana = first_mana or any(k[0] == "first_mana" for k in labels)
    policy = copy(policy)
    policy.composer = None
    seeds, targets, sizes = set(), [], []
    values, indices, starts = array("f"), array("i"), array("i", [0])
    for trials, trace in sources:
        rows, profiles = [], {}
        outcomes = transferred or trace is None
        stream = read_trials([trials], policy, one_step=True)
        while batch := list(islice(stream, 192)):
            for row, (scores, _) in zip(batch, policy.predict(batch), strict=True):
                if row["stage"] != "draft" or row["seed"] in seeds:
                    raise ValueError("expected independent draft sources")
                rows.append(paired_result(row) if outcomes else decks.intervention(row, profiles))
                progress, choices = composition.terms(row, mana=mana)
                top = max(scores)
                compared = {row["original"]: -1, row["other"]: 1}
                # A refresh keeps the old vocabulary, extending it in menu order.
                # Only the observed comparison contributes to the regression.
                for index in (range(len(choices)) if policy.draft else compared):
                    sign = compared.get(index, 0)
                    if sign:
                        gap = (scores[index] - top) / 12.
                        indices.extend((0, 1, 2))
                        values.extend((sign * gap, sign * .55 * max(-1., 3 * gap), sign * gap * progress))
                    for key, value in choices[index]:
                        if value:
                            if first_mana and key[0] != "first_mana" and key not in labels:
                                continue
                            column = labels.setdefault(key, len(labels)) + 3
                            if sign:
                                indices.append(column)
                                values.append(sign * value)
                starts.append(len(values))
        if not rows:
            raise ValueError("empty draft source")
        seeds.update(r["seed"] for r in rows)
        sizes.append(len(rows))
        if outcomes:
            truth = torch.tensor([r["treatment"] - r["control"] for r in rows], dtype=torch.float64)
            if trace is not None:
                truth = torch.lerp(truth, estimates(trace, rows, dtype=truth.dtype), position_weight)
            targets.append(truth)
        else:
            targets.append(decks.gains([trace], rows, profiles, position_weight))
    matrix = csr_matrix((values, indices, starts), shape=(sum(sizes), len(labels) + 3))
    if policy.draft:
        matrix = matrix.astype(np.float64)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return list(labels), matrix, torch.cat(targets).numpy(), sizes, len(seeds)


def fit(matrix, target, weights, ridge):
    """Diagonally preconditioned ridge. Do not materialize a dense card-pair Gram matrix."""
    from scipy.sparse.linalg import LinearOperator, cg

    n = matrix.shape[1]
    # CG uses double precision. Convert once, not twice in every sparse product.
    weights = np.asarray(weights, dtype=np.float64)
    matrix = matrix.astype(np.float64, copy=False)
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
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--positions", type=Path, nargs="+")
    source.add_argument("--estimates", type=Path, nargs="+", help="aligned held-out forecasts in trial order")
    source.add_argument("--outcomes", action="store_true", help="use the two actual results directly")
    p.add_argument("--prior-weight", type=float, help="center ridge on this fraction of the existing draft comparison")
    update = p.add_mutually_exclusive_group()
    update.add_argument("--first-mana-update", action="store_true", help="refit the first mana pick by event")
    update.add_argument("--card-update", action="store_true", help="only refit card identities and copy counts")
    update.add_argument("--coarse-update", action="store_true", help="fit only whole units of change around the prior")
    p.add_argument("--source-weights", type=float, nargs="+", help="per-comparison multipliers in file order")
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ridge", type=float, default=110.)
    p.add_argument("--threshold", type=float)
    p.add_argument("--position-weight", type=float)
    a = p.parse_args(argv)
    if a.outcomes and a.position_weight is not None:
        p.error("--outcomes uses no position estimates")
    if a.position_weight is not None and not 0 < a.position_weight <= 1:
        p.error("position weight must be in (0,1]")
    if a.output.exists() or not 0 < a.ridge < math.inf or (a.threshold is not None and not 0 < a.threshold < 1):
        p.error("use a new output, positive ridge and threshold in (0,1)")
    a.position_weight = 0. if a.outcomes else (a.position_weight or .72)
    multipliers = a.source_weights or [1.] * len(a.trials)
    traces = a.estimates or a.positions or [None] * len(a.trials)
    if not len(multipliers) == len(a.trials) == len(traces) or not all(0 < w < math.inf for w in multipliers):
        p.error("supply one trace or forecast and one positive multiplier per trial file")

    policy = load_policy(a.init)
    if policy.opponent_view != "full" or policy.ranker is not None:
        p.error("expected a full-view opening policy")
    if (policy.draft is None) != (a.prior_weight is None) or (
            a.prior_weight is not None and not 0 <= a.prior_weight <= 1):
        p.error("use --prior-weight in [0,1] only when updating an existing draft comparison")
    if (a.card_update or a.first_mana_update) and a.prior_weight != 1:
        p.error("updating only selected coefficients requires --prior-weight 1")
    if a.threshold is None:
        a.threshold = policy.draft["threshold"] if a.first_mana_update else .02
    if a.coarse_update and not a.prior_weight:
        p.error("--coarse-update needs a positive prior weight")
    sources = zip(a.trials, traces, strict=True)
    keys, matrix, target, sizes, count = examples(policy, sources, a.position_weight, transferred=bool(a.estimates),
                                                   first_mana=a.first_mana_update)
    spec = dict(policy.draft or {})
    prior = torch.zeros(matrix.shape[1], dtype=torch.float64)
    if policy.draft:
        old = policy.draft["coefficients"]
        prior[:len(old)] = old.double() * a.prior_weight
        target = target - matrix @ prior.numpy()
    if a.coarse_update:
        # Keep the full prior and inference features. Only estimate an update
        # from changes of at least one unit, ignoring small context differences.
        np.trunc(matrix.data, out=matrix.data)
        matrix.eliminate_zeros()
    if a.card_update or a.first_mana_update:
        # Score the full prior above, then only adjust the requested terms.
        terms = {"first_mana"} if a.first_mana_update else {"id", "mine", "dupe", "more", "theirs"}
        active = np.array([False] * 3 + [key[0] in terms for key in keys])
        matrix.data[~active[matrix.indices]] = 0
        matrix.eliminate_zeros()
        if not matrix.nnz:
            p.error("no comparisons for the requested update")
    coef = fit(matrix, target, np.repeat(multipliers, sizes), a.ridge)
    spec.update(labels=keys, threshold=a.threshold, coefficients=(prior + coef).float())
    DraftRanker(spec)
    summary = dict(seeds=count, trials=len(target), source_sizes=sizes, source_weights=multipliers,
                   ridge=a.ridge, threshold=a.threshold, coefficients=len(coef), position_weight=a.position_weight)
    if a.prior_weight is not None:
        summary.update(prior_weight=a.prior_weight, coarse_update=a.coarse_update)
    if a.card_update:
        summary["card_update"] = True
    if a.first_mana_update:
        summary["first_mana_update"] = True
    weights = policy.net.state_dict()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=weights, digest=digest_of(weights, draft=spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="draft_comparison",
                              opponent_view="full", train=summary, draft_comparison=spec))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
