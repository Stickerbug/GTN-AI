"""Choose cards to exchange using single-card interventions from the same deal."""
from __future__ import annotations

from copy import copy
from itertools import groupby, islice

import torch
from torch import nn

from . import comparison, mulligan
from .features import greedy_index
from .mulligan import FACE, SETUP
from .rank import Ranker

# Multiply the change in each card attribute by a small set of opening conditions.
INTERACTIONS = (1, 2, 3, 4, 7, 8, 9, 11, 15, 16, -10, -9, -8, -6, -5, -2, -1)
TERMS = 5 + FACE + 6 + 11 + FACE + SETUP + 2 * FACE + 11 + FACE * len(INTERACTIONS)


def factors(scores, offers, cards, setup):
    """One row per slot, oriented as exchange minus keep, regardless of the prior."""
    original = Ranker._pick(scores)
    discarded = offers[original].squeeze(0)
    flip = (offers - discarded).abs()
    neighbor = flip * (flip.sum(-1, keepdim=True) == 1).float()
    sign = 1 - 2 * discarded
    gap = ((scores - scores[original])[:, None] * neighbor).sum(0) * sign
    hand = cards[:-1, :FACE]
    draw = cards[-1, :FACE].expand_as(hand)
    keep = 1 - discarded
    left = keep.sum() - keep
    extra = discarded.sum() - discarded
    held = hand * keep[:, None]
    # The rest of the starting hand consists of the kept cards other than
    # this slot, plus one expected draw for every other exchanged card.
    other = held.sum(0) - held + extra[:, None] * draw
    kinds = cards[:-1, FACE + 1]
    copies = (kinds[:, None] == kinds).float() @ keep - keep
    budget = setup[-2] - 4 * other[:, 4]
    ready = (4 * hand[:, 4] <= budget + 1e-5) & (3 * (hand[:, 5] + other[:, 5]) <= setup[-1] + 1e-5)
    common = torch.stack((torch.ones_like(left), left / 4, extra / 3, copies, cards[:-1, FACE], ready.float(),
                          (budget / 5).clamp(-1, 1), (other[:, 10] + hand[:, 10]) / 3,
                          (other[:, 10] + draw[:, 10]) / 3, (other[:, -1] > 0).float(),
                          (other[:, -3] > 0).float()), -1)
    context = torch.cat((setup[:SETUP].expand(hand.shape[0], -1), other / 3, draw, common), -1)
    prior = torch.stack((gap / 6, (.5 * gap).clamp(-1, 1), gap.sign(), sign, extra / 3), -1)
    delta = hand - draw
    cross = (delta[:, :, None] * context[:, INTERACTIONS][:, None, :]).flatten(1)
    identity = cards[:-1, FACE + 2:] - cards[-1, FACE + 2:]
    x = torch.cat((prior, delta, context[:, :6], common, hand, context, .42 * cross, identity), -1)
    return x, sign, neighbor, flip


def tensors(row, labels):
    return tuple(torch.from_numpy(x) for x in mulligan.inputs(row, labels).values())


class Exchange(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.labels = {key: i for i, key in enumerate(spec["labels"])}
        self.threshold = spec["threshold"]
        w = torch.tensor(spec["weights"], dtype=torch.float32)
        if (len(self.labels) != len(spec["labels"]) or w.shape != (TERMS + len(self.labels),)
                or not torch.isfinite(w).all() or not 0 < self.threshold < 1):
            raise ValueError("invalid opening-hand comparison")
        self.register_buffer("weight", w)

    def forward(self, scores, offers, cards, setup):
        return self.adjust(scores, *factors(scores, offers, cards, setup))

    def adjust(self, scores, x, sign, neighbor, flip):
        switch = (sign * (x @ self.weight) > self.threshold) & (neighbor.sum(0) == 1)
        # Only accept a legal set. An incomplete menu cannot invent new combinations.
        match = ((flip > 0) == switch).all(-1) & switch.any()
        return torch.where(match, scores.max() + 1, scores)

    def revise(self, rows, logits):
        # Vectorize hands with matching offer count and hand size. Small
        # groups cost less to score individually. No padded swaps are legal.
        by_shape = {}
        for i, row in enumerate(rows):
            actions = row["legal_actions"]
            if actions[0]["kind"] == "mulligan_submit":
                args = tensors(row, self.labels)
                by_shape.setdefault(args[0].shape, []).append((i, args))
        for (width, _), entries in by_shape.items():
            if len(entries) < 4:
                for i, args in entries:
                    scores = logits[i, :width]
                    scores.copy_(self(scores, *args))
                continue
            ids, arrays = zip(*entries)
            ids = list(ids)
            values = (torch.stack(columns) for columns in zip(*arrays, strict=True))
            logits[ids, :width] = torch.vmap(self)(logits[ids, :width], *values)
        return logits


def training(policy, path, *, positions=False):
    """Weight sampled slots by the inverse probability of their inclusion."""
    from .improve import read_trials
    from .positions import snapshot

    if policy.composer is None:
        raise ValueError("start from an opening policy with draft comparisons")
    # A refresh is trained on the deployed choices, but the replacement
    # sees the raw policy at inference. Never use a forced logit as a prior.
    current = policy.composer.exchange
    labels = current.labels.copy() if current is not None else {}
    policy = copy(policy)
    policy.composer = None
    stream = read_trials([path], policy, one_step=True)
    deals = (list(g) for _, g in groupby(stream, key=lambda r: r["seed"]))
    rows, features = [], []
    while batch := list(islice(deals, 96)):
        scores = policy.predict([g[0] for g in batch])
        for samples, (logits, _) in zip(batch, scores, strict=True):
            row = samples[0]
            if row["stage"] != "mulligan":
                raise ValueError("expected single-card exchanges")
            me = row["observation"]["self"]
            for c in [*me["hand"], *(d["card"] for d in me.get("deck", ()))]:
                labels.setdefault(c["def_id"], len(labels))
            raw = torch.tensor(logits)
            offers, cards, setup = tensors(row, labels)
            x, sign, neighbor, flip = factors(raw, offers, cards, setup)
            if current is not None:
                # Newly observed identities extend only the trailing columns.
                prior_x = x[:, :current.weight.numel()]
                logits = current.adjust(raw, prior_x, sign, neighbor, flip).tolist()
            original = greedy_index(logits)
            offered = mulligan.neighbors(row, original)
            choices = [r["other"] for r in samples]
            if (not set(choices) <= set(offered) or len(set(choices)) != len(choices)
                    or any(r["original"] != original or r["legal_actions"] != row["legal_actions"]
                           or r["observation"] != row["observation"] for r in samples)):
                raise ValueError("non-adjacent or mismatched opening comparison")
            # Orient the raw-context estimate by the slot actually flipped
            # from the current hand, including moves undoing an earlier swap.
            features.append((offers[choices] - offers[original]) @ x)
            for r in samples:
                record = comparison.paired_result(r)
                record["weight"] = len(offered) / len(samples)
                if positions:
                    record["snapshot"] = snapshot(row["observation"], mulligan=True)
                rows.append(record)
    if not rows:
        raise ValueError("empty exchange trials")
    # Labels are appended in first-seen order. Extend early rows once at
    # the end instead of decoding the full training archive twice.
    width = TERMS + len(labels)
    matrix = torch.cat([x if x.size(1) == width else nn.functional.pad(x, (0, width - x.size(1)))
                        for x in features])
    return rows, list(labels), matrix


def prior(policy, keys):
    exchange = policy.composer.exchange
    if exchange is None or keys[:len(exchange.labels)] != list(exchange.labels):
        raise ValueError("a prior requires the current exchange policy and matching labels")
    return nn.functional.pad(exchange.weight.double(), (0, len(keys) - len(exchange.labels)))


def configure(policy, keys, weights, threshold):
    from .draft_rank import DraftRanker

    data = dict(labels=keys, weights=weights.tolist(), threshold=threshold)
    spec = dict(policy.draft, exchange=data)
    DraftRanker(spec)
    return dict(draft_comparison=spec)


if __name__ == "__main__":
    comparison.train(__doc__, "exchange", training, configure, ridge=350., threshold=.012, prior=prior)
