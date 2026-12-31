"""Compare an opponent's equipment targets from matched removals.

Serving uses only the visible menu and a compact table of learned scores.
"""
from __future__ import annotations

import numpy as np

MAX_AGE = 4


def targets(row):
    """Only rank single choices that unambiguously match the complete opposing rack."""
    obs = row["observation"]
    pending = obs.get("pending") or {}
    if (pending.get("choice_type") != "choose_equipment"
            or pending.get("min_count") != 1 or pending.get("max_count") != 1):
        return None
    actions = row["legal_actions"]
    cards = [{k: v for k, v in c.items() if k != "slot"} for c in pending.get("candidates", ())]
    if (len(cards) != len(actions) or len(cards) < 2
            or any(a["kind"] != "select_choice" or a["payload"].get("candidate_slot") != i
                   for i, a in enumerate(actions))):
        return None
    gear = obs["opponent"]["equipment"]
    if (cards != [g["card"] for g in gear] or cards == [g["card"] for g in obs["self"]["equipment"]]
            or any(not c.get("def_id") for c in cards)
            or any(type(g.get("turns_equipped")) is not int or g["turns_equipped"] < 0 for g in gear)):
        return None
    return [(g["card"]["def_id"], min(g["turns_equipped"], MAX_AGE)) for g in gear]


def age(turns):
    # Share the effect of time in play across all equipment, including rare cards.
    return (turns / 3, float(turns == 0), float(turns >= 2))


class Equipment:
    def __init__(self, labels):
        self.labels = {k: i for i, k in enumerate(labels)}
        if not labels or len(labels) != len(self.labels) or not all(isinstance(k, str) and k for k in labels):
            raise ValueError("invalid equipment labels")

    def table(self, weights):
        bias = np.asarray(weights, np.float32)
        n = len(self.labels)
        if bias.shape != (n + len(age(0)),) or not np.isfinite(bias).all():
            raise ValueError("invalid equipment comparison")
        by_age = np.array([age(t) for t in range(MAX_AGE + 1)], np.float32) @ bias[n:]
        return np.concatenate((np.array([-1e9], np.float32), (bias[:n, None] + by_age).ravel()))

    def pack(self, rows, width):
        result = np.zeros((len(rows), width), np.int64)
        for i, row in enumerate(rows):
            if row["legal_actions"][0]["kind"] != "select_choice":
                continue
            choices = targets(row)
            if choices and all(k in self.labels for k, _ in choices):
                result[i, :len(choices)] = [1 + self.labels[k] * (MAX_AGE + 1) + t for k, t in choices]
        return result


def training(policy, path, *, positions=False):
    import torch
    from .comparison import paired_result
    from .improve import read_trials
    from .positions import snapshot

    if policy.ranker is None or policy.opponent_view != "full":
        raise ValueError("equipment training requires a full-view tactical policy")
    rows, pairs = [], []
    known = set(policy.tactics.get("equipment", {}).get("labels", ()))
    for r in read_trials([path], policy, one_step=True):
        pending = r["observation"].get("pending") or {}
        if (r["stage"] != "battle" or pending.get("choice_type") != "choose_equipment"
                or any(r["legal_actions"][r[k]]["kind"] != "select_choice" for k in ("original", "other"))):
            raise ValueError("expected an equipment choice")
        row = paired_result(r)
        if positions:
            row["snapshot"] = snapshot(r["observation"])
        # Retain every position for forecast alignment. Ambiguous targets have zero weight.
        items = targets(r)
        row["weight"] = float(items is not None)
        rows.append(row)
        if items:
            known.update(k for k, _ in items)
            pairs.append((len(rows) - 1, items[r["original"]], items[r["other"]]))
    if not pairs:
        raise ValueError("no comparable opposing equipment")
    labels = sorted(known)
    keys = Equipment(labels).labels
    x = torch.zeros((len(rows), len(keys) + len(age(0))), dtype=torch.float64)
    for i, (a, t), (b, u) in pairs:
        x[i, keys[b]] += 1
        x[i, keys[a]] -= 1
        x[i, len(keys):] = torch.tensor([y - z for y, z in zip(age(u), age(t))], dtype=x.dtype)
    return rows, labels, x


def previous(policy, keys):
    import torch

    prior = policy.tactics.get("equipment")
    if prior is None:
        raise ValueError("prior weight requires an existing equipment comparison")
    labels, w = prior["labels"], prior["weights"]
    bias = dict(zip(labels, w[:len(labels)], strict=True))
    return torch.tensor([bias.get(k, 0.) for k in keys] + w[len(labels):])


def configure(policy, keys, weights, threshold):
    spec = dict(labels=keys, weights=weights.tolist(), threshold=threshold)
    return dict(tactics=dict(policy.tactics, equipment=spec))


if __name__ == "__main__":
    from .comparison import train
    train(__doc__, "equipment", training, configure, ridge=20., threshold=.03, prior=previous)
