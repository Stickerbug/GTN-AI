"""Compare active plays only after the policy has decided to keep playing."""
from __future__ import annotations

import argparse
import json
import math
from itertools import islice
from pathlib import Path

import torch
from torch import nn

from . import tactics
from .features import FORMAT, SCORE_TOLERANCE, greedy_index

ACTIVE = ("play_card", "use_trigger")
PLAY, TRIGGER = (tactics.ACTIONS.index(k) for k in ACTIVE)
MARGIN = 6.
CARD_SCALE = 1.4


def alternatives(row, scores, chosen):
    """Keep the preferred target and copy of each of the next two distinct cards."""
    if scores is None:
        raise ValueError("sequence trials require policy scores")
    actions, me = row["legal_actions"], row["observation"]["self"]

    def key(i):
        kind, p = actions[i]["kind"], actions[i]["payload"]
        if kind == "play_card":
            return kind, me["hand"][p["hand_slot"]].get("def_id")
        if kind == "use_trigger":
            return kind, me["equipment"][p["equipment_slot"]]["card"].get("def_id")
        return None

    original = key(chosen)
    if original is None:
        return []
    result, seen = [], {original, None}
    rest = list(scores)
    while len(result) < 2 and max(rest) >= scores[chosen] - MARGIN - SCORE_TOLERANCE:
        i = greedy_index(rest)
        rest[i] = -math.inf
        name = key(i)
        if name not in seen:
            seen.add(name)
            result.append(i)
    return result


def factors(delta, gain, gap, context):
    x = delta.clamp(-3, 3)
    h = context.clamp(-2, 2)
    prior = torch.stack((torch.ones_like(gap), gap.clamp(-MARGIN, 0) / 4,
                         gap.clamp(-24, 0) / 12, gain.clamp(-.24, .24) * 9), -1)
    # Trust in the original choice, equipment trigger, target, type, damage, healing and costs.
    terms = torch.cat((prior[..., 1:], x[..., TRIGGER:TRIGGER + 1], x[..., 8:18]), -1)
    cross = (terms[..., None] * h[..., None, :]).flatten(-2)
    return torch.cat((prior, x, h, .52 * cross), -1)


class Sequence(nn.Module):
    def __init__(self, params, labels):
        super().__init__()
        self.threshold = params["threshold"]
        keys = {}
        # Target variants of the same card are one group. Triggering an
        # equipped instance is a different action from playing a hand card.
        family = [keys.setdefault(key[:2], len(keys)) for key in labels]
        w = torch.tensor(params["weights"], dtype=torch.float32)
        b = torch.tensor(params["bias"], dtype=torch.float32)
        size = 4 + tactics.MOVE + tactics.TRADE + 15 * tactics.CONTEXT
        if (w.shape != (size,) or b.shape != (len(labels),) or not 0 < self.threshold < 1
                or not torch.isfinite(w).all() or not torch.isfinite(b).all()):
            raise ValueError("invalid sequence comparison")
        self.register_buffer("weight", w)
        self.register_buffer("bias", nn.functional.pad(b, (0, 1)))
        self.register_buffer("family", torch.tensor([*family, -1]))

    def forward(self, logits, moves, kinds, context, ranker):
        first = ranker._pick(logits)
        lead = logits.gather(1, first)
        families = self.family[kinds]
        live = (moves[..., PLAY] > .5) | (moves[..., TRIGGER] > .5)
        # With an unseen target label, collapsing variants could change who
        # receives a card. Keep the original choice if that can affect the order.
        unknown = live & (families < 0) & (logits >= lead - MARGIN - 2 * SCORE_TOLERANCE)
        other = live & (families != families.gather(1, first))

        def runner(mask):
            x = logits.masked_fill(~mask, -1e9)
            return ranker._pick(x), x.amax(1, keepdim=True) >= lead - MARGIN - SCORE_TOLERANCE

        a, valid_a = runner(other)
        b, valid_b = runner(other & (families != families.gather(1, a)))
        ids = torch.cat((a, b), 1)
        valid = torch.cat((valid_a, valid_b), 1) & live.gather(1, first) & ~unknown.any(1, keepdim=True)

        def take(pos):
            return moves.gather(1, pos[..., None].expand(-1, -1, moves.shape[-1]))

        delta = take(ids) - take(first)
        left, right = kinds.gather(1, first), kinds.gather(1, ids)
        h = context[:, None].expand(-1, 2, -1)
        gain = ranker.gain(h, delta, left, right)
        x = factors(delta, gain, logits.gather(1, ids) - lead, h)
        value = x @ self.weight + self.bias[right] - self.bias[left]
        value = value.masked_fill(~valid, -1e9)
        choice = ranker._pick(value)
        winner = ids.gather(1, choice)
        use = value.gather(1, choice) > self.threshold
        selected = torch.arange(logits.shape[1], device=logits.device) == winner
        return torch.where(use & selected, logits.amax(1, keepdim=True) + 1, logits)


def training(policy, path, *, positions=False):
    """Use only the tested pair. Other offers never inherit the terminal result."""
    from .improve import read_trials
    from .positions import snapshot

    model = policy.ranker
    if model is None or model.sequence is not None or policy.opponent_view != "full":
        raise ValueError("start from a full-view tactical policy before sequence training")
    keys = dict(model.labels)
    rows, states, pairs, changes, gaps = [], [], [], [], []
    stream = read_trials([path], policy, one_step=True)
    while batch := list(islice(stream, 128)):
        for row, (scores, _) in zip(batch, policy.predict(batch), strict=True):
            i, j = row["original"], row["other"]
            if (row["stage"] != "battle" or greedy_index(scores) != i
                    or j not in alternatives(row, scores, i)):
                raise ValueError("expected the current policy and another distinct active play")
            sample = {k: row[k] for k in ("seed", "original", "other", "control", "treatment")}
            if positions:
                sample["snapshot"] = snapshot(row["observation"])
            rows.append(sample)
            menu = tactics.Menu(row["observation"], budget=model.budget)
            a, left = menu.features(row["legal_actions"][i])
            b, right = menu.features(row["legal_actions"][j])
            states.append(menu.context)
            pairs.append([keys.setdefault(k, len(keys)) for k in (left, right)])
            changes.append((a, b))
            gaps.append(scores[j] - scores[i])
    if not rows:
        raise ValueError("empty sequence trials")
    pair = torch.tensor(pairs)
    before, after = torch.tensor(changes, dtype=torch.float32).unbind(1)
    delta = after - before
    h = torch.tensor(states, dtype=torch.float32).clamp_(-3, 3)
    gain = model.gain(h, delta, *pair.clamp_max(len(model.labels)).T)
    x = factors(delta, gain, torch.tensor(gaps), h)
    bias = x.new_zeros((len(rows), len(keys)))
    ix = torch.arange(len(rows))
    bias[ix, pair[:, 0]] -= CARD_SCALE
    bias[ix, pair[:, 1]] += CARD_SCALE
    return rows, list(keys), torch.cat((x, bias), 1)


def fit(policy, keys, x, target, ridge, threshold):
    from .rank import extend_labels
    gram = x.T @ x
    gram.diagonal().add_(ridge)
    w = torch.cholesky_solve((x.T @ target)[:, None], torch.linalg.cholesky(gram)).flatten()
    spec = extend_labels(policy, keys)
    spec["sequence"] = dict(weights=w[:-len(keys)].tolist(), bias=(w[-len(keys):] * CARD_SCALE).tolist(),
                            threshold=threshold)
    return spec


def estimates(path, rows):
    """Verify a transferred forecast against every intervention before fitting."""
    import gzip
    with gzip.open(path, "rt", encoding="utf-8") as f:
        result = []
        for row, values in zip(rows, map(json.loads, f), strict=True):
            if (values[:-1] != [row[k] for k in ("seed", "original", "other", "control", "treatment")]
                    or not -1 <= values[-1] <= 1):
                raise ValueError("mismatched forecast")
            result.append(values[-1])
    return torch.tensor(result, dtype=torch.float32)


def main():
    from .model import device_for, digest_of, load_policy
    from .rank import Ranker
    from .train import save_epoch
    from .value import gains

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path)
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    forecast = p.add_mutually_exclusive_group()
    forecast.add_argument("--positions", type=Path)
    forecast.add_argument("--estimates", type=Path, help="checked out-of-fold differences from another host")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ridge", type=float, default=300.)
    p.add_argument("--threshold", type=float, default=.02)
    p.add_argument("--position-weight", type=float, default=.65)
    a = p.parse_args()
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
    spec = fit(policy, keys, x, target, a.ridge, a.threshold)
    Ranker(spec)
    info = dict(trials=len(rows), seeds=len({r["seed"] for r in rows}), ridge=a.ridge, threshold=a.threshold,
                position_weight=a.position_weight if a.positions or a.estimates else 0)
    weights = policy.net.state_dict()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=weights, digest=digest_of(weights, spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="sequence",
                              opponent_view="full", train=info, tactics=spec))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
