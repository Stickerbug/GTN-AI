"""Compare active plays only after the policy has decided to keep playing."""
from __future__ import annotations

import math
from itertools import islice

import torch
from torch import nn

from . import tactics
from .features import SCORE_TOLERANCE, greedy_index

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
    from .comparison import paired_result
    from .improve import read_trials
    from .model import Policy
    from .positions import snapshot

    model = policy.ranker
    if model is None or policy.opponent_view != "full":
        raise ValueError("sequence training requires a full-view tactical policy")
    # Refresh a single scorer. Its inputs are always relative to the pick
    # made before reordering, even if both tested cards were runners-up.
    base = policy
    if model.sequence is not None:
        spec = {k: v for k, v in policy.tactics.items() if k != "sequence"}
        base = Policy(policy.net, policy.fingerprint, policy.digest, policy.device, policy.opponent_view, spec)
    keys = dict(model.labels)
    rows, states, pairs, changes, gaps, active = [], [], [], [], [], []
    stream = read_trials([path], policy, one_step=True)
    while batch := list(islice(stream, 128)):
        current = policy.predict(batch)
        raw = current if base is policy else base.predict(batch)
        for row, (scores, _), (prior, _) in zip(batch, current, raw, strict=True):
            i, j = row["original"], row["other"]
            if (row["stage"] != "battle" or greedy_index(scores) != i
                    or j not in alternatives(row, scores, i)):
                raise ValueError("expected the current policy and another distinct active play")
            first = greedy_index(prior)
            if i != first and not {i, j} <= {first, *alternatives(row, prior, first)}:
                raise ValueError("comparison is outside the original shortlist")
            sample = paired_result(row)
            if positions:
                sample["snapshot"] = snapshot(row["observation"])
            rows.append(sample)
            menu = tactics.Menu(row["observation"], budget=model.budget)
            picks = (first, i, j)
            features = {k: menu.features(row["legal_actions"][k]) for k in set(picks)}
            trio = [features[k] for k in picks]
            states.append(menu.context)
            pairs.append([keys.setdefault(k, len(keys)) for _, k in trio])
            changes.append([move for move, _ in trio])
            gaps.append([prior[k] - prior[first] for k in (i, j)])
            active.append([i != first, j != first])
    if not rows:
        raise ValueError("empty sequence trials")
    pair = torch.tensor(pairs)
    moves = torch.tensor(changes, dtype=torch.float32)
    delta = moves[:, 1:] - moves[:, :1]
    h = torch.tensor(states, dtype=torch.float32).clamp_(-3, 3)[:, None].expand(-1, 2, -1)
    ids = pair.clamp_max(len(model.labels))
    gain = model.gain(h, delta, ids[:, :1], ids[:, 1:])
    # The base card has score zero, including intercept and context terms.
    terms = factors(delta, gain, torch.tensor(gaps), h) * torch.tensor(active)[..., None]
    x = terms[:, 1] - terms[:, 0]
    bias = x.new_zeros((len(rows), len(keys)))
    ix = torch.arange(len(rows))
    bias[ix, pair[:, 1]] -= CARD_SCALE
    bias[ix, pair[:, 2]] += CARD_SCALE
    return rows, list(keys), torch.cat((x, bias), 1)


def previous(policy, keys):
    head = policy.ranker.sequence
    if head is None:
        raise ValueError("prior weight requires an existing sequence scorer")
    extra = len(keys) - len(policy.ranker.labels)
    return torch.cat((head.weight, nn.functional.pad(head.bias[:-1] / CARD_SCALE, (0, extra))))


def configure(policy, keys, w, threshold):
    from .rank import Ranker, extend_labels
    spec = extend_labels(policy, keys)
    spec["sequence"] = dict(weights=w[:-len(keys)].tolist(), bias=(w[-len(keys):] * CARD_SCALE).tolist(),
                            threshold=threshold)
    Ranker(spec)
    return dict(tactics=spec)


if __name__ == "__main__":
    from .comparison import train
    train(__doc__, "sequence", training, configure, ridge=300., threshold=.02, prior=previous)
