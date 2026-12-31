"""Conditional value of one more play versus ending the turn now."""
from __future__ import annotations

import argparse
import json
import math
from itertools import groupby, islice
from pathlib import Path

import torch
from torch import nn

from . import tactics
from .features import FORMAT, greedy_index

PLAY, STOP, TRIGGER = (tactics.ACTIONS.index(k) for k in ("play_card", "end_turn", "use_trigger"))
OFFSET = 1 + tactics.CONTEXT + tactics.MOVE + tactics.TRADE
CARD_SCALE = 1.32


def factors(gain, gap, playing, context, delta):
    """Bound the policy's confidence before combining it with the current position."""
    trust = torch.stack((gain.clamp(-.25, .25) * 9, gap.clamp(-5, 5) / 4,
                         gap.clamp(-20, 20) / 9, playing.float() - .5), -1)
    # Action, target, type, base hit, heal and both costs from tactics.Menu.
    play = torch.cat((delta[..., PLAY:PLAY + 1], delta[..., TRIGGER:TRIGGER + 1], delta[..., 8:18]), -1)
    terms = torch.cat((trust, play), -1)
    cross = (terms[..., :, None] * context[..., None, :].clamp(-1.5, 1.5)).flatten(-2)
    return torch.cat((torch.ones_like(gap[..., None]), context, delta, trust, .6 * cross), -1)


class Timing(nn.Module):
    def __init__(self, params, labels):
        super().__init__()
        self.threshold = params["threshold"]
        width = OFFSET + 4 + 16 * tactics.CONTEXT
        weight = torch.tensor(params["weights"], dtype=torch.float32)
        bias = torch.tensor(params["bias"], dtype=torch.float32)
        if (weight.shape != (width,) or bias.shape != (labels,) or not 0 < self.threshold < 1
                or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
            raise ValueError("invalid end-turn comparison")
        self.register_buffer("weight", weight)
        self.register_buffer("bias", nn.functional.pad(bias, (0, 1)))

        self.keep_play = False
        self.planner = None
        if "planner" in params:
            from .turn_plan import TurnPlan
            self.planner = TurnPlan(params["planner"], labels)

    @property
    def handles_sequence(self):
        return self.planner is not None or self.keep_play

    def forward(self, logits, moves, kinds, context, ranker, plans=None):
        end = moves[..., STOP] > .5
        stop = end.float().argmax(1, keepdim=True)
        move = ranker._pick(logits.masked_fill(end, -1e9))
        current = ranker._pick(logits)

        def take(pos):
            return moves.gather(1, pos[..., None].expand(-1, -1, moves.shape[-1]))

        raw_delta = take(move) - take(stop)
        delta = raw_delta.clamp(-3, 3)
        ids = kinds.gather(1, move)
        base = ranker.gain(context[:, None], delta, kinds.gather(1, stop), ids)
        gap = logits.gather(1, move) - logits.gather(1, stop)
        x = factors(base, gap, current == move, context[:, None], delta)
        score = x @ self.weight + self.bias[ids]
        candidate = torch.where(score > 0, move, stop)
        active = (delta[..., PLAY] > .5) | (delta[..., TRIGGER] > .5)
        eligible = active & end.any(-1, keepdim=True)
        change = eligible & (score.abs() > self.threshold) & (candidate != current)
        slots = torch.arange(logits.shape[1], device=logits.device)
        selected = slots == candidate
        prior = torch.where(change & selected, logits.amax(-1, keepdim=True) + 1, logits)
        if not self.handles_sequence:
            return prior

        # If the prior would stop, its second score may refer to a card
        # that the play-order model would replace. Run that model once.
        force = eligible & (current == stop) & (slots == move)
        live = torch.where(force, logits.amax(1, keepdim=True) + 1, logits)
        if ranker.sequence is not None:
            live = ranker.sequence(live, moves, kinds, context, ranker)
        play = ~eligible | (ranker._pick(prior) != stop)
        scores = torch.where(play, live, prior)
        if self.planner is not None:
            chosen = ranker._pick(live)
            gain = self.planner(score, gap, current == move, play, chosen != move,
                                context, raw_delta[:, 0], ids, plans, chosen, eligible)
            switch = eligible & (gain.abs() > self.planner.threshold) & ((gain > 0) != play)
            selected = slots == torch.where(play, stop, chosen)
            scores = torch.where(switch & selected, scores.amax(1, keepdim=True) + 1, scores)
        # Keep the actual active choice immediately below end-turn in
        # paired trials. This needs no extra network call per decision.
        if self.keep_play:
            stopped = eligible & (ranker._pick(scores) == stop)
            runner = torch.where(end, live.amax(1, keepdim=True) + 1, live)
            scores = torch.where(stopped, runner, scores)
        return scores


def examples(paths, policy, *, positions=False):
    """Convert paired interventions to a common play-minus-stop direction."""
    from .improve import read_trials
    from .positions import snapshot

    ranker = policy.ranker
    if ranker is None or ranker.timing is not None or ranker.sequence is not None or policy.opponent_view != "full":
        raise ValueError("start from a full-view tactical policy without a timing model")

    rows, states, moves, pairs, gaps, playing = [], [], [], [], [], []
    keys = {}
    for source, path in enumerate(paths):
        start = len(rows)
        trials = read_trials([path], policy, rows, one_step=True)
        while batch := list(islice(trials, 112)):
            for r, (logits, _) in zip(batch, policy.predict(batch), strict=True):
                actions = r["legal_actions"]
                pick, other = r["original"], r["other"]
                stop, go = (pick, other) if actions[pick]["kind"] == "end_turn" else (other, pick)
                if (r["stage"] != "battle" or actions[stop]["kind"] != "end_turn"
                        or actions[go]["kind"] not in ("play_card", "use_trigger")
                        or pick != greedy_index(logits)):
                    raise ValueError("expected a paired end-turn trial from the initial policy")
                gaps.append(logits[go] - logits[stop])
                logits[stop] = -math.inf
                if greedy_index(logits) != go:
                    raise ValueError("trial must compare the policy's highest-ranked active move")
                playing.append(go == pick)
                row = {k: r[k] for k in ("stage", "seed", "control", "treatment")}
                row["source"] = source
                if positions:
                    row["snapshot"] = snapshot(r["observation"])
                rows.append(row)
                menu = tactics.Menu(r["observation"], budget=ranker.budget)
                left, a = menu.features(actions[stop])
                right, b = menu.features(actions[go])
                states.append(menu.context)
                moves.append([v - u for u, v in zip(left, right, strict=True)])
                pairs.append([keys.setdefault(k, len(keys)) for k in (a, b)])
        if len(rows) == start:
            raise ValueError("empty end-turn source")

    if not rows:
        raise ValueError("no end-turn pairs")
    context = torch.tensor(states, dtype=torch.float32).clamp_(-3, 3)
    delta = torch.tensor(moves, dtype=torch.float32).clamp_(-3, 3)
    pair = torch.tensor(pairs)
    ids = torch.tensor([ranker.labels.get(k, len(ranker.labels)) for k in keys])[pair]
    base = ranker.gain(context, delta, ids[:, 0], ids[:, 1])
    direction = torch.tensor(playing, dtype=torch.float32)
    x = factors(base, torch.tensor(gaps), direction, context, delta)
    hot = nn.functional.one_hot(pair[:, 1], len(keys)).float() * CARD_SCALE
    matrix = torch.cat((x[:, :OFFSET], hot, x[:, OFFSET:]), 1)
    return rows, list(keys), matrix, 1 - 2 * direction


def fit(policy, keys, matrix, target, ridge, threshold, *, sources=None):
    """Leave the prior and response choices intact, including unseen card labels."""
    if not sources or all(n == count for n, count in sources):
        gram, rhs = matrix.T @ matrix, matrix.T @ target
    else:
        # Mix mean losses, so collecting more trials for one opponent
        # reduces noise without changing that opponent's training weight.
        sizes, counts = zip(*sources)
        gram = matrix.new_zeros(matrix.size(1), matrix.size(1))
        rhs = target.new_zeros(matrix.size(1))
        for x, y, count in zip(matrix.split(sizes), target.split(sizes), counts, strict=True):
            gram.add_((x.T @ x) / len(x), alpha=count)
            rhs.add_((x.T @ y) / len(y), alpha=count)
    gram.diagonal().add_(ridge)
    w = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(gram)).flatten()
    left, offsets, right = w.split((OFFSET, len(keys), len(w) - OFFSET - len(keys)))
    labels = dict(policy.ranker.labels)
    ids = [labels.setdefault(key, len(labels)) for key in keys]
    bias = torch.zeros(len(labels))
    bias[ids] = offsets * CARD_SCALE
    from .rank import extend_labels
    timing = dict(weights=torch.cat((left, right)).tolist(), bias=bias.tolist(), threshold=threshold)
    return dict(extend_labels(policy, list(labels)), timing=timing)


def main(argv=None):
    from .model import device_for, digest_of, load_policy
    from .rank import Ranker
    from .train import save_epoch
    from .value import gains

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--positions", type=Path, nargs="+")
    p.add_argument("--forecast-cache", type=Path)
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--position-weight", type=float, default=.65)
    p.add_argument("--source-counts", nargs="+", type=int,
                   help="effective number of comparisons per file, in trial order (default: actual counts)")
    p.add_argument("--ridge", type=float, default=32.)
    p.add_argument("--threshold", type=float, default=.05)
    a = p.parse_args(argv)
    if a.output.exists() or not 0 < a.ridge < math.inf or not 0 < a.threshold < 1:
        p.error("use a new output, positive ridge and a threshold in (0,1)")
    if a.forecast_cache and not a.positions:
        p.error("--forecast-cache requires --positions")
    if a.source_counts and (len(a.source_counts) != len(a.trials) or min(a.source_counts) < 1):
        p.error("supply one positive effective count per trial file")
    if a.positions and (len(a.positions) != len(a.trials) or not 0 < a.position_weight <= 1):
        p.error("supply one position trace per trial file and a weight in (0,1]")

    policy = load_policy(a.init)
    rows, keys, x, sign = examples(a.trials, policy, positions=bool(a.positions))
    target = torch.tensor([r["treatment"] - r["control"] for r in rows], dtype=torch.float32) * sign
    if a.positions:
        device = device_for(a.device)
        forecasts = torch.cat([gains([a.positions[i]], list(group), 1., device, cache=a.forecast_cache)
                               for i, group in groupby(rows, key=lambda r: r["source"])])
        target = torch.lerp(target, forecasts * sign, a.position_weight)
    sources = None
    if a.source_counts:
        sizes = [sum(1 for _ in group) for _, group in groupby(rows, key=lambda r: r["source"])]
        sources = list(zip(sizes, a.source_counts, strict=True))
    spec = fit(policy, keys, x, target, a.ridge, a.threshold, sources=sources)
    Ranker(spec)
    summary = dict(trials=len(rows), seeds=len({r["seed"] for r in rows}), coefficients=x.shape[1],
                   ridge=a.ridge, threshold=a.threshold, position_weight=a.position_weight if a.positions else 0,
                   device=a.device if a.positions else "cpu")
    if sources:
        summary.update(source_sizes=sizes, source_counts=a.source_counts)
    weights = policy.net.state_dict()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=weights, digest=digest_of(weights, spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="timing",
                              opponent_view="full", train=summary, tactics=spec))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
