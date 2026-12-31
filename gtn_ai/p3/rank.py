"""Learn a small conditional advantage over alternatives played through by the Rust engine."""
from __future__ import annotations

import argparse
import json
import math
from itertools import groupby
from pathlib import Path

import torch
from torch import nn

from . import comparison, sequence, tactics
from .features import FORMAT, SCORE_TOLERANCE, move_key
from .positions import snapshot


class Ranker(nn.Module):
    """Compare distinct close actions, optionally testing alternatives beyond the first two."""

    def __init__(self, data):
        super().__init__()
        self.labels = {tuple(key): i for i, key in enumerate(data["labels"])}
        self.margin = data["margin"]
        self.threshold = data["threshold"]
        self.budget = data.get("budget")
        if self.budget not in (None, "shared", "thorn"):
            raise ValueError("unknown tactical budget")
        self.wide_margin = data.get("wide_margin", 0.)
        self.gap_penalty = data.get("gap_penalty", 0.)
        if (not 0 <= self.wide_margin < math.inf or not 0 <= self.gap_penalty < math.inf
                or (self.wide_margin and self.wide_margin < self.margin)
                or (self.gap_penalty and not self.wide_margin)):
            raise ValueError("invalid extended comparison")
        shape = [tactics.MOVE + tactics.TRADE, len(self.labels), tactics.MOVE * tactics.CONTEXT]
        w = data["coefficients"]
        if (w.shape != (sum(shape),) or w.dtype != torch.float32 or not torch.isfinite(w).all()
                or not 0 < self.margin < math.inf or not 0 <= self.threshold < 1):
            raise ValueError("invalid tactical comparison")
        scale, ids, cross = w.split(shape)
        self.register_buffer("scale", scale)
        self.register_buffer("identity", nn.functional.pad(ids, (0, 1)))
        self.register_buffer("cross", cross.view(tactics.CONTEXT, tactics.MOVE))

        self.timing = None
        if "timing" in data:
            from .timing import Timing
            self.timing = Timing(data["timing"], len(self.labels))

        self.planning = self.timing.planner.terms if self.timing and self.timing.planner is not None else None
        self.sequence = sequence.Sequence(data["sequence"], self.labels) if "sequence" in data else None
        self.responses = None
        response = data.get("response")
        if response is not None:
            from .guard import Responses
            self.responses = Responses(response["labels"])
            self.reserve = response["threshold"]
            table = torch.tensor(response["weights"], dtype=torch.float32)
            if (not 0 <= self.reserve < 1 or not torch.isfinite(table).all()
                    or table.shape != (len(self.responses.guards), self.responses.width)):
                raise ValueError("invalid response comparison")
            self.register_buffer("response_table", nn.functional.pad(table, (0, 0, 1, 0)))

        self.equipment = None
        if "equipment" in data:
            from .equipment import Equipment
            gear = data["equipment"]
            self.equipment = Equipment(gear["labels"])
            self.equipment_threshold = gear["threshold"]
            if not 0 < self.equipment_threshold < 1:
                raise ValueError("invalid equipment threshold")
            self.register_buffer("equipment_table", torch.from_numpy(self.equipment.table(gear["weights"])))

    @staticmethod
    def _pick(scores):
        top = scores.amax(-1, keepdim=True) - SCORE_TOLERANCE
        return (scores >= top).float().argmax(-1, keepdim=True)

    def finalists(self, logits, groups):
        first = self._pick(logits)
        other = groups != groups.gather(-1, first)
        alternative = logits.masked_fill(~other, -1e9)
        second = self._pick(alternative)
        limit = logits.gather(-1, first) - self.margin - SCORE_TOLERANCE
        close = other.gather(-1, second) & (alternative.amax(-1, keepdim=True) >= limit)
        return first, second, close

    def gain(self, context, delta, left, right):
        delta = delta.clamp(-3, 3)
        gain = delta @ self.scale + self.identity[right] - self.identity[left]
        return gain + ((context @ self.cross) * delta[..., :tactics.MOVE]).sum(-1)

    def _compare(self, logits, context, moves, kinds, groups, first, second, close, plans=None):
        scores = self._order(logits, context, moves, kinds, groups, first, second, close)
        if self.timing is not None:
            scores = self.timing(scores, moves, kinds, context, self, plans)
            if self.timing.handles_sequence:
                return scores
        if self.sequence is not None:
            scores = self.sequence(scores, moves, kinds, context, self)
        return scores

    def _order(self, logits, context, moves, kinds, groups, first, second, close):
        def take(index):
            return (moves.gather(1, index[..., None].expand(-1, -1, moves.shape[-1])),
                    kinds.gather(1, index))

        left, a = take(first)
        right, b = take(second)
        value = self.gain(context[:, None, :], right - left, a, b)
        replace = close & (value > self.threshold)
        slots = torch.arange(logits.shape[1], device=logits.device)
        top = logits.amax(-1, keepdim=True)
        revised = torch.where(replace & (slots == second), top + 1, logits)
        if not self.wide_margin:
            return revised

        # Keep the first two groups out of the second pass, including duplicate
        # slots of either card. More distant moves need a larger predicted gain.
        other = ((groups != groups.gather(1, first)) & (groups != groups.gather(1, second)))
        best, key = take(torch.where(replace, second, first))
        peak = revised.amax(-1, keepdim=True)
        gap = peak - revised
        merit = self.gain(context[:, None, :], moves - best, key, kinds) - self.gap_penalty * gap
        # A different batch shape can shift otherwise identical copies by
        # one float step. Break near-ties in menu order, only among eligible moves.
        eligible = other & (gap <= self.wide_margin) & (merit > self.threshold)
        chosen = eligible & (slots == self._pick(merit.masked_fill(~eligible, -1e9)))
        return torch.where(chosen, peak + 1, revised)

    def _respond(self, scores, roles, features):
        # Only compare the best legal response with passing. Unknown guards,
        # forced actions and small differences leave the current choice intact.
        decline = roles == 0
        play = self._pick(scores.masked_fill(decline, -1e9))
        role = roles.gather(1, play)
        attrs = features.gather(1, play[..., None].expand(-1, -1, features.shape[-1]))
        value = (attrs.clamp(-3, 3) * self.response_table[role.clamp_min(0)]).sum(-1)
        slot = torch.where(value > 0, play, decline.float().argmax(-1, keepdim=True))
        change = decline.any(-1, keepdim=True) & (role > 0) & (value.abs() >= self.reserve)
        change = change & (value != 0) & (slot != self._pick(scores))
        selected = torch.arange(scores.shape[1], device=scores.device) == slot
        return torch.where(change & selected, scores.amax(-1, keepdim=True) + 1, scores)

    def _target(self, scores, slots):
        values = self.equipment_table[slots]
        target = self._pick(values)
        delta = values.gather(1, target) - values.gather(1, self._pick(scores))
        selected = torch.arange(scores.shape[1], device=scores.device) == target
        use = (delta > self.equipment_threshold) & selected
        return torch.where(use, scores.amax(1, keepdim=True) + 1, scores)

    def forward(self, logits, context, moves, kinds, groups, *extra):
        args = logits[None], context[None], moves[None], kinds[None], groups[None]
        if self.planning is not None:
            *extra, plans = extra
        else:
            plans = None
        scores = self._compare(*args, *self.finalists(args[0], args[-1]), plans)
        if self.responses is not None:
            scores = self._respond(scores, extra[0][None], extra[1][None])
        if self.equipment is not None:
            scores = self._target(scores, extra[-1][None])
        return scores[0]

    def revise(self, rows, logits, groups):
        scores = self._revise(rows, logits, groups)
        if self.responses is not None:
            subset = [i for i, r in enumerate(rows) if r["legal_actions"][0]["kind"] == "respond"]
            if subset:
                roles, values = self.responses.pack([rows[i] for i in subset], scores.shape[1])
                scores[subset] = self._respond(scores[subset], torch.from_numpy(roles), torch.from_numpy(values))
        if self.equipment is not None:
            subset = [i for i, r in enumerate(rows) if r["legal_actions"][0]["kind"] == "select_choice"]
            if subset:
                slots = self.equipment.pack([rows[i] for i in subset], scores.shape[1])
                scores[subset] = self._target(scores[subset], torch.from_numpy(slots))
        return scores

    def _revise(self, rows, logits, groups):
        # Pack only the contenders that can affect a decision. Export and
        # training use the same comparison on the resulting tensors.
        width = logits.shape[1]
        ids = torch.tensor([g + [0] * (width - len(g)) for g in groups])
        first, second, close = self.finalists(logits, ids)
        active = close
        if self.timing is not None:
            stops = torch.tensor([next((i for i, a in enumerate(r["legal_actions"])
                                       if a["kind"] == "end_turn"), -1)
                                  if len(r["legal_actions"]) > 1 else -1 for r in rows])[:, None]
            active = active | (stops >= 0)
        if self.wide_margin:
            active = active | ((logits.amax(-1, keepdim=True) - logits <= self.wide_margin)
                               & (ids != ids.gather(1, first)) & (ids != ids.gather(1, second))).any(1, keepdim=True)
        if self.sequence is not None:
            sequence_menus = torch.tensor([sum(a["kind"] in sequence.ACTIVE for a in r["legal_actions"]) > 1
                                           for r in rows])[:, None]
            active = active | sequence_menus
        cases = active[:, 0].nonzero().flatten()
        if not len(cases):
            return logits
        z, group = logits[cases], ids[cases]
        first, second, close = first[cases], second[cases], close[cases]
        slots = torch.arange(width)
        needed = (slots == first) | ((slots == second) & close)
        if self.wide_margin:
            needed |= z.amax(-1, keepdim=True) - z <= self.wide_margin
        if self.timing is not None:
            # Even when no runner-up was close, include ending and its best alternative.
            stop = stops[cases]
            needed |= (slots == stop) | ((first == stop) & (slots == second))
        if self.sequence is not None:
            near = z.amax(1, keepdim=True) - z <= sequence.MARGIN + 2 * SCORE_TOLERANCE
            needed |= sequence_menus[cases] & near
        features, labels, contexts = [], [], []
        for i, flags in zip(cases.tolist(), needed.tolist(), strict=True):
            row = rows[i]
            menu = tactics.Menu(row["observation"], budget=self.budget)
            contexts.append(menu.context)
            for j, use in enumerate(flags):
                if use:
                    move, key = menu.features(row["legal_actions"][j])
                    features.append(move)
                    labels.append(self.labels.get(key, len(self.labels)))
        moves = logits.new_zeros((*z.shape, tactics.MOVE + tactics.TRADE))
        kinds = torch.zeros_like(group)
        moves[needed] = torch.tensor(features, dtype=logits.dtype)
        kinds[needed] = torch.tensor(labels)
        context = torch.tensor(contexts, dtype=logits.dtype).clamp_(-3, 3)
        plans = [rows[i] for i in cases.tolist()] if self.planning is not None else None
        logits[cases] = self._compare(z, context, moves, kinds, group, first, second, close, plans)
        return logits


def extend_labels(policy, labels):
    """Add unseen tactical keys without giving them a prior advantage."""
    prior = policy.ranker
    n = len(prior.labels)
    if labels[:n] != list(prior.labels):
        raise ValueError("tactical key order changed")
    extra = len(labels) - n
    ids = nn.functional.pad(prior.identity[:-1], (0, extra))
    spec = dict(policy.tactics, labels=labels, coefficients=torch.cat((prior.scale, ids, prior.cross.flatten())))
    if extra and "timing" in spec:
        timing = spec["timing"]
        spec["timing"] = dict(timing, bias=timing["bias"] + [0.] * extra)
    return spec


def examples(paths, policy, positions, *, refine=False, budget=None):
    from .improve import read_trials

    ids = dict(policy.ranker.labels) if refine else {}
    rows, moves, states, choices = [], [], [], []
    for i, path in enumerate(paths):
        for r in read_trials([path], policy, rows, one_step=True):
            if r["stage"] != "battle":
                raise ValueError("expected paired battle choices")
            row = dict(comparison.paired_result(r), stage=r["stage"], source=i)
            if positions:
                row["snapshot"] = snapshot(r["observation"])
            rows.append(row)
            x, y = r["original"], r["other"]
            pair = r["legal_actions"][x], r["legal_actions"][y]
            # Keep the complete game for the value teacher. Refit active moves
            # only, leaving response-specific supervision to the guard trainer.
            if refine and (any(a["kind"] == "respond" for a in pair) or move_key(r, x) == move_key(r, y)):
                continue
            row["used"] = True
            menu = tactics.Menu(r["observation"], budget=budget)
            (a, left), (b, right) = map(menu.features, pair)
            moves.append([v - u for u, v in zip(a, b, strict=True)])
            states.append(menu.context)
            choices.append([ids.setdefault(k, len(ids)) for k in (left, right)])
    if not choices:
        raise ValueError("no eligible paired decisions")
    x = torch.tensor(moves, dtype=torch.float32).clamp_(-3, 3)
    state = torch.tensor(states, dtype=torch.float32).clamp_(-3, 3)
    cross = (state[:, :, None] * x[:, None, :tactics.MOVE]).flatten(1)
    hot = nn.functional.one_hot(torch.tensor(choices), len(ids))
    return rows, list(ids), torch.cat((x, (hot[:, 1] - hot[:, 0]).float(), cross), 1)


def fit(rows, matrix, paths, weight, ridge, device, *, prior=None, strength=None, cache=None,
        continuation_weight=0.):
    if paths:
        from .value import gains
        if prior is None:
            score = gains(paths, rows, weight, device, cache=cache)
        else:
            # Each rollout source can have a different policy and opponent.
            # Fit its own cross-fitted teacher, bounding peak memory as well.
            score = torch.cat([gains([paths[i]], list(group), weight, device, cache=cache)
                               for i, group in groupby(rows, key=lambda r: r["source"])])
    else:
        score = torch.tensor([r["treatment"] - r["control"] for r in rows])
    score = comparison.blend(rows, score, continuation_weight)
    if prior is not None:
        score = score[torch.tensor([r.get("used", False) for r in rows])]
        # Existing label IDs are a prefix. New kinds start with zero bias.
        size = matrix.shape[1] - prior.scale.numel() - prior.cross.numel()
        ids = nn.functional.pad(prior.identity[:-1], (0, size - len(prior.labels)))
        warm = torch.cat((prior.scale, ids, prior.cross.flatten()))
        score = score - strength * (matrix @ warm)
    gram = matrix.T @ matrix
    gram.diagonal().add_(ridge)
    delta = torch.linalg.solve(gram, matrix.T @ score)
    return delta if prior is None else warm * strength + delta


def main(argv=None):
    from .model import device_for, digest_of, load_policy
    from .train import save_epoch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--positions", type=Path, nargs="+")
    p.add_argument("--forecast-cache", type=Path, help="reuse held-out position estimates in this directory")
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--position-weight", type=float, default=.65)
    p.add_argument("--ridge", type=float, default=120.)
    p.add_argument("--continuation-weight", type=float, default=0.,
                   help="weight of the paired score gain against the second opponent")
    p.add_argument("--prior-weight", type=float,
                   help="refit active choices around this fraction of an existing tactical comparison")
    p.add_argument("--budget", choices=("shared", "thorn"),
                   help="limit hand totals by shared E and M, optionally count only Thorn damage")
    p.add_argument("--margin", type=float, help="maximum policy logit gap")
    p.add_argument("--threshold", type=float, help="minimum predicted score gain")
    p.add_argument("--wide-margin", type=float, help="consider other actions within this logit gap")
    p.add_argument("--gap-penalty", type=float, help="required extra gain per logit of distance")
    a = p.parse_args(argv)
    if not 0 <= a.continuation_weight <= 1:
        p.error("--continuation-weight must be in [0,1]")
    if a.forecast_cache and not a.positions:
        p.error("--forecast-cache requires --positions")
    if a.output.exists() or not 0 < a.ridge < math.inf or not 0 < a.position_weight <= 1:
        p.error("use a new output path, positive ridge and a weight in (0,1]")
    refine = a.prior_weight is not None
    if refine and not 0 <= a.prior_weight <= 1:
        p.error("--prior-weight must be in [0,1]")
    policy = load_policy(a.init, trainable=not refine)
    if refine and policy.ranker is None:
        p.error("--prior-weight requires a trained tactical comparison")
    if refine and policy.ranker.timing is not None:
        p.error("refine the tactical ranking before fitting end-turn timing")
    defaults = dict(margin=3.2, threshold=.01, wide_margin=0., gap_penalty=0.)
    for k, value in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, getattr(policy.ranker, k, value))
    if not 0 < a.margin < math.inf or not 0 <= a.threshold < 1:
        p.error("use a positive margin and a threshold in [0,1)")
    if a.positions and len(a.positions) != len(a.trials):
        p.error("supply one position trace per trial file")
    if policy.opponent_view != "full":
        p.error("this comparison requires a full-view battle policy")
    budget = a.budget or getattr(policy.ranker, "budget", None)
    rows, labels, x = examples(a.trials, policy, a.positions, refine=refine, budget=budget)
    coefficients = fit(rows, x, a.positions, a.position_weight, a.ridge, device_for(a.device),
                       prior=policy.ranker, strength=a.prior_weight, cache=a.forecast_cache,
                       continuation_weight=a.continuation_weight)
    spec = dict(labels=labels, coefficients=coefficients, margin=a.margin, threshold=a.threshold)
    if budget:
        spec["budget"] = budget
    if a.wide_margin or a.gap_penalty:
        spec.update(wide_margin=a.wide_margin, gap_penalty=a.gap_penalty)
    if refine and "response" in policy.tactics:
        spec["response"] = policy.tactics["response"]
    Ranker(spec)
    weights = policy.net.state_dict()
    summary = dict(trials=len(rows), seeds=len({r["seed"] for r in rows}), coefficients=len(coefficients),
                   ridge=a.ridge, position_weight=a.position_weight if a.positions else 0, device=a.device)
    if budget:
        summary["budget"] = budget
    if a.continuation_weight:
        summary["continuation_weight"] = a.continuation_weight
    if refine:
        summary.update(prior_weight=a.prior_weight, active_pairs=len(x))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=weights, digest=digest_of(weights, spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="tactics",
                              opponent_view="full", train=summary, tactics=spec))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
