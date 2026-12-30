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
    """Compare distinct close actions, optionally testing alternatives beyond the first two."""

    def __init__(self, data):
        super().__init__()
        self.labels = {tuple(key): i for i, key in enumerate(data["labels"])}
        self.margin = data["margin"]
        self.threshold = data["threshold"]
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

    def _compare(self, logits, context, moves, kinds, groups, first, second, close):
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
        merit = merit.masked_fill(~other | (gap > self.wide_margin), -1e9)
        chosen = (slots == merit.argmax(-1, keepdim=True)) & (merit > self.threshold)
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

    def forward(self, logits, context, moves, kinds, groups, *extra):
        args = logits[None], context[None], moves[None], kinds[None], groups[None]
        scores = self._compare(*args, *self.finalists(args[0], args[-1]))
        if self.responses is not None:
            scores = self._respond(scores, extra[0][None], extra[1][None])
        return scores[0]

    def revise(self, rows, logits, groups):
        scores = self._revise(rows, logits, groups)
        if self.responses is not None:
            subset = [i for i, r in enumerate(rows) if r["legal_actions"][0]["kind"] == "respond"]
            if subset:
                roles, values = self.responses.pack([rows[i] for i in subset], scores.shape[1])
                scores[subset] = self._respond(scores[subset], torch.from_numpy(roles), torch.from_numpy(values))
        return scores

    def _revise(self, rows, logits, groups):
        # Pack only the contenders that can affect a decision. Export and
        # training use the same comparison on the resulting tensors.
        width = logits.shape[1]
        ids = torch.tensor([g + [0] * (width - len(g)) for g in groups])
        first, second, close = self.finalists(logits, ids)
        active = close
        if self.wide_margin:
            active = active | ((logits.amax(-1, keepdim=True) - logits <= self.wide_margin)
                               & (ids != ids.gather(1, first)) & (ids != ids.gather(1, second))).any(1, keepdim=True)
        cases = active[:, 0].nonzero().flatten()
        if not len(cases):
            return logits
        z, group = logits[cases], ids[cases]
        first, second, close = first[cases], second[cases], close[cases]
        slots = torch.arange(width)
        needed = (slots == first) | ((slots == second) & close)
        if self.wide_margin:
            needed |= z.amax(-1, keepdim=True) - z <= self.wide_margin
        features, labels, contexts = [], [], []
        for i, flags in zip(cases.tolist(), needed.tolist(), strict=True):
            row = rows[i]
            menu = tactics.Menu(row["observation"])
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
        logits[cases] = self._compare(z, context, moves, kinds, group, first, second, close)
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
    p.add_argument("--wide-margin", type=float, default=0., help="consider other actions within this logit gap")
    p.add_argument("--gap-penalty", type=float, default=0., help="required extra gain per logit of distance")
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
    if a.wide_margin or a.gap_penalty:
        spec.update(wide_margin=a.wide_margin, gap_penalty=a.gap_penalty)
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
