"""Decide whether to spend a response or keep it for a later attack.

Only the best legal response suggested by the battle policy competes with
passing. The features and runtime below have no training dependencies.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .tactics import affordable, hit, life

WIDTH = 70


def threats(player, armor):
    """Estimate a damage budget, without counting mutually unaffordable attacks together."""
    e, m = player["elixir"], player["magic"]
    count = peak = best = 0
    remaining = {(e, m): 0}
    for card in player.get("hand", ()):
        if card.get("card_type") != "thorn" or not affordable(card, e, m):
            continue
        count += 1
        damage = hit(card, armor)
        if not damage:
            continue
        best = max(best, damage)
        peak = max(peak, damage / max(1, card.get("base_hits", 1) + card.get("extra_hits", 0)))
        ce, cm = card.get("cost_e") or 0, card.get("cost_m") or 0
        for (energy, magic), dealt in list(remaining.items()):
            if energy >= ce and magic >= cm:
                key = energy - ce, magic - cm
                remaining[key] = max(remaining.get(key, 0), dealt + damage)
    return count, peak, best, max(remaining.values())


def features(obs, slot, budget):
    me, opp, card = obs["self"], obs["opponent"], obs["pending"]["card"]
    h, f, armor = life(me), life(opp), me["armor"]
    turn, e, m = obs["round"], me["elixir"], me["magic"]
    guard = me["hand"][slot]
    energy, magic = e - (guard.get("cost_e") or 0), m - (guard.get("cost_m") or 0)
    guards = ready = left = 0
    for i, other in enumerate(me["hand"]):
        if i != slot and other.get("card_type") == "guard":
            guards += 1
            ready += affordable(other, e, m)
            left += affordable(other, energy, magic)
    total = hit(card, armor)
    hits = max(1, card.get("base_hits", 1) + card.get("extra_hits", 0))
    first = total / hits
    count, peak, best, burst = budget
    after = h - total
    delta = after - burst
    missing = max(0, opp["max_health"] - opp["health"])
    effects = me.get("effects", {})
    return [
        1, turn / 10, turn <= 2, turn > 10, h / 100, f / 100, min(h, 30) / 30,
        h <= 15, h <= 6, f <= 20, (h - f) / 70, armor / 3, opp["armor"] / 3,
        e / 5, m / 4, energy / 5, magic / 4, len(me["hand"]) / 6, len(opp.get("hand", ())) / 6,
        opp["elixir"] / 6, opp["magic"] / 4, opp["elixir"] < 1, opp["magic"] < 1,
        guards / 2, ready > 0, left > 0, ready > left, ready > 0 and left == 0,
        total / 16, first / 12, hits / 4, hits > 1, total == 0, first <= 3, first >= 10,
        total >= h > 0, total - first >= h > 0, after <= 5, after <= 12,
        min(1, total / max(1, h)), min(1, first / max(1, h)),
        count / 3, peak / 12, best / 16, burst / 28, burst <= 0, best >= h > 0, burst >= h > 0,
        best >= after > 0, peak > first, best > total, peak > first and not left,
        peak >= first + 5 and not ready, delta <= 0, delta <= 0 < delta + first, delta + first <= 0,
        delta / 60, delta <= 8, after <= 0 < after + first,
        len(opp["equipment"]) / 3, len(me["equipment"]) / 3, missing / 40,
        min(missing, card.get("base_heal", 0)) / 10,
        (card.get("cost_e") or 0) / 4, (card.get("cost_m") or 0) / 4,
        card.get("base_poison", 0) / 5, card.get("base_burn", 0) / 5, card.get("base_armor", 0) / 3,
        effects.get("dodge", 0), effects.get("blood_shield", 0) / 8,
    ]


class Responses:
    """Zero is pass, positive indices are learned guards, -1 means no adjustment."""

    def __init__(self, labels):
        guards, incoming = labels
        self.guards = {key: i for i, key in enumerate(guards, 1)}
        self.incoming = {key: WIDTH + i for i, key in enumerate(incoming)}
        if not guards or len(self.guards) != len(guards) or len(self.incoming) != len(incoming):
            raise ValueError("invalid response labels")
        self.width = WIDTH + len(incoming)

    def pack(self, rows, size):
        roles = np.full((len(rows), size), -1, np.int64)
        values = np.zeros((len(rows), size, self.width), np.float32)
        for i, row in enumerate(rows):
            actions, obs = row["legal_actions"], row["observation"]
            if actions[0]["kind"] != "respond":
                continue
            incoming = (obs.get("pending") or {}).get("card") or {}
            if not incoming.get("def_id"):
                continue
            key = self.incoming.get(incoming["def_id"])
            budget = threats(obs["opponent"], obs["self"]["armor"])
            for j, action in enumerate(actions):
                slot = action["payload"].get("hand_slot")
                if slot is None:
                    roles[i, j] = 0
                elif (role := self.guards.get(obs["self"]["hand"][slot].get("def_id"))) is not None:
                    roles[i, j] = role
                    values[i, j, :WIDTH] = features(obs, slot, budget)
                    if key is not None:
                        values[i, j, key] = 1.
        return roles, values


def train(policy, paths, histories, weight, ridge, minimum, device, *, cache=None):
    """Learn signed score differences from spending vs declining at one legal window."""
    import torch

    from .improve import read_trials
    from .positions import snapshot
    from .value import gains

    rows, targets, visible = [], [], []
    x, cards, sources, signs = [], [], [], []
    for index, path in enumerate(paths):
        start = len(rows)
        for r in read_trials([path], policy, rows, one_step=True):
            pair = [r["legal_actions"][r[k]] for k in ("original", "other")]
            slots = [a["payload"].get("hand_slot") for a in pair]
            if any(a["kind"] != "respond" for a in pair) or slots.count(None) != 1:
                raise ValueError("expected response vs pass trials")
            obs = r["observation"]
            slot = slots[1] if slots[0] is None else slots[0]
            # Match traces before filtering blinded decisions out of the fit.
            card = obs["self"]["hand"][slot].get("def_id")
            source = ((obs.get("pending") or {}).get("card") or {}).get("def_id")
            if card and source:
                visible.append(len(rows))
                cards.append(card)
                sources.append(source)
                signs.append(1 if slots[0] is None else -1)
                x.append(features(obs, slot, threats(obs["opponent"], obs["self"]["armor"])))
            rows.append({k: r[k] for k in ("seed", "stage", "control", "treatment")})
            if histories:
                rows[-1]["snapshot"] = snapshot(obs)
        section = rows[start:]
        if not section:
            raise ValueError("empty response trial file")
        if histories:
            targets.append(gains([histories[index]], section, weight, device, cache=cache))
            for r in section:
                del r["snapshot"]
        else:
            targets.append(torch.tensor([r["treatment"] - r["control"] for r in section]))
    names = [key for key, count in Counter(cards).items() if count >= minimum]
    if not names:
        raise ValueError("no visible guard has enough examples")
    labels = [names, list(dict.fromkeys(sources))]
    encoder = Responses(labels)
    common = torch.tensor(x, dtype=torch.float32).clamp_(-3, 3)
    guard = torch.tensor([[c == k for k in names] for c in cards], dtype=torch.float32)
    incoming = torch.nn.functional.one_hot(torch.tensor([encoder.incoming[k] - WIDTH for k in sources])).float()
    interactions = (guard[:, :, None] * common[:, None]).flatten(1)
    matrix = torch.cat([common, guard * 2, incoming * 1.4, interactions], dim=1)
    score = torch.cat(targets)[visible] * torch.tensor(signs)
    gram = matrix.T @ matrix
    gram.diagonal().add_(ridge)
    coef = torch.linalg.solve(gram, matrix.T @ score)
    base, bias, source, extra = coef.split([WIDTH, len(names), incoming.shape[1], len(names) * WIDTH])
    # Collapse all interactions into one small linear model per response.
    scale = base + extra.view(len(names), WIDTH)
    scale[:, 0] += 2 * bias
    weights = torch.cat([scale, (1.4 * source).expand(len(names), -1)], dim=1)
    return labels, weights, dict(trials=len(rows), visible=len(visible), seeds=len({r["seed"] for r in rows}),
                                guards=len(names))


def main():
    import argparse
    import json
    import math
    from pathlib import Path

    from .features import FORMAT
    from .model import device_for, digest_of, load_policy
    from .rank import Ranker
    from .train import save_epoch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--positions", type=Path, nargs="+")
    p.add_argument("--forecast-cache", type=Path, help="reuse held-out position estimates in this directory")
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--position-weight", type=float, default=.65)
    p.add_argument("--ridge", type=float, default=80.)
    p.add_argument("--min-examples", type=int, default=64)
    p.add_argument("--threshold", type=float, default=.009)
    a = p.parse_args()
    if a.forecast_cache and not a.positions:
        p.error("--forecast-cache requires --positions")
    if a.output.exists() or not 0 < a.ridge < math.inf or a.min_examples < 1 or not 0 <= a.threshold < 1:
        p.error("use a new file, positive ridge and sample count, and a threshold in [0,1)")
    if a.positions and (len(a.positions) != len(a.trials) or not 0 < a.position_weight <= 1):
        p.error("provide one trace per trial file and a weight in (0,1]")
    policy = load_policy(a.init)
    if not policy.tactics or policy.opponent_view != "full":
        p.error("expected a full-view tactical checkpoint")
    labels, weights, summary = train(policy, a.trials, a.positions, a.position_weight, a.ridge,
                                     a.min_examples, device_for(a.device), cache=a.forecast_cache)
    response = dict(labels=labels, weights=weights.tolist(), threshold=a.threshold)
    spec = dict(policy.tactics, response=response)
    Ranker(spec)
    params = policy.net.state_dict()
    summary.update(position_weight=a.position_weight if a.positions else 0, ridge=a.ridge,
                   min_examples=a.min_examples, threshold=a.threshold, device=a.device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(a.output, dict(weights=params, digest=digest_of(params, spec), parent=policy.digest,
                              format=FORMAT, fingerprint=policy.fingerprint, epoch=1, objective="response",
                              opponent_view="full", train=summary, tactics=spec))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
