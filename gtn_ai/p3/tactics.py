"""Current-position features for resolving close battle decisions.

These are estimates of available options, not a second combat simulator.
The original policy still determines which actions enter the comparison.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

ACTIONS = ("play_card", "respond", "end_turn", "use_trigger", "select_choice", "resolve_choice")
TYPES = ("thorn", "guard", "bloom", "root")
CONTEXT, MOVE, TRADE = 46, 21, 54


def life(player):
    return player["health"] + player.get("effects", {}).get("blood_shield", 0)


def hit(card, armor=0):
    damage = card.get("base_damage", 0) + card.get("bonus_damage", 0) + card.get("power", 0)
    hits = card.get("base_hits", 1) + card.get("extra_hits", 0)
    return max(0, damage - armor) * max(1, hits)


def affordable(card, energy, magic):
    return (card.get("cost_e") or 0) <= energy and (card.get("cost_m") or 0) <= magic


class Potential(NamedTuple):
    total: int
    available: int
    best: int
    healing: int
    guards: int
    ready: int
    thorns: int
    count: int


def potential(player, target, energy, magic, exclude=None):
    total = guards = ready = thorns = healing = 0
    attacks = []
    for i, card in enumerate(player.get("hand", ())):
        if i == exclude:
            continue
        can = affordable(card, energy, magic)
        if card.get("card_type") == "guard":
            guards += 1
            ready += can
            continue
        thorns += card.get("card_type") == "thorn"
        damage = hit(card, target["armor"])
        total += damage
        if can:
            attacks.append(damage)
            healing += card.get("base_heal", 0)
    return Potential(total, sum(attacks), max(attacks, default=0), healing, guards, ready, thorns, len(attacks))


def context(player, target, hand):
    h, e, m, n = life(player), player["elixir"], player["magic"], player["hand_count"] or 0
    t = life(target)
    return [h / 100 - .5, h <= 30, h <= 15, e / 6 - .5, m / 5, e >= 5, e < 2, n / 7 - .5,
            n >= player["hand_limit"], player["armor"] / 4, len(player["equipment"]) / 4,
            hand.total / 60, hand.available / 30, hand.healing / 20, hand.guards / 3, hand.ready > 0,
            hand.ready >= 2, hand.best >= t, hand.available >= t, hand.total >= t, hand.count / 4]


class Menu:
    """Compute common information once. No card-specific weights or future draws."""

    def __init__(self, obs):
        self.obs = obs
        me, opp = self.me, self.opp = obs["self"], obs["opponent"]
        self.hand = potential(me, opp, me["elixir"], me["magic"])
        self.threat = potential(opp, me, opp["elixir"], opp["magic"])
        pending = (obs.get("pending") or {}).get("card") or {}
        self.incoming = hit(pending, me["armor"])
        self.context = context(me, opp, self.hand) + context(opp, me, self.threat)
        self.context.extend([obs["round"] / 12 - .5, obs["round"] <= 2,
                             obs["current_player"] == obs["seat"], self.incoming / 16])

    def features(self, action):
        me, opp, threat = self.me, self.opp, self.threat
        kind, p = action["kind"], action["payload"]
        slot = p.get("hand_slot")
        card = {}
        if slot is not None:
            card = me["hand"][slot]
        elif kind == "use_trigger":
            card = me["equipment"][p["equipment_slot"]]["card"]
        elif kind == "select_choice" and "candidate_slot" in p:
            card = self.obs["pending"]["candidates"][p["candidate_slot"]]
        target = p.get("target_player_id", p.get("choice", {}).get("target_player"))
        dest = 0 if target is None else (1 if target == self.obs["seat"] else -1)
        respond = kind == "respond"
        spend = kind == "play_card" or (respond and bool(card))
        ce = (card.get("cost_e") or 0) if spend else 0
        cm = (card.get("cost_m") or 0) if spend else 0
        e, m = me["elixir"], me["magic"]
        left, mana = e - ce, m - cm
        damage, heal = hit(card, opp["armor"]), card.get("base_heal", 0)
        recovered = min(heal, me["max_health"] - me["health"])
        h, t = life(me), life(opp)
        move = [kind == k for k in ACTIONS] + [respond and not card, respond and bool(card), dest < 0, dest > 0]
        move += [card.get("card_type") == k for k in TYPES]
        move += [damage / 16, heal / 16, ce / 4, cm / 3, card.get("base_burn", 0) / 4,
                 card.get("base_poison", 0) / 6, card.get("base_armor", 0) / 3]

        # Resources left for a second play, a response and opposing pressure.
        rest = potential(me, opp, left, mana, slot)
        best, extra, guards = rest.best, rest.available, rest.ready
        combo = best + damage
        after = h + recovered
        trade = [
            left / 5, mana / 4, left < 1, left == 1, mana < 1, ce / max(e, 1), cm / max(m, 1),
            min(damage, t) / 16, damage / max(1, t), damage >= t, damage >= t and not threat.ready,
            .1 * (damage >= t and threat.ready > 0), hit(card) - damage,
            recovered / 16, recovered / max(1, heal), (heal - recovered) / 16, recovered > 0 and h <= 20,
            (damage - recovered) / 16, rest.count / 5, guards / 3, guards > 0,
            guards == 0 and self.hand.ready > 0, guards == 0 and threat.total >= h,
            extra / 32, best / 16, rest.healing / 16, combo / 24, combo >= t, extra + damage >= t,
            0 < damage < best, damage > 0 and best > 0, 0 < damage < best and threat.ready > 0,
            damage > 0 and best > 0 and threat.ready > 0, damage >= best > 0 and threat.ready > 0,
            damage / max(1, ce + cm) / 8, recovered / max(1, ce + cm) / 8, damage > 0, heal > 0,
            h <= threat.total < after, h <= threat.available < after,
            after <= threat.best, after <= threat.available, after <= threat.total, after <= 10,
            (after - threat.total) / 50, (t - damage - extra) / 50, len(me["hand"]) - spend >= me["hand_limit"]]
        if respond and card:
            incoming = self.incoming
            trade.extend([incoming / 12, incoming >= h, self.hand.ready > 1, incoming <= 2,
                          threat.thorns > 1, threat.available >= h, incoming >= threat.best])
        else:
            trade.extend([0] * 7)
        return move + trade, (kind, card.get("def_id"), dest)


def inputs(row, labels, groups):
    actions = row["legal_actions"]
    if not row["observation"]["round"]:
        # Empty captures for the unselected battle branch of a staged ONNX.
        return dict(context=np.zeros(CONTEXT, np.float32), moves=np.empty((0, MOVE + TRADE), np.float32),
                    kinds=np.empty(0, np.int64), groups=np.empty(0, np.int64))
    menu = Menu(row["observation"])
    moves, kinds = zip(*(menu.features(a) for a in actions))
    return dict(context=np.asarray(menu.context, np.float32).clip(-3, 3),
                moves=np.asarray(moves, np.float32),
                kinds=np.asarray([labels.get(key, len(labels)) for key in kinds], np.int64),
                groups=np.asarray(groups, np.int64))
