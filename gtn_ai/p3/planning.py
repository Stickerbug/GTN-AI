"""What the proposed play leaves in hand. Only the visible opponent queue is ordered."""
from __future__ import annotations

from collections import Counter
from typing import NamedTuple

import numpy as np

from .tactics import affordable, hit, life, payable

# Reference recovery and draw horizons. The game can modify either at run time.
RECHARGE, DRAWS = 5, 3
LEVELS = ("power", "extra_hits", "charge", "bonus_damage", "temporary_heavy", "temporary_swift",
          "held_turns", "return_to_hand_turns")


class Budget(NamedTuple):
    damage: int
    healing: int
    guards: int
    hits: int
    excess: int
    gear: int
    skills: int


def inventory(cards, armor):
    return [(c.get("cost_e") or 0, c.get("cost_m") or 0, c.get("card_type"),
             hit(c, armor) if c.get("card_type") == "thorn" else 0, c.get("base_heal", 0)) for c in cards]


def budget(cards, e, m, omit=None):
    damage, healing = [], []
    guards = gear = skills = total = 0
    for i, (ce, cm, kind, amount, heal) in enumerate(cards):
        if i == omit or ce > e or cm > m:
            continue
        if kind == "guard":
            guards += 1
            continue
        gear += kind == "root"
        skills += kind == "bloom"
        if amount:
            damage.append((ce, cm, amount))
            total += amount
        if heal > 0:
            healing.append((ce, cm, heal))
    limit = payable(damage, e, m)
    return Budget(limit, payable(healing, e, m), guards, len(damage), total - limit, gear, skills)


def tags(out, zone, card, scale=1.):
    if not card.get("def_id"):
        return
    for flag in card.get("flags", ()):
        if not flag.startswith("mark:"):
            out["tag", zone, flag] += scale
    for flag in card.get("disabled_flags", ()):
        out["disabled", zone, card["def_id"], flag] += scale
    for field in LEVELS:
        if value := card.get(field):
            out["level", zone, field] += min(2., max(-2., scale * value / 3))


class Plan:
    def __init__(self, obs):
        a, b = self.me, self.other = obs["self"], obs["opponent"]
        e, m = a["elixir"], a["magic"]
        u, v = b["elixir"], b["magic"]
        room = max(0, b["hand_limit"] - len(b["hand"]))
        future = b.get("deck_ordered", ())[:min(DRAWS, room)]
        self.inventory = inventory(a["hand"], b["armor"])
        other = inventory(b["hand"], a["armor"])
        self.now = budget(self.inventory, e, m)
        full = min(a["max_elixir"], e + RECHARGE)
        self.hold = budget(self.inventory, full, m) if full != e else self.now
        self.current = budget(other, u, v)
        filled = min(u + RECHARGE, b["max_elixir"])
        self.soon = budget(other, filled, v) if filled != u else self.current
        self.threat = budget(other + inventory(future, a["armor"]), filled, v) if future else self.soon
        self.common = Counter()
        for item in a["equipment"]:
            tags(self.common, "owngear", item["card"])
        for card in b["hand"]:
            tags(self.common, "rival", card)
        for item in b["equipment"]:
            tags(self.common, "rivalgear", item["card"])
        for card in future:
            tags(self.common, "draw", card, .5)

    def features(self, action):
        a, b = self.me, self.other
        e, m = a["elixir"], a["magic"]
        h, target = life(a), life(b)
        hand = a["hand"]
        n = len(hand)
        space, room = a["hand_limit"] - n, b["hand_limit"] - len(b["hand"])
        data = action["payload"]
        slot = data.get("hand_slot")
        play = action["kind"] == "play_card"
        card = hand[slot] if play else a["equipment"][data["equipment_slot"]]["card"]
        ce, cm = ((card.get("cost_e") or 0), (card.get("cost_m") or 0)) if play else (0, 0)
        left, mana = e - ce, m - cm
        now, save = self.now, self.hold
        rest = budget(self.inventory, left, mana, slot) if play else now
        bank = budget(self.inventory, min(a["max_elixir"], left + RECHARGE), mana, slot) if play else save
        rival, soon = self.threat, self.soon
        attack = hit(card, b["armor"]) if card.get("card_type") == "thorn" else 0
        hp = min(a["max_health"] - a["health"], card.get("base_heal", 0))
        lose_response = now.guards > 0 == rest.guards
        enough = rest.damage + attack >= target
        risk = rival.damage >= h
        out = Counter()

        def group(name, *values):
            for i, x in enumerate(values):
                if x:
                    out[name, i] = 2. if x > 2 else -2. if x < -2 else x

        group("space", space <= 0, space == 1, space == 2, space == 3, space > 3,
              room <= 0, room == 1, room == 2, play and space < 3, play and space < 2,
              play and space < 1, n == int(play), n <= 2, n >= 6, max(0, e + RECHARGE - a["max_elixir"]) / 3,
              max(0, left + RECHARGE - a["max_elixir"]) / 3, e == a["max_elixir"], m >= a["max_magic"],
              e < ce, m < cm)
        for name, value in (("now", now), ("left", rest), ("next", bank),
                            ("save", save), ("threat", rival), ("no_draw", soon)):
            group(name, value.damage / 25, value.healing / 12, value.guards / 2, value.hits / 2,
                  value.excess / 16, value.excess > 0, value.gear / 2, value.skills / 2)
        group("combos", enough, enough and not self.current.guards, (attack + rest.damage - now.damage) / 16,
              risk, rival.damage >= h + hp, risk and h > soon.damage, lose_response, lose_response and risk,
              now.guards - rest.guards, now.guards * rival.hits / 4,
              (save.damage - bank.damage) / 16, (save.healing - bank.healing) / 12,
              (rival.damage - soon.damage) / 16, rival.damage > soon.damage,
              (rival.damage - self.current.damage) / 20, (rival.damage - h) / 30,
              attack + bank.damage >= target, save.damage >= target, save.damage >= target > now.damage,
              risk and not rest.guards, risk and now.guards > 0, risk and h > rival.damage - hp,
              risk and target <= attack + bank.damage)
        tags(out, "play", card)
        for i, held in enumerate(hand):
            if i == slot:
                continue
            tags(out, "own", held)
            if (held.get("card_type") == "guard" and affordable(held, e, m)
                    and not affordable(held, left, mana)):
                out["guard", held["def_id"]] += 1
        out.update(self.common)
        return out


class Terms:
    def __init__(self, labels):
        self.labels = {tuple(key): i + 2 for i, key in enumerate(labels)}
        if len(self.labels) != len(labels):
            raise ValueError("duplicate planning feature")
        self.width = 2 + len(labels)

    def fill(self, values, plan, row, action):
        values[:2] = row["observation"]["round"], len(row["legal_actions"])
        for feature, x in plan.features(action).items():
            index = self.labels.get(feature)
            if index is not None:
                values[index] = x

    def selected(self, rows, slots, enabled):
        # Batched training already knows the active choice.
        values = np.zeros((len(rows), self.width), np.float32)
        for i, (row, slot, use) in enumerate(zip(rows, slots, enabled, strict=True)):
            if use and "hand" in row["observation"]["opponent"]:
                self.fill(values[i], Plan(row["observation"]), row, row["legal_actions"][slot])
        return values

    def encode(self, row):
        # The ONNX graph makes its own selection. Share calculations for
        # different targets of the same physical card.
        actions = row["legal_actions"]
        values = np.zeros((len(actions), self.width), np.float32)
        if not any(x["kind"] == "end_turn" for x in actions) or "hand" not in row["observation"]["opponent"]:
            return values
        plan = Plan(row["observation"])
        cache = {}
        for i, a in enumerate(actions):
            if a["kind"] not in ("play_card", "use_trigger"):
                continue
            key = a["payload"].get("hand_slot"), a["payload"].get("equipment_slot")
            if key in cache:
                values[i] = values[cache[key]]
            else:
                cache[key] = i
                self.fill(values[i], plan, row, a)
        return values
