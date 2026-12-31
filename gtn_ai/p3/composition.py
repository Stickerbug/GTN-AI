"""Visible draft synergies. The value of each interaction is learned, not prescribed."""
from __future__ import annotations

from collections import Counter

import numpy as np


def curve(cards):
    """Center the partial curve at ordinary card costs, without target quotas."""
    damage = healing = magic = energy = heavy = equipment = 0.
    for c in cards:
        e, m = c.get("cost_e") or 0, c.get("cost_m") or 0
        damage += c.get("base_damage", 0) * max(1, c.get("base_hits", 1)) - 3
        healing += c.get("base_heal", 0) - .75
        magic += (m > 0) - .20
        energy += e - 2
        heavy += (e >= 4) - .25
        equipment += (e + m if c["card_type"] == "root" else 0) - .48
    return damage / 32, healing / 16, magic / 2, energy / 5, heavy / 1.7, equipment / 6


def offer(player):
    pool = player["draft_options"]
    kind = pool[0]["card_type"]
    target, n = player["draft_target"], player["rerolls"]
    left = target - len(player["draft_picks"])
    counts = Counter(c["card_type"] for c in player["draft_picks"])
    status = (("n", n / 3), ("left", left / target), ("share", min(1., n / left)),
              ("few", left <= 3), ("final", left == 1), ("last_pool", counts[kind] == 0))
    return kind, counts, status


def redraw(player, *, review=True):
    """One inventory for distillation and direct comparisons, with different penalty scales."""
    kind, counts, status = offer(player)
    if review:
        yield ("reroll",), 1.
        yield ("remain",), 1. - len(player["draft_picks"]) / player["draft_target"]
    yield ("kind", kind), 1.
    yield ("budget", player["rerolls"]), .8 if review else 1.
    for key, value in status:
        if value:
            yield ("option", key), value
            yield ("bytype", kind, key), .6 * value if review else value
    for card in player["draft_options"]:
        yield ("reroll_card", card["def_id"]), .38 if review else .6
    for name, count in counts.items():
        yield ("picked", name), count / (4 if review else 3)


def first_mana(player, action):
    """Does this pick introduce a mana cost to the visible deck?"""
    if action["kind"] != "draft_pick":
        return False
    option = player["draft_options"][action["payload"]["candidate_slot"]]
    return (option.get("cost_m") or 0) > 0 and not any(c.get("cost_m") for c in player["draft_picks"])


def terms(row, *, mana=False):
    """Return one sparse row per legal action in original menu order."""
    a, b = (row["observation"][k] for k in ("self", "opponent"))
    seen = b.get("draft_picks", ())
    mine = Counter(c["def_id"] for c in a["draft_picks"])
    theirs = Counter(c["def_id"] for c in seen)
    progress = len(a["draft_picks"]) / a["draft_target"] - .5
    axes = [.32 * min(2., max(-2., z)) for z in curve(a["draft_picks"]) + curve(seen)]
    own = [(name, .28 * min(num, 2)) for name, num in mine.items()]
    opposing = [(name, .23 * min(num, 2)) for name, num in theirs.items()]
    setup = a["opening_event"]["id"]
    response = (b.get("opening_event") or {}).get("id")

    def card(action):
        key = action["payload"]["def_id"]
        n = mine[key]
        yield ("id", key), 1.
        yield ("mine", key), min(n, 2)
        yield ("dupe",), n > 0
        yield ("more",), n > 1
        yield ("theirs", key), .5 * min(theirs[key], 2)
        yield ("time", key), .85 * progress
        yield ("swap", key), .4 * (a["rerolls"] / 3 - .5)
        yield ("event", key, setup), .35
        if mana and first_mana(a, action):
            yield ("first_mana", key, setup), .35
        yield ("foe", key, response), .2
        for i, value in enumerate(axes):
            yield ("axis", key, i), value
        # Symmetric synergy on one side, opposite signs across the table.
        for other, value in own:
            if key < other:
                yield ("pair", key, other), value
            elif key != other:
                yield ("pair", other, key), value
        for other, value in opposing:
            if key < other:
                yield ("counter", key, other), value
            elif key != other:
                yield ("counter", other, key), -value

    return progress, [redraw(a) if x["kind"] == "draft_reroll" else card(x)
                      for x in row["legal_actions"]]


def fill(row, labels, output):
    if row["legal_actions"][0]["kind"] != "draft_pick":
        return
    progress, actions = terms(row, mana=True)
    buf = memoryview(output)
    for slot, items in enumerate(actions):
        buf[slot, 0] = 1.
        buf[slot, 1] = progress
        for key, value in items:
            i = labels.get(key)
            if i is not None:
                buf[slot, i + 2] += value


def inputs(row, labels):
    # Non-draft setup menus broadcast one inactive row. Battle skips this branch.
    if row["observation"]["round"]:
        return np.empty((0, len(labels) + 2), dtype=np.float32)
    n = len(row["legal_actions"]) if row["legal_actions"][0]["kind"] == "draft_pick" else 1
    result = np.zeros((n, len(labels) + 2), dtype=np.float32)
    fill(row, labels, result)
    return result
