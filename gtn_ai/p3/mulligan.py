"""Opening-hand inputs shared by data collection, training and CPU inference."""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import tactics

FACE = 19
SETUP = 17
CARD_SCALE = 1.55


def masks(row):
    return [frozenset(a["payload"]["hand_slots"]) for a in row["legal_actions"]]


def neighbors(row, original):
    offers = masks(row)
    original_set = offers[original]
    return [i for i, v in enumerate(offers) if len(original_set ^ v) == 1]


def face(c, energy, mana):
    kind = c["card_type"]
    e, m = c.get("cost_e") or 0, c.get("cost_m") or 0
    damage = tactics.hit(c) if kind == "thorn" else 0
    ready = e <= energy and m <= mana
    attack = ready and kind == "thorn"
    return [*(kind == k for k in tactics.TYPES), e / 4, m / 3, ready, e == m == 0, m > mana,
            max(0, e - energy) / 3, damage / 15, damage / max(1, e + m) / 7,
            (c.get("base_heal") or 0) / 12, (c.get("base_burn") or 0) / 4,
            (c.get("base_poison") or 0) / 5, (c.get("base_armor") or 0) / 4,
            kind == "guard" and ready, attack, attack * damage / 15]


def inputs(row, labels):
    o, actions = row["observation"], row["legal_actions"]
    me, foe = o["self"], o["opponent"]
    hand, deck = me.get("hand"), me.get("deck")
    # Inactive opening menus broadcast one slot with no legal changes.
    width = FACE + 2 + len(labels)
    if actions[0]["kind"] != "mulligan_submit" or not hand or not deck:
        return dict(offers=np.zeros((len(actions), 1), np.float32), cards=np.zeros((2, width), np.float32),
                    setup=np.zeros(SETUP + 2, np.float32))
    offers = np.zeros((len(actions), len(hand)), np.float32)
    for i, mask in enumerate(masks(row)):
        offers[i, list(mask)] = 1

    e = me.get("first_turn_elixir", me["elixir"])
    m = me["magic"]
    enemy = foe.get("first_turn_elixir", foe["elixir"])
    threat = tactics.potential(foe, me, enemy, foe["magic"], budget="thorn")
    types = Counter(c["card_type"] for c in foe.get("hand", ()))
    attacks, guards = types["thorn"], types["guard"]
    setup = [1, o["seat"] == o["first_player"], (len(hand) - 4) / 1.5, (e - 6) / 3, m / 2,
             (enemy - 6) / 3, (sum(types.values()) - 4) / 1.5, foe["magic"] / 2, threat.available / 28,
             threat.best / 15, attacks / 3, guards / 2, (me["health"] - foe["health"]) / 50,
             (me["max_health"] - me["health"]) / 22, me["armor"] / 5, attacks == 0, guards > 0,
             e, m]

    # The final row is the expected replacement, using our unordered pile only.
    cards = np.zeros((len(hand) + 1, width), np.float32)
    freq = Counter()
    size = sum(v["count"] for v in deck)
    for item in deck:
        card = item["card"]
        weight = item["count"] / size
        key = card["def_id"]
        freq[key] += weight
        cards[-1, :FACE] += np.array(face(card, e, m)) * weight
        if key in labels:
            cards[-1, FACE + 2 + labels[key]] += CARD_SCALE * weight
    kinds = {}
    for i, card in enumerate(hand):
        key = card["def_id"]
        cards[i, :FACE] = face(card, e, m)
        cards[i, FACE:FACE + 2] = freq[key], kinds.setdefault(key, len(kinds))
        if key in labels:
            cards[i, FACE + 2 + labels[key]] = CARD_SCALE
    return dict(offers=offers, cards=cards, setup=np.array(setup, np.float32))
