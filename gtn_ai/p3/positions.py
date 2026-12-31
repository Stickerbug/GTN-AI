"""Training-only snapshots of actual decisions in a paired trial.

A snapshot is taken for the acting policy, never its sparring partner.
Nothing from this timeline is sent back to either policy or to the server.
"""
from __future__ import annotations

from .features import opponent_view

STATS = ("health", "max_health", "elixir", "magic", "armor", "hand_limit", "deck_count",
         "discard_count", "exile_count", "blood_shield", "turn_damage_taken", "turn_damage_dealt")


def lineup(obs):
    """The cards actually dealt, before either seat's exchanges take effect."""
    if opponent_view(obs) != "full" or obs["round"]:
        raise ValueError("expected a full-view opening hand")

    def cards(side):
        p = obs[side]
        hand = [c["def_id"] for c in p["hand"]]
        if side == "self":
            pile = [g["card"]["def_id"] for g in p.get("deck", ()) for _ in range(g["count"])]
        else:
            pile = [c["def_id"] for c in p.get("deck_ordered", ())]
        if len(hand) != p["hand_count"] or len(pile) != p["deck_count"]:
            raise ValueError("incomplete deal")
        return [hand, pile]

    actor, events = obs["seat"], obs["opening_events"]
    return [actor, int(actor == obs["first_player"]), events[actor], events[1 - actor],
            cards("self"), cards("opponent")]


def card(c):
    power = c.get("base_damage", 0) + c.get("bonus_damage", 0) + c.get("power", 0)
    hits = c.get("base_hits", 1) + c.get("extra_hits", 0)
    return [c.get("def_id"), c.get("card_type"), c.get("cost_e"), c.get("cost_m"), power, hits,
            c.get("base_heal", 0), c.get("base_burn", 0), c.get("base_poison", 0), c.get("base_armor", 0)]


def snapshot(obs, *, mulligan=False):
    if opponent_view(obs) != "full" or (obs["round"] == 0) != mulligan:
        raise ValueError("incorrect phase or view for position")
    actor = obs["seat"]

    def player(side):
        p = obs[side]
        if side == "opponent":
            deck = [c["def_id"] for c in p.get("deck_ordered", ())]
        else:
            deck = [c["card"]["def_id"] for c in p.get("deck", ()) for _ in range(c["count"])]
        gear = [[g["card"].get("def_id"), int(g["effect_target"] == p["player_id"]), g.get("armor"),
                 g.get("turns_equipped"), g.get("uses_this_turn")] for g in p["equipment"]]
        effects = p.get("effects", {})
        stats = [p.get(k, effects.get(k)) for k in STATS]
        statuses = dict(p.get("statuses", {}))
        for key, value in effects.items():
            if key not in STATS:
                statuses["effect." + key] = value
        return [stats, [card(c) for c in p.get("hand", ())], gear, statuses, deck]

    pending = obs.get("pending") or {}
    events = obs["opening_events"]
    return [obs["round"], int(obs["current_player"] == actor), int(obs["first_player"] == actor),
            events[actor], events[1 - actor], pending.get("choice_type", pending.get("kind")),
            card(pending["card"]) if pending.get("card") else None, player("self"), player("opponent")]
