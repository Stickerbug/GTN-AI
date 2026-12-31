"""Encode the server's policy projection, never training labels or RNG."""
from __future__ import annotations

import json
from functools import lru_cache
from math import log1p
from zlib import crc32


FORMAT = "gtn-p3-v1"
VOCAB = 16384
# The original card and action hash space must never move. Reserve a separate
# strip for live combat effects so a new flag cannot overwrite a learned card.
EFFECT_BUCKETS = 1024
EMBEDDINGS = VOCAB + EFFECT_BUCKETS
SCORE_TOLERANCE = 2e-5


def greedy_index(scores):
    # Duplicate cards can be a few float32 ulps apart across batches and ONNX.
    cutoff = float(max(scores)) - SCORE_TOLERANCE
    return next(i for i, score in enumerate(scores) if float(score) >= cutoff)


def rules(row):
    obs = row["observation"]
    fp = obs["loadout"]["ruleset_fingerprint"]
    if (not isinstance(fp, str) or not fp or obs["schema_version"] != 3
            or not row["legal_actions"] or any(a["schema_version"] != 3 for a in row["legal_actions"])):
        raise ValueError("expected fingerprinted arena schema v3 decisions")
    return fp


@lru_cache(32768)
def token(key, value=""):
    # Stable across hosts and Python hash seeds. Never use player names or instance IDs.
    return crc32(f"{key}:{value}".encode()) % VOCAB


@lru_cache(2048)
def effect_token(side, key):
    # Reserve adjacent, distinct IDs for effects on opposite seats.
    return VOCAB + 2 * (token("layer", key) % (EFFECT_BUCKETS // 2)) + int(side == "opponent")


# Common costs, resource counts and damage scales repeat across many menus.
@lru_cache(8192)
def _number(prefix, key, x, feature):
    return feature(prefix, key), log1p(abs(x)) * (1 if x > 0 else -1)


def numbers(prefix, obj, feature=token, omit=()):
    for key, x in obj.items():
        if x and isinstance(x, (int, float)) and key not in omit:
            yield _number(prefix, key, x, feature)


def card_features(card):
    yield token("card", card.get("def_id")), 1
    yield token("type", card.get("card_type")), 1
    yield token("quality", card.get("quality")), 1
    for flag in card.get("flags") or ():
        yield token("flag", flag), 1
    for flag in card.get("disabled_flags") or ():
        yield token("disabled", flag), 1
    # Include modified cost, damage, charge and temporary effects from the live projection.
    yield from numbers("card", card, omit=("slot", "base_hits"))
    yield token("hits"), card.get("base_hits", 1)


def event_features(event):
    yield token("opening", event["id"]), 1
    setup = event.get("setup", {})
    yield from numbers("setup", setup)
    if setup.get("payment_state"):
        yield token("payment", setup["payment_state"]), 1
    deck = setup.get("deck", {})
    if deck:
        yield token("convert", deck.get("into")), 1
        yield token("mode", deck.get("mode")), 1
        yield from numbers("deck", deck)


def opponent_view(obs):
    enemy = obs["opponent"]
    return "full" if "draft_picks" in enemy or "hand" in enemy else "public"


@lru_cache(4096)
def _held(side, zone, name, kind, cost_e, cost_m):
    prefix = zone if side == "self" else "opp." + zone
    return (token(side + "." + zone, name), token(prefix, kind),
            token(prefix + ".cost_e", cost_e), token(prefix + ".cost_m", cost_m))


def state_features(obs):
    seat, me = obs["seat"], obs["self"]
    yield token("phase", obs["phase"]), 1
    yield token("round"), log1p(obs.get("round", 0))
    for name in ("first_player", "current_player"):
        if name in obs:
            yield token(name, obs[name] == seat), 1
    for p, event in enumerate(obs.get("opening_events", [])):
        yield token("opening" if p == seat else "opp.opening", event), 1
    if me.get("opening_event"):
        yield from event_features(me["opening_event"])
    opponent = obs.get("opponent", {})
    if opponent.get("opening_event"):
        yield token("opp.opening", opponent["opening_event"]["id"]), 1
    if opponent_view(obs) == "full":
        for event in opponent.get("opening_event_options", ()):
            yield token("opp.offer", event["id"]), 1
        for card in opponent.get("draft_options", ()):
            yield token("opp.draft_offer", card["def_id"]), 1
        for zone in ("deck", "discard", "exile"):
            prefix = "opponent." + zone
            for index, card in enumerate(opponent.get(zone + "_ordered", ())):
                yield token(prefix, card["def_id"]), 1
                if zone == "deck":
                    # Rust draws index zero first. Retain order beyond the next draw too.
                    yield token("opp.draw", card["def_id"]), 1 / (1 + index)
        for card in opponent.get("hand", ()):
            for flag in card.get("flags", ()):
                yield token("opp.flag", flag), 1
            yield from numbers("opp.hand", card, omit=("slot",))
    sub = me.get("sub_choice") or {}
    if sub:
        yield token("sub", sub["mode"]), 1
        if sub.get("product"):
            yield token("product", sub["product"].get("def_id")), 1
    for side in ("self", "opponent"):
        player = obs.get(side, {})
        yield from numbers(side, player, omit=("player_id",))
        yield from numbers(side + ".status", player.get("statuses", {}))
        if player.get("effects"):
            yield from numbers(side, player["effects"], effect_token)
        if player.get("max_health") and player.get("health") is not None:
            yield token(side, "hp_ratio"), player["health"] / player["max_health"]
        for zone in ("hand", "revealed_hand", "equipment", "deck", "draft_picks", "discard", "exile"):
            entries = player.get(zone)
            if not entries:
                continue
            if zone in ("hand", "draft_picks"):
                for item in entries:
                    card = item.get("card", item)
                    count = item.get("count", 1)
                    for key in _held(side, zone, card.get("def_id"), card.get("card_type"),
                                     card.get("cost_e"), card.get("cost_m")):
                        yield key, count
                continue
            prefix = side + "." + zone
            for item in entries:
                yield token(prefix, item.get("card", item).get("def_id")), item.get("count", 1)
                if zone == "equipment":
                    yield token(side + ".effect_self", item.get("effect_target") == seat), 1
                    yield from numbers(side + ".gear", {k: item.get(k) for k in ("uses_this_turn", "armor")})
    pending = obs.get("pending") or {}
    yield token("pending", pending.get("choice_type", pending.get("kind"))), 1
    if pending.get("keep_first"):
        yield token("keep_first"), 1
    if pending.get("card"):
        yield from card_features(pending["card"])
    for i, step in enumerate(reversed(obs.get("public_history", ()))):
        actor = "mine" if step["player"] == seat else "theirs"
        card = step.get("card_def_id", step.get("equipment_def_id", ""))
        yield token(f"{actor}.{step['kind']}", card), 1 / (1 + i * 0.2)


def menu_features(row, groups=None):
    """One cache per menu. The same card occurs in many possible exchanges."""
    obs, actions = row["observation"], row["legal_actions"]
    yield state_features(obs)
    memo = {} if (len(actions) > 3 and actions[0]["kind"] in
                  ("mulligan_submit", "submit_event_sub_choice", "select_choice",
                   "play_card", "respond", "use_trigger")) else None
    unique = {} if groups is not None and obs["round"] else None
    for action in actions:
        features = action_features(obs, action, memo)
        if unique is not None:
            # Reuse the unpooled action bag for equivalence across card slots.
            features = tuple(features)
            groups.append(unique.setdefault(tuple(sorted(features)), len(unique)))
        yield features


def action_features(obs, action, memo=None):
    kind, data = action["kind"], action["payload"]
    me = obs["self"]
    yield token("act", kind), 1
    choice = data.get("choice", {})
    target = data.get("target_player_id", choice.get("target_player"))
    if target is not None:
        yield token("target", "self" if target == obs["seat"] else "opponent"), 1
    if kind == "resolve_choice":
        yield token("answer", json.dumps(choice, sort_keys=True)), 1
    if kind == "select_opening_event":
        yield from event_features(me["opening_event_options"][data["option_slot"]])
    if kind == "respond" and data.get("hand_slot") is None:
        yield token("pass"), 1

    cards = ()
    if data.get("hand_slot") is not None:
        cards = [me["hand"][data["hand_slot"]]]
    elif kind == "use_trigger":
        cards = [me["equipment"][data["equipment_slot"]]["card"]]
    elif kind == "draft_pick":
        cards = [me["draft_options"][data["candidate_slot"]]]
    elif kind == "select_choice" and "candidate_slots" in data:
        cards = [obs["pending"]["candidates"][i] for i in data["candidate_slots"]]
    elif kind == "select_choice":
        cards = [obs["pending"]["candidates"][data["candidate_slot"]]]
    elif kind == "mulligan_submit":
        cards = [me["hand"][i] for i in data["hand_slots"]]
    elif kind == "submit_event_sub_choice":
        cards = [me["sub_choice"]["candidates"][i] for i in data["candidate_slots"]]
    if cards:
        yield token("count"), len(cards)
    if cards and kind == "select_choice" and obs["pending"].get("keep_first"):
        yield token("keep", cards[0].get("def_id")), 1
    for i, card in enumerate(cards):
        if memo is None:
            yield from card_features(card)
        else:
            key = id(card)
            if key not in memo:
                memo[key] = tuple(card_features(card))
            yield from memo[key]
        if kind in ("play_card", "mulligan_submit", "use_trigger"):
            if target is not None:
                yield token("target_type", (target == obs["seat"], card.get("card_type"))), 1
            for k, cost in (("elixir", "cost_e"), ("magic", "cost_m")):
                available = me.get("first_turn_elixir", me.get(k)) if k == "elixir" else me.get(k)
                if available is not None and card.get(cost) is not None and available < card[cost]:
                    yield token("short", k), 1
            # Static cues, not a simulated outcome. Never query the opponent's hand.
            if card.get("base_heal") and me.get("health") == me.get("max_health"):
                yield token("full_hp_heal"), 1
            enemy_hp = obs.get("opponent", {}).get("health")
            if enemy_hp and card.get("base_damage", 0) * card.get("base_hits", 1) >= enemy_hp:
                yield token("damage_reaches_hp"), 1
        if kind == "draft_pick":
            copies = sum(c["def_id"] == card["def_id"] for c in me["draft_picks"])
            yield token("draft.copies"), copies
        elif kind == "submit_event_sub_choice" and me["sub_choice"]["mode"] == "order":
            yield token(f"order.{i}", card["def_id"]), 1


def move_key(row, index):
    return tuple(sorted(action_features(row["observation"], row["legal_actions"][index])))
