"""Warm-start a changed arena only after replay on both compiled engines."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch

from gtn_ai.p3.arena import decode_batch, engine, unpack_piles
from gtn_ai.p3.features import EFFECT_BUCKETS, FORMAT, VOCAB, greedy_index, rules
from gtn_ai.p3.model import Network, Policy, StagedPolicy, digest_of, load_policy
from gtn_ai.p3.train import save_epoch


def expand(policy, fingerprint):
    state = policy.net.state_dict()
    table = state["emb.weight"]
    if policy.tactics is not None or policy.draft is not None or policy.opponent_view != "full" or table.shape[0] != VOCAB:
        raise ValueError("expected a full-view predecessor without the separate effects table")
    state["emb.weight"] = torch.nn.functional.pad(table, (0, 0, 0, EFFECT_BUCKETS))
    net = Network()
    net.load_state_dict(state)
    return Policy(net, fingerprint, digest_of(state), "cpu", "full")


def previous_row(row, previous, counts, *, same=False):
    # Compare the *whole* old projection including legal actions and the mod digest.
    # The source fingerprint and the new sparse effects are the only differences.
    obs = dict(row["observation"])
    obs["loadout"] = dict(obs["loadout"], ruleset_fingerprint=previous)
    for side in ("self", "opponent"):
        player = obs[side] = dict(obs[side])
        effects = player.get("effects", {}) if same else player.pop("effects", {})
        if effects:
            counts[side + ".active"] += 1
        for name, value in effects.items():
            if not isinstance(value, (int, float)) or not value or not math.isfinite(value):
                raise ValueError("sparse numeric effects expected")
            counts[f"{side}.{name}"] += 1
    return dict(row, observation=obs)


def compare(before, after, old, new, seeds, *, same=False, cards=None):
    counts = Counter()
    commands = [dict(seed=i, full_view=1 << (i % 2)) for i in seeds]
    while any(c is not None for c in commands):
        line = json.dumps(commands).encode() + b"\n"
        for worker in (before, after):
            worker.stdin.write(line)
            worker.stdin.flush()
        a, b = (decode_batch(w.stdout.readline()) for w in (before, after))
        if cards is not None:
            unpack_piles(b, cards)
        ids = []
        for i, (cmd, left, right) in enumerate(zip(commands, a, b, strict=True)):
            if cmd is None:
                continue
            if "error" in left or "error" in right:
                raise ValueError(f"failed engine at seed {seeds[i]}")
            if "winner" in left:
                if left != right:
                    raise ValueError(f"terminal mismatch at seed {seeds[i]}")
                commands[i] = None
                counts["games"] += 1
                continue
            if rules(right) != new.fingerprint or left != previous_row(right, old.fingerprint, counts, same=same):
                raise ValueError(f"non-additive change at seed {seeds[i]}")
            ids.append(i)
        if ids:
            scores = old.predict([a[i] for i in ids])
            updated = new.predict([b[i] for i in ids])
            for i, x, y in zip(ids, scores, updated, strict=True):
                if x != y:
                    raise ValueError(f"policy changed at seed {seeds[i]}")
                commands[i] = greedy_index(x[0])
            counts["menus"] += len(ids)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("previous-engine", "game", "engine", "opening", "battle", "out", "vanilla", "public-key"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--same-projection", action="store_true",
                   help="verify a pure refactor including all existing effects, keeping the weights unchanged")
    args = p.parse_args()
    if args.out.exists() or args.games < 1 or args.seed < 0:
        p.error("use a new destination, a nonnegative seed and a positive number of games")
    old = StagedPolicy(load_policy(args.opening), load_policy(args.battle))
    counts = Counter()
    cfg = args.game, args.vanilla, args.public_key
    with (engine(args.previous_engine, *cfg, require_full=True) as (before, prior),
          engine(args.engine, *cfg, require_full=True, compact=True) as (after, fp)):
        if old.fingerprint != prior or prior == fp:
            p.error("expected the actual predecessor and updated projection engines")
        if args.same_projection:
            if old.opponent_view != "full" or args.games < 64:
                p.error("matching a refactor requires a full-view model and at least 64 games")

            def unchanged(policy):
                return Policy(policy.net, fp, policy.digest, "cpu", policy.opponent_view, policy.tactics, policy.draft)

            new = StagedPolicy(unchanged(old.opening), unchanged(old.battle))
        else:
            new = StagedPolicy(expand(old.opening, fp), expand(old.battle, fp))
        # The wire batch size must remain constant for the engine lifetime.
        size = max(i for i in range(1, 65) if args.games % i == 0)
        cards = []
        for seed in range(args.seed, args.seed + args.games, size):
            counts.update(compare(before, after, old, new, range(seed, seed + size),
                                  same=args.same_projection, cards=cards))
    if counts["games"] != args.games or not counts["opponent.active"]:
        raise ValueError("insufficient live effects for an upgrade")
    report = dict(previous=prior, fingerprint=fp, seed=args.seed, coverage=dict(counts),
                  previous_model=old.digest, model=new.digest)
    if args.same_projection:
        report["same_projection"] = True
    args.out.mkdir(parents=True)
    for part in ("opening", "battle"):
        policy = getattr(new, part)
        source = getattr(old, part)
        # A projection-only move keeps the trained parent. Using the current
        # digest as its own parent would invalidate legitimate paired retests.
        parent = source.parent if args.same_projection else source.digest
        save_epoch(args.out / (part + ".pt"), dict(
            format=FORMAT, weights=policy.net.state_dict(), epoch=1, opponent_view="full",
            fingerprint=fp, digest=policy.digest, parent=parent,
            objective="same-projection" if args.same_projection else "zero-extend-effects",
            previous_fingerprint=prior, tactics=policy.tactics, draft_comparison=policy.draft))
    (args.out / "proof.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
