"""Train a challenger or evaluate an offline checkpoint on unseen pairs.

This tool only writes a local result manifest. It cannot replace a deployed model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .arena import run


def qualifies(head, reference, control):
    # Approximate one-sided screen, clustered by common game seed. Also compare
    # both policies against an independent sparring partner on identical seeds.
    if any(r["errors"] or r["pairs"] < 100 for r in (head, reference, control)):
        return False
    return (head["score"] >= .52 and head["score"] - 1.96 * head["paired_standard_error"] > .5
            and reference["score"] >= control["score"] - .02)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--engine", type=Path)
    p.add_argument("--vanilla", type=Path)
    p.add_argument("--public-key", type=Path)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--candidate", type=Path, help="evaluate an existing checkpoint without sampling or training")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="optimizer device (arena defaults to CPU)")
    p.add_argument("--arena-device", default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--games", type=int, default=512, help="per iteration, half mirror, half vs anchor")
    p.add_argument("--pairs", type=int, default=100, help="per evaluation; below 100 disables promotion")
    p.add_argument("--anchor", default="baseline", help="fixed opponent, e.g. v24:/path/to/model.onnx")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, required=True, help="first fresh seed, outside all earlier runs")
    a = p.parse_args()
    best = a.init.resolve(strict=True)
    import torch
    initial = torch.load(best, map_location="meta", weights_only=True)
    full = initial.get("opponent_view") == "full"
    if a.candidate:
        if a.rounds != 1:
            p.error("a supplied candidate can only be evaluated once per run")
        a.candidate = a.candidate.resolve(strict=True)
        # Check provenance before starting the engine. The arena verifies the actual weights.
        saved = torch.load(a.candidate, map_location="meta", weights_only=True)
        if saved.get("opponent_view", "public") != initial.get("opponent_view", "public"):
            p.error("head-to-head evaluation needs matching opponent views")
        if saved.get("parent") is not None and saved["parent"] != initial["digest"]:
            p.error("candidate was trained from a different checkpoint")
    training_games = 0 if a.candidate else a.games
    stride = training_games + 2 * a.pairs
    if not ((a.candidate or a.games >= 4) and 0 < a.pairs and a.rounds > 0 and 1 <= a.batch <= 256
            and 1 <= a.workers <= 64 and 0 <= a.seed and a.seed + stride * a.rounds <= 2**64):
        p.error("invalid game, batch or seed range")
    a.dir.mkdir(parents=True, exist_ok=False)
    for n in range(a.rounds):
        path = a.dir / f"{n:03d}"
        path.mkdir()
        start = a.seed + n * stride

        def play(label, one, two, seed, games=None, mirror=False):
            args = argparse.Namespace(
                game=a.game, engine=a.engine or a.game / "target/release/gtn-server",
                vanilla=a.vanilla, public_key=a.public_key, device=a.arena_device,
                seed=seed, workers=a.workers, batch=a.batch, games=games, pairs=a.pairs,
                view=("both" if label == "head" else "a") if full else "none",
                policy_a=str(one), policy_b=str(two), sample_a=bool(games), sample_b=mirror,
                output=(path / f"{label}.jsonl.gz") if games else None)
            report = run(args)
            (path / f"{label}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if report["errors"]:
                raise RuntimeError(f"incomplete games in {label}; no promotion")
            return report

        candidate = a.candidate or path / "candidate.pt"
        if training_games:
            half = training_games // 2
            play("mirror", best, best, start, half, mirror=True)
            play("mixed", best, a.anchor, start + half, training_games - half)
            subprocess.run([sys.executable, "-m", "gtn_ai.p3.train", str(path / "mirror.jsonl.gz"),
                            str(path / "mixed.jsonl.gz"), "--cache", str(path / "cache"),
                            "--objective", "ppo", "--init", str(best), "--output", str(candidate),
                            "--device", a.device, "--seed", str(start)], check=True)
        held = start + training_games
        head = play("head", candidate, best, held)
        anchor = play("anchor", candidate, a.anchor, held + a.pairs)
        control = play("control", best, a.anchor, held + a.pairs)
        passed = qualifies(head, anchor, control)
        if passed:
            best = candidate.resolve()
        result = dict(round=n, promoted=passed, incumbent=str(best), score=head["score"],
                      anchor=anchor["score"], control=control["score"], next_seed=start + stride)
        (path / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
