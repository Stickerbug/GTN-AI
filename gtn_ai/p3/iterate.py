"""Train a challenger or evaluate an offline checkpoint on unseen pairs.

This tool only writes a local result manifest. It cannot replace a deployed model.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from .arena import run
from .panel import compare
from .trials import DRAFT_TARGETS, MULTI_SITE, STAGES, collect


def lineup(args, checkpoint):
    if args.fixed_opening:
        return f"{args.fixed_opening}|{checkpoint}"
    if args.fixed_battle:
        return f"{checkpoint}|{args.fixed_battle}"
    return str(checkpoint)


def paired_candidate(args, best, prior, stage, start, path):
    from . import improve

    # All opponents only see public information during training.
    policy = lineup(args, best)
    rivals = [args.anchor, lineup(args, prior)] if prior else [args.anchor]
    margin = args.close_margin
    explore = args.random_trials if margin is not None else 0
    count = args.trials - explore
    fixed = count // (2 * len(rivals))
    opponents = [(policy, count - fixed * len(rivals), margin)] + [(r, fixed, margin) for r in rivals]
    if explore:
        opponents.append((policy, explore, None))
    files = []
    for i, (rival, size, gap) in enumerate(opponents):
        output = path / f"trial-{i}.jsonl.gz"
        cfg = argparse.Namespace(game=args.game, engine=args.engine, vanilla=args.vanilla,
                                 public_key=args.public_key, output=output, stage=stage, trials=size, close_margin=gap,
                                 followup_margin=args.followup_margin if stage == "battle" else None,
                                 processes=args.processes, sites=args.sites if stage in MULTI_SITE else 1,
                                 seed=start, policy_a=policy, policy_b=str(rival))
        report = collect(cfg)
        (path / f"trial-{i}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        start = report["next_seed"]
        files.append(str(output))
    try:
        options = []
        if args.preference_weight is not None:
            options.extend(["--preference-weight", str(args.preference_weight)])
        else:
            if args.context is not False:
                options.append("--context")
            if stage == "draft":
                options.extend(["--draft-targets", args.draft_targets])
            if args.ridge is not None:
                options.extend(["--ridge", str(args.ridge)])
            if args.caution is not None:
                options.extend(["--caution", str(args.caution)])
            elif stage == "battle" and margin is not None:
                options.extend(["--caution", "0.35"])
        for option in ("epochs", "lr"):
            if (value := getattr(args, option)) is not None:
                options.extend(["--" + option, str(value)])
        improve.main([*files, "--init", str(best), "--cache", str(args.cache), "--device", args.device, *options,
                      "--output", str(path / "candidate.pt"), "--seed", str(start)])
    except improve.NoImprovement as exc:
        return str(exc)


def qualifies(head, reference, control, *, panel=False):
    # Approximate one-sided screen, clustered by common game seed. Also compare
    # both policies against an independent sparring partner on identical seeds.
    if any(r["errors"] or r["pairs"] < 100 for r in (head, reference, control)):
        return False
    return (head["score"] >= .52 and head["score"] - 1.96 * head["paired_standard_error"] > .5
            and (panel or reference["score"] >= control["score"] - .02))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--engine", type=Path)
    p.add_argument("--vanilla", type=Path)
    p.add_argument("--public-key", type=Path)
    p.add_argument("--init", type=Path, required=True)
    fixed = p.add_mutually_exclusive_group()
    fixed.add_argument("--fixed-opening", type=Path, help="keep this opening policy when improving battle")
    fixed.add_argument("--fixed-battle", type=Path, help="keep this battle policy when improving round zero")
    p.add_argument("--candidate", type=Path, help="evaluate an existing checkpoint without sampling or training")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="optimizer device (arena defaults to CPU)")
    p.add_argument("--arena-device", default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--finish-search", action="store_true",
                   help="use bounded finishes for all full-view seats in greedy evaluations")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--games", type=int, default=512, help="per iteration, half mirror, half vs anchor")
    p.add_argument("--stages", nargs="+", choices=STAGES, help="one paired intervention round per stage")
    p.add_argument("--cache", type=Path, help="full-view rehearsal cache for --stages")
    p.add_argument("--trials", type=int, default=4096, help="trial pairs per stage")
    p.add_argument("--processes", type=int, default=1, help="parallel CPU collectors and evaluators")
    p.add_argument("--draft-targets", choices=DRAFT_TARGETS, default="all")
    p.add_argument("--context", action=argparse.BooleanOptionalAction,
                   help="use the incumbent's frozen representation for paired effect estimates")
    p.add_argument("--preference-weight", type=float, help="learn paired preferences directly instead of fitting effects")
    p.add_argument("--epochs", type=int, help="epochs per paired update")
    p.add_argument("--lr", type=float, help="learning rate for paired updates")
    p.add_argument("--ridge", type=float, help="regularization for paired action effects")
    p.add_argument("--caution", type=float, help="uncertainty penalty for paired action effects")
    p.add_argument("--sites", type=int, default=1, help="share an original game across opening, draft or battle trials")
    p.add_argument("--close-margin", type=float, help="compare close alternatives within this logit gap")
    p.add_argument("--followup-margin", type=float, help="branch once more on the next choice in the same turn")
    p.add_argument("--random-trials", type=int, default=0, help="reserve part of --trials for unrestricted exploration")
    p.add_argument("--retest-pairs", type=int, help="fresh pairs to confirm a promotion (500 for --stages)")
    p.add_argument("--pairs", type=int, default=100, help="per evaluation; below 100 disables promotion")
    p.add_argument("--anchor", default="baseline", help="fixed opponent, e.g. v24:/path/to/model.onnx")
    p.add_argument("--history", type=Path, action="append", default=[], help="earlier champions for retests")
    p.add_argument("--field-opponent", action="append", default=[], metavar="POLICY",
                   help="additional fixed public-view opponent, evaluated only in the retest")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, required=True, help="first fresh seed, outside all earlier runs")
    a = p.parse_args()
    if a.preference_weight is not None:
        if not a.stages or not 0 < a.preference_weight < math.inf:
            p.error("--preference-weight requires --stages and a finite positive number")
        if a.context or a.ridge is not None or a.caution is not None or a.draft_targets != "all":
            p.error("preference updates do not use the regression teacher")
    if a.epochs is not None and (not a.stages or a.epochs < 1):
        p.error("--epochs requires --stages and a positive count")
    if a.lr is not None and (not a.stages or not 0 < a.lr < math.inf):
        p.error("--lr requires --stages and a finite positive number")
    if a.draft_targets != "all" and "draft" not in (a.stages or ()):
        p.error("--draft-targets requires a draft stage")
    if not 1 <= a.processes <= 64:
        p.error("--processes must be between 1 and 64")
    if a.ridge is not None and not (a.stages and 0 < a.ridge < math.inf):
        p.error("--ridge requires --stages and a finite positive number")
    if a.caution is not None and not (a.stages and 0 <= a.caution < math.inf):
        p.error("--caution requires --stages and a finite nonnegative number")
    if a.sites < 1 or (a.sites > 1 and not set(MULTI_SITE).intersection(a.stages or ())):
        p.error("--sites needs a positive count and opening, draft or battle trials for multiple points")
    for gap in (a.close_margin, a.followup_margin):
        if gap is not None and (not a.stages or not 0 < gap < math.inf):
            p.error("decision margins require --stages and a positive finite number")
    if a.followup_margin is not None and "battle" not in a.stages:
        p.error("--followup-margin requires a battle stage")
    if a.random_trials and (a.close_margin is None or not 0 < a.random_trials <= a.trials - 4):
        p.error("--random-trials requires --close-margin and at least four focused trials")
    best = a.init.resolve(strict=True)
    import torch
    initial = torch.load(best, map_location="meta", weights_only=True)
    full = initial.get("opponent_view") == "full"
    if a.finish_search and not full:
        p.error("--finish-search needs a full-view model")
    a.engine = a.engine or a.game / "target/release/gtn-server"
    partner = a.fixed_opening or a.fixed_battle
    if partner:
        if not a.candidate and not a.stages:
            p.error("fixed partners require --stages or --candidate")
        if any((s == "battle") != bool(a.fixed_opening) for s in a.stages or ()):
            p.error("cannot update a stage that is fixed")
        meta = torch.load(partner, map_location="meta", weights_only=True)
        if (meta["fingerprint"] != initial["fingerprint"]
                or meta.get("opponent_view", "public") != initial.get("opponent_view", "public")):
            p.error("fixed policy has incompatible rules or opponent view")
    if a.stages:
        if a.candidate or not full or not a.cache or a.trials < 4 or a.rounds != 1:
            p.error("--stages needs a full policy, --cache and at least 4 trials; list stages in order")
        info = json.loads((a.cache / "manifest.json").read_text())
        if info.get("opponent_view") != "full" or info["fingerprint"] != initial["fingerprint"]:
            p.error("rehearsal cache does not match the policy")
        a.rounds = len(a.stages)
    history = list(dict.fromkeys(path.resolve(strict=True) for path in a.history))
    a.field_opponent = list(dict.fromkeys(a.field_opponent))
    if a.anchor in a.field_opponent:
        p.error("do not duplicate the anchor in --field-opponent")
    digests = set()
    for old in history:
        meta = torch.load(old, map_location="meta", weights_only=True)
        if (meta["fingerprint"] != initial["fingerprint"] or meta["digest"] == initial["digest"]
                or meta.get("opponent_view", "public") != initial.get("opponent_view", "public")):
            p.error("history must contain different policies with the same rules and view")
        if meta["digest"] in digests:
            p.error("repeated history weights")
        digests.add(meta["digest"])
    if a.retest_pairs is None:
        a.retest_pairs = 500 if a.stages or history or a.field_opponent else 0
    if (a.stages or history or a.field_opponent or a.retest_pairs) and a.retest_pairs < 100:
        p.error("a confirmation requires at least 100 fresh pairs")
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
    train_seeds = a.trials if a.stages else (0 if a.candidate else a.games)
    stride = train_seeds + 2 * (a.pairs + a.retest_pairs)
    if not ((a.candidate or train_seeds >= 4) and 0 < a.pairs and a.rounds > 0 and 1 <= a.batch <= 256
            and 1 <= a.workers <= 64 and 0 <= a.seed and a.seed + stride * a.rounds <= 2**64):
        p.error("invalid game, batch or seed range")
    a.dir.mkdir(parents=True, exist_ok=False)
    for n in range(a.rounds):
        path = a.dir / f"{n:03d}"
        path.mkdir()
        start = a.seed + n * stride
        # One historical teacher may steer the trials. Sample a wider held-out
        # field for the retest, without growing evaluation cost every round.
        rivals = random.Random(start).sample(history, min(3, len(history)))
        prior = rivals[0] if rivals else None
        panel = bool(a.retest_pairs and (rivals or a.field_opponent))
        result = dict(round=n, parent=str(best), next_seed=start + stride)
        if a.finish_search:
            result["finish_search"] = True
        if prior:
            result["prior"] = str(prior)

        def play(label, one, two, seed, games=None, mirror=False, *, pairs=a.pairs, equal=False, reference=None):
            view = ("both" if equal else "a") if full else "none"
            args = argparse.Namespace(
                game=a.game, engine=a.engine,
                vanilla=a.vanilla, public_key=a.public_key, device=a.arena_device,
                seed=seed, workers=a.workers, batch=a.batch, games=games, pairs=pairs,
                processes=a.processes if a.arena_device == "cpu" else 1,
                view=view, finish=view if a.finish_search and not games else "none",
                policy_a=lineup(a, one), policy_b=lineup(a, two) if equal else str(two),
                reference_a=lineup(a, reference) if reference else None,
                share_seats=bool(equal and a.fixed_opening and not reference and not games),
                sample_a=bool(games), sample_b=mirror, by_seed=not games and panel,
                output=(path / f"{label}.jsonl.gz") if games else None)
            report = run(args)
            (path / f"{label}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if report["errors"]:
                raise RuntimeError(f"incomplete games in {label}; no promotion")
            return report

        candidate = a.candidate or path / "candidate.pt"
        if a.stages:
            result["stage"] = a.stages[n]
            reason = paired_candidate(a, best, prior, a.stages[n], start, path)
            if reason:
                result["skipped"] = reason
        elif train_seeds:
            half = train_seeds // 2
            play("mirror", best, best, start, half, mirror=True)
            play("mixed", best, a.anchor, start + half, train_seeds - half)
            subprocess.run([sys.executable, "-m", "gtn_ai.p3.train", str(path / "mirror.jsonl.gz"),
                            str(path / "mixed.jsonl.gz"), "--cache", str(path / "cache"),
                            "--objective", "ppo", "--init", str(best), "--output", str(candidate),
                            "--device", a.device, "--seed", str(start)], check=True)
        def paired(label, control, opponent, seed, **opts):
            # Battle-only changes share the entire opening and often play
            # identically until late in the match. Avoid replaying that work.
            if a.fixed_opening:
                new = play(label, candidate, opponent, seed, reference=best, **opts)
                old = new["matched"]["reference"]
                (path / f"{control}.json").write_text(json.dumps(old, indent=2), encoding="utf-8")
            else:
                new = play(label, candidate, opponent, seed, **opts)
                old = play(control, best, opponent, seed, **opts)
            return new, old

        def screen(prefix, held, pairs):
            head = play(prefix + "head", candidate, best, held, pairs=pairs, equal=True)
            anchor, control = paired(prefix + "anchor", prefix + "control", a.anchor, held + pairs, pairs=pairs)
            result.update({prefix + k: r["score"] for k, r in
                           (("score", head), ("anchor", anchor), ("control", control))})
            return qualifies(head, anchor, control, panel=panel), control, anchor

        held = start + train_seeds
        passed = False
        if "skipped" not in result:
            passed, _, _ = screen("", held, a.pairs)
        # An incumbent can be a bad proxy for the intended field. Keep this
        # evaluation independent of head-to-head screening when requested.
        inspect = panel and bool(a.candidate or a.field_opponent) and "skipped" not in result
        if a.retest_pairs and (passed or inspect):
            held += 2 * a.pairs
            confirmed, control, anchor = screen("retest-", held, a.retest_pairs)
            passed = passed and confirmed
            if panel and (passed or inspect):
                matches = [("anchor", control, anchor)]
                for family, opponents in (("history", rivals), ("field", a.field_opponent)):
                    for i, opponent in enumerate(opponents):
                        tag = family if i == 0 else f"{family}-{i}"
                        opts = dict(pairs=a.retest_pairs, equal=family == "history")
                        seed = held + a.retest_pairs
                        new, old = paired(tag, tag + "-control", opponent, seed, **opts)
                        result.update({tag: new["score"], tag + "_control": old["score"]})
                        matches.append((family, old, new))
                report = result["panel"] = compare(matches)
                intervals = report["family_intervals"]
                # A gain against history must not hide a clear field loss.
                field_ok = "field" not in intervals or intervals["field"][1] >= 0
                passed = passed and field_ok and report["change"] >= -.02 and report["interval"][1] >= 0
                if not passed:
                    result["gains_to_review"] = [group for group, (low, _) in intervals.items() if low > 0]
        if passed:
            history.append(best)
            best = candidate.resolve()
        result.update(promoted=passed, incumbent=str(best))
        if partner:
            result["lineup"] = lineup(a, best)
        (path / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
