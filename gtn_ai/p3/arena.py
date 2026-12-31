"""Batched local Rust self-play and paired evaluations, without a server or DB."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from .features import greedy_index

try:
    from orjson import loads as decode_batch
except ImportError:
    decode_batch = json.loads


def unpack_piles(rows, cards):
    """Expand visible cards in worker output order, including after a rewind.

    Only the offline engine may send a dictionary. Stored samples and policies
    always use ordinary schema-v3 observations, also with older engines.
    Policies read cards without mutating them. Intern only the engine's
    static entries, keyed by definition and slot within this worker.
    Customized cards are complete objects and never enter this table.
    """
    for row in rows:
        if not row:
            continue
        if "pile_cards" in row:
            cards.extend((card, {}) for card in row.pop("pile_cards"))
        obs = row.get("observation")
        if not cards or not obs:
            continue
        battle = "deck_count" in obs["self"]
        for side in (obs["self"], obs["opponent"]):
            if battle:
                for zone in ("deck", "discard", "exile"):
                    for entry in side.get(zone, ()):
                        if type(entry["card"]) is int:
                            entry["card"] = cards[entry["card"]][0]
                ordered = ("deck_ordered", "discard_ordered", "exile_ordered", "hand", "revealed_hand")
            else:
                ordered = ("draft_picks", "draft_options")
            for zone in ordered:
                entries = side.get(zone, ())
                for slot, card in enumerate(entries):
                    if type(card) is int:
                        template, slots = cards[card]
                        if slot not in slots:
                            slots[slot] = dict(template, slot=slot)
                        entries[slot] = slots[slot]
    return rows


@contextmanager
def engine(binary: Path, root: Path, vanilla: Path | None = None, public_key: Path | None = None,
           *, require_full=False, checkpoint=False, phase_views=False, align_draft=False, align_events=False,
           fixed_draft=False, opponent_draft=False, compact=False, models_only=False, finish=False, discard=False):
    # Do not pass database paths, service configuration, or signing secrets.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GTN_")}
    env.update(GTN_INSTANCE="dev", TOKIO_WORKER_THREADS="1")
    if compact:
        env["GTN_LAB_PILES"] = "1"
        if models_only:
            env["GTN_LAB_MODELS"] = "1"
    if vanilla:
        env["GTN_VANILLA_MOD"] = str(vanilla.resolve(strict=True))
    if public_key:
        env.update(GTN_MOD_PUBLIC_KEY=str(public_key.resolve(strict=True)), GTN_MOD_REQUIRE_SIGNATURE="1")
    with subprocess.Popen([binary.resolve(strict=True), "--phelren-arena"], cwd=root,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            hello = proc.stdout.readline()
            if not hello:
                raise RuntimeError("Rust arena failed to start. Build gtn-server with --features lab.")
            info = json.loads(hello)
            if info["protocol"] != 1:
                raise ValueError("unknown arena protocol")
            if require_full and not info.get("full_view"):
                raise ValueError("this engine lacks the Phelren opponent view")
            if finish and not info.get("finish_view"):
                raise ValueError("this lab engine lacks full-view finish search")
            if discard and not info.get("discard"):
                raise ValueError("this lab engine cannot discard unneeded trial starts")
            if phase_views and not info.get("opening_view"):
                raise ValueError("this lab engine lacks separate round-zero views")
            if align_draft and not info.get("align_draft"):
                raise ValueError("this lab engine lacks paired draft streams")
            if align_events and not info.get("align_events"):
                raise ValueError("this lab engine lacks paired opening refreshes")
            if fixed_draft and not info.get("fixed_draft"):
                raise ValueError("this lab engine cannot re-deal fixed drafts")
            if opponent_draft and not info.get("opponent_draft"):
                raise ValueError("this lab engine cannot fix one opposing draft")
            if checkpoint and (not info.get("checkpoint") or checkpoint > info.get("max_checkpoints", 1)):
                raise ValueError(f"lab engine must support {int(checkpoint)} checkpoint(s) per game")
            yield proc, info["loadout"]["ruleset_fingerprint"]
        finally:
            proc.stdin.close()
            proc.stdout.close()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.terminate()


@dataclass
class Episode:
    seed: int
    swapped: int
    records: list = field(default_factory=list)
    actions: Counter = field(default_factory=Counter)

    def __post_init__(self):
        self.rng = [random.Random(f"{self.seed}/{i}") for i in range(2)]

    def side(self, row):
        return row["seat"] ^ self.swapped

    def start(self, view, opening=None):
        masks = {"none": 0, "a": 1 << self.swapped, "both": 3}
        start = {"seed": self.seed, "full_view": masks[view]}
        if opening is not None:
            start["opening_view"] = masks[opening]
        return start

    def resume(self):
        return None

    def record(self, row, policy, index, logp, value, keep, logits=None):
        actor = self.side(row)
        action = row["legal_actions"][index]
        self.actions[(actor, action["kind"])] += 1
        if action["kind"] == "mulligan_submit" and action["payload"]["hand_slots"]:
            self.actions[(actor, "swapped_hands")] += 1
        if keep:
            row.update(chosen=index, policy=policy, logp=logp, value=value,
                       episode=f"{self.seed}-{self.swapped}", seed=self.seed)
            self.records.append(row)
        return index

    def finish(self, winner, stream):
        if stream:
            for row in self.records:
                row["outcome"] = 0 if winner < 0 else (1 if winner == row["seat"] else -1)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
                stream.write("\n")
        return 0.5 if winner < 0 else float(winner == self.swapped)


def random_opening(row, rng, default):
    """Control: identical battle policy, uniform picks, no rerolls or mulligan."""
    actions = row["legal_actions"]
    kind = actions[0]["kind"]
    if kind in ("select_opening_event", "draft_pick"):
        candidates = [i for i, a in enumerate(actions) if a["kind"] == kind]
        return rng.choice(candidates), -math.log(len(candidates))
    if kind == "mulligan_submit":
        return next(i for i, a in enumerate(actions) if not a["payload"]["hand_slots"]), 0.
    if kind == "submit_event_sub_choice":
        return 0, 0.
    return default, 0.


def choose(logits, rng, sample):
    if not logits or not all(map(math.isfinite, logits)):
        raise ValueError("empty or nonfinite logits")
    if not sample:
        return greedy_index(logits), 0.
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    i = rng.choices(range(len(weights)), weights=weights)[0]
    return i, logits[i] - peak - math.log(sum(weights))


def report(scores, actions, engines, fingerprint, decisions, elapsed, errors):
    pairs = [sum(s) / 2 for s in scores.values() if len(s) == 2]
    result = dict(policies=engines, fingerprint=fingerprint, pairs=len(pairs), games=sum(map(len, scores.values())),
                  decisions=decisions, decisions_per_second=round(decisions / elapsed, 2),
                  errors=errors, actions=[dict(a) for a in actions])
    if pairs:
        # Cluster by seed: swapped games must not count as independent observations.
        complete = Counter(x for s in scores.values() if len(s) == 2 for x in s)
        result.update(wins=complete[1.], losses=complete[0.], draws=complete[.5],
                      score=sum(pairs) / len(pairs))
        if len(pairs) >= 2:
            result["paired_standard_error"] = statistics.stdev(pairs) / math.sqrt(len(pairs))
    return result


def partitions(args, field, workers, work):
    """Partition whole seeds. Seat swaps, trial branches and fixed decks stay together."""
    count = getattr(args, field)
    for i in range(workers):
        start, end = i * count // workers, (i + 1) * count // workers
        part = argparse.Namespace(**vars(args))
        part.seed, part.processes = args.seed + start, 1
        setattr(part, field, end - start)
        if args.output:
            part.output = Path(work) / f"{i}.gz"
        yield part, slice(start, end)


def _per_seed(args):
    return 1 if args.games or getattr(args, "share_seats", False) else 2


def _counters(args):
    forked = getattr(args, "reference_a", None) or getattr(args, "share_seats", False)
    return [Counter() for _ in range(4 if forked else 2)]


def parallel(args, fixed, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    field = "games" if args.games else "pairs"
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    workdir = tempfile.TemporaryDirectory(dir=args.output.parent) if args.output else nullcontext()
    with workdir as work:
        parts, slices = zip(*partitions(args, field, workers, work))
        decks = (fixed[s] if fixed else None for s in slices)
        scores, counts, decisions = {}, _counters(args), 0
        ids = fp = None
        # Keep inference in each worker. Only per-game scores and counts cross processes.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            for part, result in zip(parts, pool.map(_play, parts, decks), strict=True):
                games, actions, names, rules, n, errors = result
                seeds = range(part.seed, part.seed + getattr(part, field))
                if (errors or len(games) != len(seeds)
                        or any(len(games.get(s, ())) != _per_seed(args) for s in seeds)):
                    raise RuntimeError(f"incomplete arena shard starting at {part.seed}: {errors[:3]}")
                if ids is not None and (ids, fp) != (names, rules):
                    raise ValueError("inconsistent policies or rules between arena workers")
                ids, fp = names, rules
                scores.update(games)
                decisions += n
                for total, source in zip(counts, actions, strict=True):
                    total.update(source)
        if args.output:
            archive = Path(work) / "episodes.gz"
            with archive.open("xb") as out:
                for part in parts:
                    with part.output.open("rb") as source:
                        shutil.copyfileobj(source, out)
            args.output.hardlink_to(archive)
    return scores, counts, ids, fp, decisions, []


def run(args, *, jobs=None, continuation=None, prepare=None, discard=None):
    start = time.monotonic()
    n = args.games or args.pairs
    reference = getattr(args, "reference_a", None)
    mirror = getattr(args, "share_seats", False)
    if discard is not None and jobs is None:
        raise ValueError("cannot discard games in match evaluations")
    if mirror and (reference or args.view == "a" or getattr(args, "opening_view", None) == "a"
                   or getattr(args, "finish", "none") == "a" or getattr(args, "opponent_drafts", None) is not None):
        raise ValueError("shared seats require the same visibility, finish settings and draft setup for both seats")
    if (reference or mirror) and (jobs is not None or args.games or args.output or args.sample_a or args.sample_b):
        raise ValueError("matched policies require greedy swapped evaluation")
    if continuation and (jobs is None or args.output or args.sample_a or args.sample_b or args.view != "a"):
        raise ValueError("opponent continuations require greedy single-view trials")
    finish = getattr(args, "finish", "none")
    if finish != "none" and (jobs is not None or args.output or args.sample_a or args.sample_b
                             or finish not in ("a", "both") or args.view not in (finish, "both")):
        raise ValueError("finish search requires greedy evaluation and full view for every searching seat")
    align = getattr(args, "align_draft", False)
    stage = getattr(args, "stage", None)
    if align and (jobs is None or stage not in ("opening", "draft") or args.view != "a"):
        raise ValueError("aligned draws are for single-seat opening and draft trials only")
    path = getattr(args, "fixed_drafts", None)
    opponent = getattr(args, "opponent_drafts", None)
    if opponent is not None and (path is not None or getattr(args, "shared_opening", False)):
        raise ValueError("use a single opening control")
    fixed = None
    if path is not None or opponent is not None:
        if jobs is not None or args.output or args.games or args.sample_a or args.sample_b:
            raise ValueError("fixed drafts are only for greedy paired evaluation")
        with (opponent or path).open("rb") as file:
            fixed = [decode_batch(line) for line in file]
        if len(fixed) != n:
            raise ValueError("expected one draft record per seed")
        if opponent is not None:
            if not all(isinstance(d, dict) for d in fixed):
                raise ValueError("expected one opposing draft per seed")
        elif any(not isinstance(pair, list) or len(pair) != 2
                 or not all(isinstance(d, dict) for d in pair) for pair in fixed):
            raise ValueError("expected one pair of fixed drafts per seed")
    workers = getattr(args, "processes", 1) if jobs is None else 1
    if not 1 <= workers <= 64:
        raise ValueError("invalid arena process count")
    if workers > 1 and n > 1:
        batch = parallel(args, fixed, min(workers, n))
    else:
        batch = _play(args, fixed, jobs, continuation, prepare, discard)
    scores, counts, identities, fingerprint, decisions, errors = batch
    view = args.view
    opening = getattr(args, "opening_view", None)
    shared_opening = getattr(args, "shared_opening", False)
    elapsed = time.monotonic() - start
    if (reference or mirror) and (errors or len(scores) != n):
        raise RuntimeError(f"incomplete paired games: {errors[:3]}")
    if mirror:
        from .matched import swapped
        scores, counts, shared = swapped(scores, counts, decisions)
        result = report(scores, counts, identities, fingerprint, decisions + shared, elapsed, errors)
        result["shared_decisions"] = shared
        result["simulated_decisions"] = decisions
    elif reference:
        from .matched import summarize
        result = summarize(scores, counts, identities, fingerprint, decisions, elapsed,
                           getattr(args, "by_seed", False), report)
    else:
        result = report(scores, counts, identities[:2], fingerprint, decisions, elapsed, errors)
    if continuation:
        result["continuation"] = identities[2]
    context = dict(seed=args.seed, next_seed=args.seed + n, shared_opening=shared_opening, full_view=view)
    if finish != "none":
        context["finish_search"] = finish
    if opening is not None:
        context["opening_view"] = opening
    if fixed is not None:
        if opponent is not None:
            context["opponent_drafts"] = True
        context["drafts_sha256"] = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()
    result.update(context)
    if reference:
        result["matched"]["reference"].update(context)
    elif getattr(args, "by_seed", False) and not errors:
        result["scores"] = [sum(scores[i]) / 2 for i in range(args.seed, args.seed + n)]
    return result


def _play(args, fixed, jobs=None, continuation=None, prepare=None, discard=None):
    n = args.games or args.pairs
    align = getattr(args, "align_draft", False)
    align_events = align and getattr(args, "stage", None) == "opening"
    path = getattr(args, "fixed_drafts", None)
    opponent = getattr(args, "opponent_drafts", None)
    mirror = getattr(args, "share_seats", False)
    if jobs is None:
        sides = range(_per_seed(args))
        jobs = (Episode(seed, seed % 2 if args.games else side)
                for seed in range(args.seed, args.seed + n) for side in sides)
    size = min(args.batch, n * _per_seed(args))
    episodes = [next(jobs) for _ in range(size)]
    view = args.view
    opening = getattr(args, "opening_view", None)
    if opening is not None and (args.output or args.games or args.sample_a or args.sample_b
                                or getattr(args, "shared_opening", False)):
        raise ValueError("a separate opening view is only for paired greedy policy evaluation")
    if args.output and view == "both":
        raise ValueError("two privileged seats are for matched evaluation only")
    finish = getattr(args, "finish", "none")

    reference = getattr(args, "reference_a", None)
    forked = bool(reference) or mirror
    if forked:
        from .matched import Fork, MatchedPolicies

    def begin(ep):
        if forked:
            ep.fork = Fork()
        command = ep.start(view, opening)
        if finish != "none":
            command["finish_view"] = 3 if finish == "both" else 1 << ep.swapped
        if align:
            command["align_draft"] = True
            if align_events:
                command["align_events"] = True
        if fixed is not None:
            lineup = fixed[ep.seed - args.seed]
            if opponent is not None:
                # B brings its recorded deck to either seat. A drafts afresh.
                command["opponent_draft"] = [ep.swapped ^ 1, lineup]
            else:
                # Keep both lineups and deal fixed. Only the policies swap.
                command["fixed_draft"] = lineup
        return command

    commands = [begin(ep) for ep in episodes]
    record = [args.output is not None, args.output is not None and view != "a"]
    counts = _counters(args)
    scores = defaultdict(list)
    decisions = 0
    errors = []
    names = [args.policy_a, args.policy_b]
    samples = [args.sample_a, args.sample_b]
    if continuation or reference:
        names.append(continuation or reference)
        samples.append(False)

    def controller(ep, side, row):
        # A different public-view policy can finish a saved line for B.
        # No seat, visibility mask, history or game state changes.
        # A draft fork must finish the same draft and mulligan before
        # changing who plays the resulting hand.
        return 2 if continuation and side == 1 and ep.alternate and row["observation"]["round"] else side

    shared_opening = getattr(args, "shared_opening", False)
    if shared_opening and (any(samples) or args.games or args.output):
        raise ValueError("shared opening is only for greedy paired evaluation")
    # A pure model rollout never requests the engine's baseline move. In
    # that case the engine may also intern visible hands and draft choices.
    models_only = not shared_opening and all(
        name not in ("baseline", "random-draft") and not name.startswith(("v24:", "v24-random:"))
        for name in names)
    models, legacy = {}, {}
    with ExitStack() as stack:
        workers = []
        dictionaries = []
        for _ in range(min(args.workers, size)):
            proc, fp = stack.enter_context(engine(args.engine, args.game, args.vanilla, args.public_key,
                                                  require_full=view != "none", phase_views=opening is not None,
                                                  checkpoint=forked or getattr(args, "checkpoint", False),
                                                  align_draft=align,
                                                  align_events=align_events, fixed_draft=path is not None,
                                                  opponent_draft=opponent is not None, compact=True,
                                                  models_only=models_only, finish=finish != "none",
                                                  discard=discard is not None))
            if workers and fp != fingerprint:
                raise ValueError("inconsistent game versions")
            fingerprint = fp
            workers.append(proc)
            dictionaries.append([])
        for name, sample in zip(names, samples):
            if sample and "|" in name:
                raise ValueError("sample from an individual checkpoint for PPO")
            if name.startswith(("v24:", "v24-random:")):
                if sample:
                    raise ValueError("V24 can only be used as a fixed opponent")
                from .legacy import LegacyBattle
                path = name.split(":", 1)[1]
                if path not in legacy:
                    legacy[path] = LegacyBattle(path)
            elif name in ("baseline", "random-draft"):
                if sample:
                    raise ValueError("sample requires a neural policy")
            elif name.startswith("p3-onnx:"):
                from .runtime import OnnxPolicy
                if sample:
                    raise ValueError("use the sampling checkpoint for training")
                if name not in models:
                    model = OnnxPolicy(name.split(":", 1)[1])
                    if model.ruleset_fingerprint != fingerprint:
                        raise ValueError("ONNX and arena rules differ")
                    models[name] = model
            elif name not in models:
                from .model import StagedPolicy, load_policy
                if "|" in name:
                    parts = name.split("|")
                    if len(parts) != 2 or not all(parts):
                        raise ValueError("expected opening.pt|battle.pt")
                    model = StagedPolicy(*(load_policy(p, device=args.device) for p in parts))
                else:
                    model = load_policy(name, device=args.device)
                if model.fingerprint != fingerprint:
                    raise ValueError(f"{name}: model and arena rules differ")
                models[name] = model
        if getattr(args, "contrast", None) == "end_turn":
            actor = models.get(names[0])
            ranker = getattr(getattr(actor, "battle", actor), "ranker", None)
            if ranker is not None and ranker.timing is not None and ranker.sequence is not None:
                ranker.timing.keep_play = True

        def identity(name, sample):
            if name in models:
                return ("" if sample else "greedy:") + models[name].digest
            kind, _, path = name.partition(":")
            return f"{kind}:{legacy[path].digest}" if path else kind

        identities = [identity(name, sample) for name, sample in zip(names, samples)]
        if forked:
            routed = MatchedPolicies(models, names[0], names[1] if mirror else reference, mirror=mirror)
        stream = None
        if args.output:
            stream = stack.enter_context(gzip.open(args.output, "xt", encoding="utf-8", compresslevel=2))
        dropping = set()
        while any(ep is not None for ep in episodes):
            for w, proc in enumerate(workers):
                proc.stdin.write(json.dumps(commands[w::len(workers)]).encode() + b"\n")
                proc.stdin.flush()
            batch = [None] * size
            for w, proc in enumerate(workers):
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"arena worker {w} stopped")
                batch[w::len(workers)] = unpack_piles(decode_batch(line), dictionaries[w])
            if prepare is not None:
                prepare(episodes, batch)
            commands = [None] * size
            predict = defaultdict(list)
            for i, row in enumerate(batch):
                ep = episodes[i]
                if ep is None:
                    continue
                if "error" in row or "winner" in row or (discard is not None and i in dropping):
                    if i in dropping:
                        if row != {"discarded": True}:
                            raise RuntimeError("missing discard acknowledgement")
                        dropping.remove(i)
                    elif "error" in row:
                        errors.append(dict(seed=ep.seed, side=ep.swapped, error=row["error"]))
                    else:
                        score = ep.finish(row["winner"], stream)
                        if finish != "none":
                            for side in (0, 1):
                                if ep.actions[side, "finish_games"] and row["winner"] != (side ^ ep.swapped):
                                    ep.actions[side, "finish_misses"] += 1
                        if forked:
                            score = ep.fork.complete(ep, score, counts)
                            if score is None:
                                commands[i] = {"resume": True, "point": 0}
                                continue
                        else:
                            for (side, action), count in ep.actions.items():
                                counts[side][action] += count
                        scores[ep.seed].append(score)
                        if resume := ep.resume():
                            ep.actions.clear()
                            commands[i] = resume
                            continue
                    episodes[i] = next(jobs, None)
                    if episodes[i]:
                        commands[i] = begin(episodes[i])
                    continue
                if discard is not None and discard(ep, row):
                    commands[i] = {"discard": True}
                    dropping.add(i)
                    continue
                decisions += 1
                side = ep.side(row)
                actor = controller(ep, side, row)
                name = names[actor]
                default = row.pop("baseline", None) if models_only else row.pop("baseline")
                if forked:
                    ep.fork.steps += 1
                    if ep.fork.primary is not None and ep.fork.saved is not None:
                        index = ep.fork.restore(ep, row)
                        commands[i] = ep.record(row, identities[actor], index, 0., 0., False)
                        continue
                    if ep.fork.primary is not None and (mirror or side == 0):
                        name = names[side ^ 1] if mirror else reference
                if "winning_action" in row:
                    index = row["winning_action"]
                    if (finish != "both" and (finish != "a" or side != 0)) or not 0 <= index < len(row["legal_actions"]):
                        raise ValueError("unrequested or invalid winning action")
                    ep.actions[side, "finish_actions"] += 1
                    ep.actions[side, "finish_games"] = 1
                    commands[i] = ep.record(row, identities[actor], index, 0., 0., False)
                elif shared_opening and row["observation"]["round"] == 0:
                    commands[i] = ep.record(row, "baseline", default, 0., 0., False)
                elif name in models:
                    predict[name].append(i)
                else:
                    pick, logp = default, 0.
                    if name.startswith(("v24:", "v24-random:")) and row["observation"]["round"] > 0:
                        # Extended selections use the same safe fallback as the game.
                        if not any("candidate_slots" in a["payload"] for a in row["legal_actions"]):
                            pick = legacy[name.split(":", 1)[1]].pick(row)
                    elif name == "random-draft" or name.startswith("v24-random:"):
                        pick, logp = random_opening(row, ep.rng[side], default)
                    commands[i] = ep.record(row, identities[actor], pick, logp, 0., record[side])
            if forked:
                routed.apply(predict, episodes, batch, commands)
                continue
            for name, slots in predict.items():
                predictions = models[name].predict([batch[i] for i in slots])
                for i, (logits, value) in zip(slots, predictions, strict=True):
                    ep, row = episodes[i], batch[i]
                    side = ep.side(row)
                    if len(logits) != len(row["legal_actions"]) or not math.isfinite(value):
                        raise ValueError("invalid model output")
                    actor = controller(ep, side, row)
                    index, logp = choose(logits, ep.rng[side], samples[actor])
                    commands[i] = ep.record(row, identities[actor], index, logp, value, record[side], logits)
    return scores, counts, identities, fingerprint, decisions, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True, help="Rust checkout root")
    parser.add_argument("--engine", type=Path, help="gtn-server built with --features lab")
    parser.add_argument("--vanilla", type=Path, help="exact training pack, defaults to checkout")
    parser.add_argument("--public-key", type=Path, help="require pack signatures using this public key")
    for side in ("a", "b"):
        parser.add_argument("--policy-" + side, default="baseline",
                            help="baseline, random-draft, v24:ONNX, v24-random:ONNX, p3-onnx:ONNX, P3 .pt or opening.pt|battle.pt")
        parser.add_argument("--sample-" + side, action="store_true", help="sample PPO actions")
    parser.add_argument("--reference-a",
                        help="compare a second greedy P3 policy against the same B, reusing shared play")
    parser.add_argument("--share-seats", action="store_true",
                        help="reuse play before the first disagreement in a symmetric greedy P3 seat swap")
    parser.add_argument("--shared-opening", action="store_true",
                        help="evaluate only battle play, both sides draft and mulligan with baseline")
    fixtures = parser.add_mutually_exclusive_group()
    fixtures.add_argument("--fixed-drafts", type=Path,
                          help="eval JSONL, one pair of {event,cards,edit?} per seed, dealt by the lab")
    fixtures.add_argument("--opponent-drafts", type=Path,
                          help="eval JSONL, one {event,cards,edit?} per seed for B while A drafts normally")
    parser.add_argument("--view", choices=("a", "both", "none"), default="a",
                        help="which policy sees the opponent's cards; both is evaluation-only")
    parser.add_argument("--finish", choices=("a", "both", "none"), default="none",
                        help="try bounded forced finishes on these full-view seats during greedy evaluation")
    parser.add_argument("--opening-view", choices=("a", "both", "none"),
                        help="paired diagnostic only: override --view through the mulligan")
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--pairs", type=int, default=10, help="paired games per seed with seats swapped")
    count.add_argument("--games", type=int, help="single games, distinct seeds for training")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=1, help="Rust simulators per policy process")
    parser.add_argument("--processes", type=int, default=1, help="independent simulators and policy batches")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="new .jsonl.gz, omit to evaluate only")
    parser.add_argument("--by-seed", action="store_true", help="include paired mean scores in seed order")
    args = parser.parse_args()
    if args.by_seed and args.games is not None:
        parser.error("--by-seed requires swapped pairs")
    n = args.games if args.games is not None else args.pairs
    if not (0 <= args.seed and 1 <= n and args.seed + n <= 2**64
            and 1 <= args.batch <= 256 and 1 <= args.workers <= 64 and 1 <= args.processes <= 64):
        parser.error("invalid seed, pairs, batch size or worker count")
    args.engine = args.engine or args.game / "target/release/gtn-server"
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["errors"]:
        sys.exit("Inconclusive: unfinished episodes excluded. Check errors before training.")


if __name__ == "__main__":
    main()
