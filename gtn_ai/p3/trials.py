"""Paired interventions with an optional second decision in the same turn."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from .arena import Episode, partitions, run
from .features import SCORE_TOLERANCE, greedy_index, move_key, opponent_view
from .positions import lineup, snapshot

STAGES = ("opening", "draft", "mulligan", "edit", "battle")
MULTI_SITE = ("opening", "draft", "battle", "mulligan")
WHOLE_MENU = ("opening_menu", "draft_menu")
CONTRASTS = {"exchange": "mulligan", "sequence": "battle", "response": "battle", "end_turn": "battle",
             "equipment": "battle", "opening_menu": "opening", "draft_menu": "draft", "first_mana": "draft",
             "draft_reroll": "draft", "reroll_opening_event": "opening"}
DRAFT_TARGETS = ("all", "cards", "tested", "budget")


def stage(row):
    obs = row["observation"]
    if obs["round"]:
        return "battle"
    kind = row["legal_actions"][0]["kind"]
    return {"select_opening_event": "opening", "draft_pick": "draft",
            "mulligan_submit": "mulligan"}.get(kind, "edit")


def challenger(row, logits, chosen, margin):
    """Find the runner-up among moves distinguishable by the policy."""
    if logits is None:
        raise ValueError("close decisions require a neural policy in seat A")

    # Ignore identical copies in different slots, with the same tie-breaking
    # tolerance as the exported policy. Only encode the contenders.
    cutoff = logits[chosen] - margin - SCORE_TOLERANCE
    remaining = list(logits)
    remaining[chosen] = -math.inf
    if max(remaining) < cutoff:
        return None
    original = move_key(row, chosen)
    while max(remaining) >= cutoff:
        i = greedy_index(remaining)
        if move_key(row, i) != original:
            return i
        remaining[i] = -math.inf
    return None


class Trial(Episode):
    """A pair uses the same seed, same seats and same policies, unlike a match evaluation."""

    def __init__(self, seed, phase, emit, margin=None, followup=None, sites=1, contrast=None, rate=1.,
                 positions=None, proposer=None, continuation=False, random_seats=(), uniform_sites=False):
        super().__init__(seed, seed % 2)
        self.phase, self.emit, self.margin = phase, emit, margin
        self.contrast, self.rate = contrast, rate
        self.shared_checkpoint = contrast == "exchange" or contrast in WHOLE_MENU
        self.positions = positions
        self.proposer = proposer
        self.suggestion = None
        self.continuation, self.alternate = continuation, False
        self.timeline, self.starts = [], []
        self.deals = {} if continuation and phase == "draft" else None
        # Random opening policies draw in Python. The Rust checkpoint
        # covers the engine only, so keep their pre-choice states alongside it.
        self.random_states = {i: self.rng[i].getstate() for i in random_seats}
        self.saved_states = []
        self.probe = random.Random(f"intervention/{phase}/{seed}")
        if uniform_sites and (phase not in MULTI_SITE or phase == "mulligan"):
            raise ValueError("uniform sites require opening, draft or battle trials")
        # Drawing a replacement must not change which later moves are proposed.
        self.reservoir = random.Random(f"sites/{seed}") if uniform_sites else None
        self.eligible = 0
        self.skip = self.draft_points = None
        self.visited = 0
        self.samples, self.replays = [], []
        self.sites, self.followup = sites, followup
        self.point, self.arm = None, "control"
        self.last_slot = None
        self.restoring = self.next_choice = False

    @property
    def sample(self):
        return self.samples[self.last_slot if self.point is None else self.point]

    def contrast_action(self, actions, index, logits):
        # Pair actual use with passing in the same response window, or an
        # actual pick/play with redrawing or ending the turn.
        if logits is None:
            raise ValueError("contrasts require a neural policy in seat A")
        if self.contrast == "response":
            default = next((i for i, a in enumerate(actions)
                            if a["kind"] == "respond" and a["payload"].get("hand_slot") is None), None)
        else:
            default = next((i for i, a in enumerate(actions) if a["kind"] == self.contrast), None)
        if default is None:
            return None
        if index != default:
            return default if self.rate == 1 or self.probe.random() < self.rate else None
        scores = list(logits)
        scores[index] = -math.inf
        return greedy_index(scores)

    def eligible_root(self, row):
        scan = self.reservoir is not None or (not self.next_choice and len(self.samples) < self.sites)
        return self.point is None and scan and stage(row) == self.phase

    def alternative(self, row, index, logits):
        if self.proposer is not None:
            suggestion, self.suggestion = self.suggestion, None
            if suggestion is None:
                raise RuntimeError("missing batched trial proposal")
            if suggestion == index or move_key(row, suggestion) == move_key(row, index):
                return None
            return suggestion
        if self.contrast == "exchange":
            # Every legal single-slot toggle shares the same pre-draw checkpoint.
            from .mulligan import neighbors
            offers = neighbors(row, index)
            self.variants = self.probe.sample(offers, min(self.sites, len(offers)))
            return self.variants[0] if self.variants else None
        if self.contrast in WHOLE_MENU:
            # One uniformly sampled offer, every alternative from the same
            # checkpoint. A reroll is a legal choice on equal footing.
            self.variants = [i for i in range(len(row["legal_actions"])) if i != index]
            return self.variants[0] if self.variants else None
        if self.contrast == "first_mana":
            from .composition import first_mana
            if logits is None:
                raise ValueError("first-mana comparisons require policy scores")
            if self.rate < 1 and self.probe.random() >= self.rate:
                return None
            paid = [first_mana(row["observation"]["self"], a) for a in row["legal_actions"]]
            # Redrawing is one way to decline the offer. Preserve the policy's
            # own ranking on each side of the comparison.
            pool = [i for i, v in enumerate(paid) if v != paid[index]]
            return pool[greedy_index([logits[i] for i in pool])] if pool else None
        if self.contrast == "equipment":
            if (row["observation"].get("pending") or {}).get("choice_type") != "choose_equipment":
                return None
            # Sample physical slots, including differently aged copies of the same card.
            slots = [i for i, a in enumerate(row["legal_actions"])
                     if a["kind"] == "select_choice" and "candidate_slot" in a["payload"]]
            if index not in slots or len(slots) < 2 or (self.rate < 1 and self.probe.random() >= self.rate):
                return None
            slots.remove(index)
            return self.probe.choice(slots)
        if self.contrast == "sequence":
            from .sequence import alternatives
            if self.rate < 1 and self.probe.random() >= self.rate:
                return None
            choices = alternatives(row, logits, index)
            return self.probe.choice(choices) if choices else None
        if self.contrast:
            return self.contrast_action(row["legal_actions"], index, logits)
        # Choose positions without looking at any later menus or outcomes.
        if self.phase == "draft" and self.reservoir is None:
            if self.draft_points is None:
                me = row["observation"]["self"]
                # A reroll consumes a decision but does not advance the pick.
                n = max(1, me["draft_target"] - len(me["draft_picks"]) + me["rerolls"])
                self.draft_points = sorted(self.probe.sample(range(n), min(n, self.sites)), reverse=True)
            self.visited += 1
            if not self.draft_points or self.visited <= self.draft_points[-1]:
                return None
        elif self.phase == "battle" and self.reservoir is None:
            if self.skip is None:
                mean = 5 if self.margin is not None else 9
                self.skip = int(self.probe.expovariate(1 / mean))
            if self.skip:
                self.skip -= 1
                return None
        if self.margin is not None:
            alt = challenger(row, logits, index, self.margin)
        else:
            alt = self.probe.randrange(len(row["legal_actions"]) - 1)
            alt += int(alt >= index)
        if alt is not None:
            self.skip = None
            if self.draft_points:
                self.draft_points.pop()
        return alt

    def verify(self, sample, row, policy, index):
        if (index != sample["original"] or policy != sample["policy"] or
                any(sample[k] != row[k] for k in ("seat", "observation", "legal_actions"))):
            raise ValueError(f"checkpoint mismatch for {self.seed}")

    def follow(self, row, policy, index, logits):
        # Give both first moves the same search budget. A counter window
        # belongs to the opponent and never supplies a training target.
        branch = self.sample.get("followups", {}).get(self.arm)
        if branch is not None:
            self.verify(branch, row, policy, index)
            return branch["other"]
        before, after = self.sample["observation"], row["observation"]
        if any(after[k] != before[k] for k in ("round", "current_player")):
            return index
        alt = challenger(row, logits, index, self.followup)
        if alt is not None:
            self.sample.setdefault("followups", {})[self.arm] = dict(
                row, seed=self.seed, stage=self.phase, policy=policy, original=index, other=alt)
        return index

    def checkpoint_slot(self):
        self.eligible += 1
        if len(self.samples) < self.sites:
            return len(self.samples)
        # Algorithm R. Replace both the Rust checkpoint and its position index.
        slot = self.reservoir.randrange(self.eligible)
        return slot if slot < self.sites else None

    def record(self, row, policy, index, logp, value, keep, logits=None):
        slot = None
        if self.restoring:
            self.verify(self.sample, row, policy, index)
            self.restoring = False
            self.next_choice = self.followup is not None
            index = self.sample["original" if self.arm in ("control", "rival_control") else "other"]
        elif self.side(row) == 0:
            scan = self.eligible_root(row)
            if self.next_choice:
                self.next_choice = False
                index = self.follow(row, policy, index, logits)
            if scan:
                alt = self.alternative(row, index, logits)
                if alt is not None:
                    if opponent_view(row["observation"]) != "full":
                        raise ValueError("trial seat does not have the requested opponent view")
                    slot = self.checkpoint_slot()
                    if slot is not None:
                        sample = dict(row, seed=self.seed, stage=self.phase, policy=policy, original=index, other=alt)
                        if self.shared_checkpoint:
                            self.samples = [dict(sample, other=i) for i in self.variants]
                            self.starts = [0] * len(self.samples)
                        else:
                            self.samples[slot:slot + 1] = [sample]
                        self.last_slot = slot
                        self.next_choice = self.followup is not None
        if (self.positions is not None or self.deals is not None) and self.side(row) == 0:
            if self.contrast == "exchange" and not self.alternate:
                if stage(row) == "mulligan":
                    self.timeline.append(snapshot(row["observation"], mulligan=True))
                # Keep a short continuation for the value estimator, starting
                # with the pre-draw decision and including up to eight actions.
                elif row["observation"]["round"] and self.samples and len(self.timeline) < 9:
                    self.timeline.append(snapshot(row["observation"]))
            elif self.phase == "draft" and stage(row) == "mulligan":
                self.timeline.append(lineup(row["observation"]))
            elif self.phase == "battle" and not self.alternate and row["observation"]["round"]:
                if slot is not None:
                    self.starts[slot:slot + 1] = [len(self.timeline)]
                self.timeline.append(snapshot(row["observation"]))
        if self.random_states and self.point is None and not row["observation"]["round"]:
            if slot is not None:
                self.saved_states[slot:slot + 1] = [self.random_states.copy()]
            actor = self.side(row)
            if actor in self.random_states:
                self.random_states[actor] = self.rng[actor].getstate()
        action = super().record(row, policy, index, logp, value, False)
        return {"save": action, "point": slot} if slot is not None else action

    def finish_trace(self, score):
        if self.phase == "draft":
            if len(self.timeline) != 1:
                raise ValueError("expected one opening hand per draft continuation")
            deal = self.timeline.pop()
            if self.deals is not None:
                key = None if self.arm == "rival_control" else self.point
                if self.alternate and self.deals[key] != deal:
                    raise ValueError("opponent continuation changed the opening deal")
                self.deals[key] = deal
            line = (self.seed, self.point, score, deal)
        else:
            starts = self.starts if self.point is None else []
            line = (self.seed, self.point, score, starts, self.timeline)
        if self.positions is not None and not self.alternate:
            self.positions.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.timeline.clear()

    def finish(self, winner, stream):
        score = super().finish(winner, stream)
        if self.deals is not None or (self.positions is not None and not self.alternate):
            self.finish_trace(score)
        if not self.samples:
            return score
        if self.point is None:
            # Every point lies on this unmodified line. Reuse its outcome,
            # never collect extra roots on a counterfactual continuation.
            for i, row in reversed(list(enumerate(self.samples))):
                row["control"] = score
                if self.continuation:
                    self.replays.append((i, "rival_treatment"))
                    # Draft and exchange checkpoints share a single unchanged line
                    # up to turn one. Battle continuations start at different turns.
                    if not i or self.phase == "battle":
                        self.replays.append((i, "rival_control"))
                self.replays.append((i, "treatment"))
                branch = row.get("followups", {}).get("control")
                if branch is not None:
                    branch["control"] = score
                    self.replays.append((i, "control"))
        else:
            branch = self.sample.get("followups", {}).get(self.arm)
            if self.restoring or (branch is not None and self.next_choice):
                raise ValueError(f"missing replay decision for {self.seed}")
            if self.arm not in self.sample:
                if self.arm == "rival_control" and self.phase != "battle":
                    for sample in self.samples:
                        sample[self.arm] = score
                else:
                    self.sample[self.arm] = score
                if branch is not None:
                    branch["control"] = score
                    self.replays.append((self.point, self.arm))
            else:
                branch["treatment"] = score
        if self.replays:
            self.point, self.arm = self.replays.pop()
            self.alternate = self.arm.startswith("rival_")
            self.restoring = True
        else:
            if self.reservoir is not None:
                for row in self.samples:
                    row["eligible_sites"] = self.eligible
            self.emit(self.samples)
        return score

    def resume(self):
        if self.restoring:
            checkpoint = 0 if self.shared_checkpoint else self.point
            if self.saved_states:
                for side, state in self.saved_states[checkpoint].items():
                    self.rng[side].setstate(state)
            return {"resume": True, "point": checkpoint}


def positions_path(path):
    stem = path.name.removesuffix(".gz").removesuffix(".jsonl")
    return path.with_name(stem + ".positions.gz")


def publish(archive, args):
    recorded = getattr(args, "record_positions", False)
    if recorded:
        positions_path(args.output).hardlink_to(positions_path(archive))
    try:
        args.output.hardlink_to(archive)
    except BaseException:
        if recorded:
            positions_path(args.output).unlink()
        raise


def collect(args):
    """Give each process independent games, policy batches and Rust checkpoints."""
    workers = getattr(args, "processes", 1)
    if not 1 <= workers <= 64 or args.trials < 1 or not 0 <= args.seed <= 2**64 - args.trials:
        raise ValueError("invalid process count or trial range")
    workers = min(workers, args.trials)
    if workers == 1:
        return _collect(args)

    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        shards = [part for part, _ in partitions(args, "trials", workers, work)]
        # Spawn is safe even after the parent has initialized a GPU.
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            reports = list(pool.map(_collect, shards))
        merged = reports[0].copy()
        counts = Counter()
        archive = Path(work) / "all.gz"
        # Concatenated gzip members need no decoding or re-encoding. Publish
        # only if every process finished with the requested policies and rules.
        identity = ("policies", "fingerprint", "proposer", "continuation", "require_event", "skip_empty")
        with archive.open("xb") as out:
            for part, report in zip(shards, reports, strict=True):
                if (any(report.get(k) != merged.get(k) for k in identity)
                        or report["seed"] != part.seed or report["next_seed"] != part.seed + part.trials):
                    raise ValueError("inconsistent trial shards")
                for k in ("sampled_games", "compared", "changed_result", "followups",
                          "changed_followup", "games", "decisions", "original_only", "rival_only",
                          "same_direction", "opposite", "eligible_sites", "skipped_event", "skipped_empty"):
                    if k in report:
                        counts[k] += report[k]
                with part.output.open("rb") as source:
                    shutil.copyfileobj(source, out)
        if getattr(args, "record_positions", False):
            with positions_path(archive).open("xb") as out:
                for part in shards:
                    with positions_path(part.output).open("rb") as source:
                        shutil.copyfileobj(source, out)
        publish(archive, args)
        return dict(merged, **counts, next_seed=args.seed + args.trials, processes=workers)


def _collect(args):
    counts = Counter()
    events = frozenset(getattr(args, "require_event", ()) or ())
    empty = getattr(args, "skip_empty", False)
    if events and (args.stage == "opening" or "" in events):
        raise ValueError("filter by selected opening event only after event selection")
    if empty and args.stage == "battle":
        raise ValueError("cannot skip unfinished battle trials")

    def discard(ep, row):
        # Never censor a sampled site or choose by a later result. The filter
        # only reads the actor's selected event, before any intervention.
        if ep.samples:
            return False
        obs = row["observation"]
        if events and ep.side(row) == 0:
            event = (obs["self"].get("opening_event") or {}).get("id")
            if obs["round"]:
                event = obs["opening_events"][row["seat"]]
            if event is not None and event not in events:
                counts["skipped_event"] += 1
                return True
        if empty and obs["round"]:
            counts["skipped_empty"] += 1
            return True
        return False

    margin = getattr(args, "close_margin", None)
    followup = getattr(args, "followup_margin", None)
    if any(x is not None and not 0 < x < math.inf for x in (margin, followup)):
        raise ValueError("decision margins must be positive and finite")
    if followup is not None and args.stage != "battle":
        raise ValueError("a same-turn follow-up requires a battle decision")

    contrast = getattr(args, "contrast", None)
    rate = getattr(args, "contrast_rate", 1.)
    if contrast and (CONTRASTS.get(contrast) != args.stage or margin is not None):
        raise ValueError("contrast requires the matching stage and no close margin")
    if not 0 <= rate <= 1 or (rate != 1 and not contrast):
        raise ValueError("contrast rate requires a contrast and a probability in [0,1]")
    proposer = None
    if getattr(args, "proposer", None):
        if margin is not None or contrast:
            raise ValueError("use only one way to propose alternatives")
        from .model import load_policy

        proposer = load_policy(args.proposer)
        if proposer.opponent_view != "full":
            raise ValueError("a proposed move requires a full-view policy")
    continuation = getattr(args, "continuation_b", None)
    if continuation is not None:
        if not continuation or followup is not None or (args.stage not in ("draft", "battle") and contrast != "exchange"):
            raise ValueError("continuation comparisons require draft, exchange or one-step battle trials")
    recorded = getattr(args, "record_positions", False)
    if recorded and ((args.stage not in ("battle", "draft") and contrast != "exchange") or followup is not None):
        raise ValueError("position targets require draft, exchange or battle trials without follow-ups")
    sites = getattr(args, "sites", 1)
    uniform = contrast in WHOLE_MENU or getattr(args, "uniform_sites", False)
    if args.stage == "mulligan" and ((sites > 1 and contrast != "exchange") or uniform or rate != 1):
        raise ValueError("use --contrast exchange for multiple swaps, sampled uniformly at the only mulligan")
    if contrast in WHOLE_MENU and (sites != 1 or rate != 1):
        raise ValueError("an entire offer requires one uniform site at full sampling rate")
    if sites < 1 or (sites > 1 and args.stage not in MULTI_SITE):
        raise ValueError("multiple checkpoints require opening, draft or battle trials")

    def propose(episodes, batch):
        # A checkpoint restore and both continuations must keep the policy
        # that generated them. Score only new comparison sites on seat A.
        ready = [(ep, row) for ep, row in zip(episodes, batch, strict=True)
                 if ep is not None and "observation" in row and ep.side(row) == 0 and ep.eligible_root(row)]
        if ready:
            offers = proposer.predict([row for _, row in ready])
            for (ep, _), (logits, _) in zip(ready, offers, strict=True):
                ep.suggestion = greedy_index(logits)

    def emit(rows):
        counts["sampled_games"] += 1
        if uniform:
            counts["eligible_sites"] += rows[0]["eligible_sites"]
        for row in rows:
            counts["compared"] += 1
            counts["changed_result"] += int(row["treatment"] != row["control"])
            if continuation:
                diff = row["treatment"] - row["control"]
                other = row["rival_treatment"] - row["rival_control"]
                counts["original_only"] += int(diff != 0 and other == 0)
                counts["rival_only"] += int(diff == 0 and other != 0)
                counts["same_direction"] += int(diff * other > 0)
                counts["opposite"] += int(diff * other < 0)
            for child in row.get("followups", {}).values():
                counts["followups"] += 1
                counts["changed_followup"] += int(child["treatment"] != child["control"])
        packet = rows[0] if len(rows) == 1 else {"seed": rows[0]["seed"], "sites": rows}
        out.write(json.dumps(packet, ensure_ascii=False, separators=(",", ":")) + "\n")

    cfg = argparse.Namespace(**vars(args))
    cfg.output, cfg.games, cfg.workers, cfg.batch = None, args.trials, 1, 64
    cfg.checkpoint = sites
    cfg.view, cfg.sample_a, cfg.sample_b, cfg.device = "a", False, False, "cpu"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        archive = Path(work) / "trials.gz"
        trace = (gzip.open(positions_path(archive), "xt", encoding="utf-8", compresslevel=1)
                 if recorded else nullcontext())
        with gzip.open(archive, "xt", encoding="utf-8", compresslevel=2) as out, trace as positions:
            random_seats = [i for i, name in enumerate((cfg.policy_a, cfg.policy_b))
                            if args.stage in ("opening", "draft")
                            and (name == "random-draft" or name.startswith("v24-random:"))]
            jobs = (Trial(seed, args.stage, emit, margin, followup, sites, contrast, rate, positions,
                          proposer, bool(continuation), random_seats, uniform_sites=uniform)
                    for seed in range(args.seed, args.seed + args.trials))
            report = run(cfg, jobs=jobs, continuation=continuation, prepare=propose if proposer is not None else None,
                         discard=discard if events or empty else None)
        if continuation:
            counts["continuation"] = report["continuation"]
        kept = args.trials - counts["skipped_event"] - counts["skipped_empty"]
        expected = kept + counts["compared"] + counts["followups"]
        if continuation:
            controls = counts["compared"] if args.stage == "battle" else counts["sampled_games"]
            expected += controls + counts["compared"]
        if report["errors"] or report["games"] != expected:
            raise RuntimeError(f"discard incomplete trials: {report['errors'][:3]}")
        publish(archive, args)
    if events:
        counts["require_event"] = sorted(events)
    if empty:
        counts["skip_empty"] = True
    if recorded:
        counts["record_positions"] = True
    if getattr(args, "align_draft", False):
        counts["align_draft"] = True
    if proposer is not None:
        counts["proposer"] = proposer.digest
    if uniform:
        counts["uniform_sites"] = True
    return dict(counts, contrast=contrast, contrast_rate=rate, games=report["games"], decisions=report["decisions"],
                stage=args.stage, seed=args.seed, sites=sites, close_margin=margin, followup_margin=followup,
                next_seed=args.seed + args.trials, policies=report["policies"],
                fingerprint=report["fingerprint"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("game", "engine", "vanilla", "public-key"):
        cli.add_argument("--" + name, type=Path, required=name in ("game", "engine"))
    cli.add_argument("--policy-a", default="baseline")
    cli.add_argument("--policy-b", default="baseline")
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--trials", type=int, required=True)
    cli.add_argument("--processes", type=int, default=1, help="independent CPU collectors, 1 to 64")
    cli.add_argument("--stage", choices=STAGES, required=True)
    cli.add_argument("--require-event", action="append", metavar="ID",
                     help="keep starts where A selected one of these events, repeatable after opening")
    cli.add_argument("--skip-empty", action="store_true",
                     help="discard starts with no sampled pre-battle decisions when combat begins")
    cli.add_argument("--sites", type=int, default=1, help="maximum interventions sharing an original game")
    cli.add_argument("--uniform-sites", action="store_true",
                     help="sample eligible decisions uniformly across the selected phase of each game")
    cli.add_argument("--close-margin", type=float, help="compare distinct top moves within this logit gap")
    cli.add_argument("--contrast", choices=CONTRASTS, help="compare a complete draft offer, exchanges, targets, plays, reactions, ending or rerolling")
    cli.add_argument("--contrast-rate", type=float, default=1.,
                     help="probability to propose an alternative play or to test passing, ending or rerolling")
    cli.add_argument("--followup-margin", type=float, help="try an alternative next action on both battle lines")
    cli.add_argument("--record-positions", action="store_true",
                     help="save final deals or battle continuations as .positions.gz")
    cli.add_argument("--align-draft", action="store_true",
                     help="pair random draws by seat and offer in opening or draft trials")
    cli.add_argument("--continuation-b",
                     help="play both lines against a second public opponent, switching after setup for draft trials")
    cli.add_argument("--proposer", type=Path,
                     help="compare decisions where another stage checkpoint prefers a different move")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.trials < 1 or not 0 <= args.seed <= 2**64 - args.trials:
        cli.error("invalid seed range")
    if args.output.exists() or (args.record_positions and positions_path(args.output).exists()):
        cli.error("use a new output path")
    print(json.dumps(collect(args)))


if __name__ == "__main__":
    main()
