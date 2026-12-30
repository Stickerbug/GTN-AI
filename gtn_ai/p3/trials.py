"""Paired interventions with an optional second decision in the same turn."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import tempfile
from collections import Counter
from pathlib import Path

from .arena import Episode, run
from .features import SCORE_TOLERANCE, action_features, greedy_index, opponent_view

STAGES = ("opening", "draft", "mulligan", "edit", "battle")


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

    def features(j):
        return sorted(action_features(row["observation"], row["legal_actions"][j]))

    # Ignore identical copies in different slots, with the same tie-breaking
    # tolerance as the exported policy. Only encode the contenders.
    cutoff = logits[chosen] - margin - SCORE_TOLERANCE
    remaining = list(logits)
    remaining[chosen] = -math.inf
    if max(remaining) < cutoff:
        return None
    original = features(chosen)
    while max(remaining) >= cutoff:
        i = greedy_index(remaining)
        if features(i) != original:
            return i
        remaining[i] = -math.inf
    return None


class Trial(Episode):
    """A pair uses the same seed, same seats and same policies, unlike a match evaluation."""

    def __init__(self, seed, phase, emit, margin=None, followup=None):
        super().__init__(seed, seed % 2)
        self.phase, self.emit, self.margin = phase, emit, margin
        self.probe = random.Random(f"intervention/{phase}/{seed}")
        self.skip = None
        self.sample = None
        self.followup = followup
        self.arm = "control"
        self.restoring = self.next_choice = False

    def alternative(self, row, index, logits):
        if self.skip is None:
            # Set the search depth before seeing any later menu or outcome.
            if self.phase == "draft":
                # A reroll consumes a decision but does not advance the pick.
                # Sample the full reachable range up front, even if unused
                # rerolls leave some trials without an intervention.
                me = row["observation"]["self"]
                picks = me["draft_target"] - len(me["draft_picks"])
                self.skip = self.probe.randrange(max(1, picks + me["rerolls"]))
            elif self.phase == "battle":
                mean = 5 if self.margin is not None else 9
                self.skip = int(self.probe.expovariate(1 / mean))
            else:
                self.skip = 0
        if self.skip:
            self.skip -= 1
            return None
        if self.margin is not None:
            return challenger(row, logits, index, self.margin)
        alt = self.probe.randrange(len(row["legal_actions"]) - 1)
        return alt + int(alt >= index)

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

    def record(self, row, policy, index, logp, value, keep, logits=None):
        save = False
        if self.restoring:
            self.verify(self.sample, row, policy, index)
            self.restoring = False
            self.next_choice = self.followup is not None
            index = self.sample["original" if self.arm == "control" else "other"]
        elif self.side(row) == 0:
            if self.sample is None and stage(row) == self.phase:
                alt = self.alternative(row, index, logits)
                if alt is not None:
                    if opponent_view(row["observation"]) != "full":
                        raise ValueError("trial seat does not have the requested opponent view")
                    self.sample = dict(row, seed=self.seed, stage=self.phase, policy=policy, original=index, other=alt)
                    save = True
            elif self.next_choice:
                self.next_choice = False
                index = self.follow(row, policy, index, logits)
        if save:
            self.next_choice = self.followup is not None
        action = super().record(row, policy, index, logp, value, False)
        return {"save": action} if save else action

    def finish(self, winner, stream):
        score = super().finish(winner, stream)
        if self.sample is None:
            return score
        branch = self.sample.get("followups", {}).get(self.arm)
        if self.restoring or (branch is not None and self.next_choice):
            raise ValueError(f"missing replay decision for {self.seed}")
        if self.arm not in self.sample:
            self.sample[self.arm] = score
            if branch is not None:
                branch["control"] = score
                self.restoring = True
                return score
        else:
            branch["treatment"] = score
        if self.arm == "control":
            self.arm = "treatment"
            self.restoring = True
        else:
            self.emit(self.sample)
        return score

    def resume(self):
        return self.restoring


def collect(args):
    counts = Counter()
    margin = getattr(args, "close_margin", None)
    followup = getattr(args, "followup_margin", None)
    if any(x is not None and not 0 < x < math.inf for x in (margin, followup)):
        raise ValueError("decision margins must be positive and finite")
    if followup is not None and args.stage != "battle":
        raise ValueError("a same-turn follow-up requires a battle decision")

    def emit(row):
        counts["compared"] += 1
        counts["changed_result"] += int(row["treatment"] != row["control"])
        for child in row.get("followups", {}).values():
            counts["followups"] += 1
            counts["changed_followup"] += int(child["treatment"] != child["control"])
        out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    jobs = (Trial(seed, args.stage, emit, margin, followup) for seed in range(args.seed, args.seed + args.trials))
    cfg = argparse.Namespace(**vars(args))
    cfg.output, cfg.games, cfg.workers, cfg.batch = None, args.trials, 1, 64
    cfg.checkpoint = True
    cfg.view, cfg.sample_a, cfg.sample_b, cfg.device = "a", False, False, "cpu"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        archive = Path(work) / "trials.gz"
        with gzip.open(archive, "xt", encoding="utf-8", compresslevel=2) as out:
            report = run(cfg, jobs=jobs)
        if report["errors"] or report["games"] != args.trials + counts["compared"] + counts["followups"]:
            raise RuntimeError(f"discard incomplete trials: {report['errors'][:3]}")
        args.output.hardlink_to(archive)
    return dict(counts, games=report["games"], decisions=report["decisions"],
                stage=args.stage, seed=args.seed, close_margin=margin, followup_margin=followup,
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
    cli.add_argument("--stage", choices=STAGES, required=True)
    cli.add_argument("--close-margin", type=float, help="compare distinct top moves within this logit gap")
    cli.add_argument("--followup-margin", type=float, help="try an alternative next action on both battle lines")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if args.trials < 1 or not 0 <= args.seed <= 2**64 - args.trials:
        cli.error("invalid seed range")
    if args.output.exists():
        cli.error("use a new output path")
    print(json.dumps(collect(args)))


if __name__ == "__main__":
    main()
