"""Share play until two greedy P3 policy assignments first disagree.

The other assignment either replaces A or exchanges both policies. The
simulator keeps the physical seats fixed, including the visibility masks.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .features import greedy_index


class Fork:
    def __init__(self):
        self.saved = self.primary = None
        self.steps = 0
        self.shared = 0

    def branch(self, episode, row, alternative):
        self.shared = self.steps - 1
        self.saved = (row, alternative, episode.actions.copy(), episode.rng[1].getstate())

    def restore(self, episode, row):
        original, alternative, actions, rng = self.saved
        if row != original:
            raise ValueError(f"reference checkpoint mismatch for {episode.seed}")
        episode.actions = actions
        episode.rng[1].setstate(rng)
        self.saved = None
        return alternative

    def complete(self, episode, score, counts):
        def add(offset):
            for (side, kind), n in episode.actions.items():
                counts[offset + side][kind] += n

        if self.primary is None:
            add(0)
            if self.saved is None:
                add(2)
                return score, score, self.steps, self.steps, self.steps
            self.primary = score, self.steps
            self.steps = self.shared
            return None
        if self.saved is not None:
            raise ValueError("missing reference continuation")
        add(2)
        return self.primary[0], score, self.primary[1], self.steps, self.shared


class MatchedPolicies:
    """Run unchanged policy heads once while B retains the same observation boundary."""

    def __init__(self, models, primary, reference, *, mirror=False):
        if primary not in models or reference not in models:
            raise ValueError("both versions of A must be P3 policies")
        self.mirror = mirror
        self.alternate = {primary: reference, reference: primary} if mirror else {primary: reference}
        self.stages = {}
        shared = {}
        for name, policy in models.items():
            # Only coalesce verified PyTorch specialist weights. Two ONNX
            # sessions with the same metadata need not be numerically identical.
            if hasattr(policy, "opening") and hasattr(policy, "battle"):
                self.stages[name] = tuple(shared.setdefault(head.digest, head)
                                          for head in (policy.opening, policy.battle))
            else:
                self.stages[name] = (policy, policy)

    def apply(self, requests, episodes, batch, commands):
        tasks = defaultdict(list)
        for name, slots in requests.items():
            for i in slots:
                ep = episodes[i]
                battle = batch[i]["observation"]["round"] != 0
                actor = self.stages[name][battle]
                tasks[actor].append((i, False))
                if ep.fork.primary is None and ep.fork.saved is None and (self.mirror or ep.side(batch[i]) == 0):
                    other = self.stages[self.alternate[name]][battle]
                    if actor is not other:
                        tasks[other].append((i, True))

        choices, proposals = {}, {}
        for policy, tasks_for_head in tasks.items():
            predictions = policy.predict([batch[i] for i, _ in tasks_for_head])
            for (i, shadow), (scores, value) in zip(tasks_for_head, predictions, strict=True):
                if (len(scores) != len(batch[i]["legal_actions"]) or not math.isfinite(value)
                        or not all(map(math.isfinite, scores))):
                    raise ValueError("invalid matched prediction")
                dest = proposals if shadow else choices
                dest[i] = greedy_index(scores)
        for i, index in choices.items():
            ep, row = episodes[i], batch[i]
            save = i in proposals and index != proposals[i]
            if save:
                ep.fork.branch(ep, row, proposals[i])
            action = ep.record(row, None, index, 0., 0., False)
            commands[i] = {"save": action, "point": 0} if save else action


def swapped(paired, counts, decisions):
    """Both rollouts used physical seat 0 as A. Invert the second one once."""
    scores = {}
    shared = total = 0
    for seed, (pair,) in paired.items():
        left, right, n, m, common = pair
        scores[seed] = [left, 1. - right]
        shared += common
        total += n + m
    if total != decisions + shared:
        raise ValueError("shared seat prefix length mismatch")
    return scores, [counts[0] + counts[3], counts[1] + counts[2]], shared


def summarize(paired, counts, identities, fingerprint, decisions, elapsed, by_seed, report):
    a, b, used_a, used_b, common, switched = {}, {}, 0, 0, 0, 0
    for seed, rows in sorted(paired.items()):
        if len(rows) != 2:
            raise ValueError("incomplete matched seed")
        a[seed], b[seed] = [], []
        for score, reference, left, right, prefix in rows:
            a[seed].append(score)
            b[seed].append(reference)
            used_a += left
            used_b += right
            common += prefix
            switched += prefix < left
    if used_a + used_b - common != decisions:
        raise ValueError("matched prefix length mismatch")
    result, baseline = (
        report(scores, actions, names, fingerprint, n, elapsed, [])
        for scores, actions, names, n in (
            (a, counts[:2], identities[:2], used_a),
            (b, counts[2:], [identities[2], identities[1]], used_b)))
    # Wall time is only meaningful for both arms together.
    for view, scores in ((result, a), (baseline, b)):
        del view["decisions_per_second"]
        if by_seed:
            view["scores"] = [sum(pair) / 2 for pair in scores.values()]
    lift = [(sum(a[seed]) - sum(b[seed])) / 2 for seed in a]
    match = dict(reference=baseline, changed_games=switched, shared_decisions=common,
                 simulated_decisions=decisions, elapsed=elapsed, decisions_per_second=round(decisions / elapsed, 2),
                 difference=statistics.mean(lift))
    if len(lift) >= 2:
        match["paired_standard_error"] = statistics.stdev(lift) / math.sqrt(len(lift))
    result["matched"] = match
    return result
