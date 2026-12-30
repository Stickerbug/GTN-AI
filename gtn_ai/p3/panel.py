"""Paired change by opponent family, with common-seed covariance retained."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def _series(record):
    n = record["pairs"]
    scores = record["scores"]
    if (n < 2 or record["errors"] or len(scores) != n or record["games"] != 2 * n
            or record["next_seed"] != record["seed"] + n
            or any(x not in (0., .25, .5, .75, 1.) for x in scores)
            or not math.isclose(statistics.fmean(scores), record["score"], abs_tol=1e-9)):
        raise ValueError("incomplete paired arena scores")
    if "drafts_sha256" in record or record["shared_opening"] or "opening_view" in record:
        raise ValueError("evaluate controlled openings separately from full matches")
    return scores


def _interval(mean, influence):
    radius = 1.96 * math.sqrt(sum(v * v for v in influence.values()))
    return [mean - radius, mean + radius]


def compare(matches):
    """Each entry is (family, incumbent report, challenger report).

    Give each family equal weight, then each opponent in that family equal
    weight. Both seats in a seed are already averaged in the arena report.
    """
    sizes = Counter(family for family, _, _ in matches)
    if not sizes:
        raise ValueError("empty opposition")
    participants, opponents = set(), set()
    influence = {family: Counter() for family in sizes}
    groups = Counter()
    details = []
    for family, old, new in matches:
        if any(old[k] != new[k] for k in ("seed", "pairs", "fingerprint", "full_view")):
            raise ValueError("the policies must face the same deals, rules and visibility")
        rival = old["policies"][1]
        if rival != new["policies"][1] or (rival, old["full_view"]) in opponents:
            raise ValueError("mismatched or repeated opponent")
        opponents.add((rival, old["full_view"]))
        participants.add((old["fingerprint"], old["policies"][0], new["policies"][0]))
        if len(participants) != 1:
            raise ValueError("mixed challengers or rulesets")
        delta = [b - a for a, b in zip(_series(old), _series(new), strict=True)]
        n = len(delta)
        avg = statistics.fmean(delta)
        se = statistics.stdev(delta) / math.sqrt(n)
        details.append(dict(family=family, opponent=rival, seed=old["seed"], pairs=n,
                            before=old["score"], after=new["score"], change=avg,
                            interval=[avg - 1.96 * se, avg + 1.96 * se],
                            regression=avg + 1.96 * se < -.02))
        groups[family] += avg / sizes[family]
        scale = 1 / (sizes[family] * math.sqrt(n * (n - 1)))
        # Same seed across policies or opponents is one independent unit.
        for seed, x in enumerate(delta, old["seed"]):
            influence[family][seed] += (x - avg) * scale
    overall = Counter()
    for values in influence.values():
        for seed, x in values.items():
            overall[seed] += x / len(groups)
    avg = statistics.fmean(groups.values())
    intervals = {k: _interval(v, influence[k]) for k, v in groups.items()}
    return dict(change=avg, interval=_interval(avg, overall), by_family=dict(groups),
                family_intervals=intervals, opponents=details, seeds=len(overall))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True, action="append", nargs=3,
                        metavar=("FAMILY", "BEFORE", "AFTER"), help="arena JSON reports with --by-seed")
    args = parser.parse_args()
    pairs = [(kind, json.loads(Path(old).read_bytes()), json.loads(Path(new).read_bytes()))
             for kind, old, new in args.match]
    print(json.dumps(compare(pairs), indent=2))


if __name__ == "__main__":
    main()
