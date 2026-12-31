"""Paired change by opponent family, with common-seed covariance retained."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def _policy(record, side):
    """A search-enabled seat can play differently with identical network weights."""
    mode = record.get("finish_search", "none")
    if mode not in ("none", "a", "both") or (mode != "none" and record["full_view"] not in (mode, "both")):
        raise ValueError("invalid finish search or incompatible view")
    policy = record["policies"][side]
    if mode == "both" or (mode == "a" and side == 0):
        return "finish:" + policy
    return policy


def _series(record, *, lineups=False):
    n = record["pairs"]
    scores = record["scores"]
    if (n < 2 or record["errors"] or len(scores) != n or record["games"] != 2 * n
            or record["next_seed"] != record["seed"] + n
            or any(x not in (0., .25, .5, .75, 1.) for x in scores)
            or not math.isclose(statistics.fmean(scores), record["score"], abs_tol=1e-9)):
        raise ValueError("incomplete paired arena scores")
    if ("drafts_sha256" in record) != lineups or record["shared_opening"] or "opening_view" in record:
        raise ValueError("evaluate controlled openings separately from full matches")
    return scores


def _interval(mean, influence):
    radius = 1.96 * math.sqrt(sum(v * v for v in influence.values()))
    return [mean - radius, mean + radius]


def _sensitivity(groups, influence, overall, avg, sizes, details, matches):
    """Reweight the original paired scores. No extra games or independence assumption."""
    count = len(groups)
    omitted = {}
    if count > 1:
        for family, change in groups.items():
            # Remove a whole family, then compare it with the rest *within* seed.
            other = (count * avg - change) / (count - 1)
            part = influence[family]
            rest = {k: (count * v - part[k]) / (count - 1) for k, v in overall.items()}
            gap = {k: part[k] - v for k, v in rest.items()}
            omitted[family] = dict(change=other, interval=_interval(other, rest),
                                   gap=change - other, gap_interval=_interval(change - other, gap))
    for row, (family, old, new) in zip(details, matches, strict=True):
        size = sizes[family]
        if size == 1:
            if count > 1:
                row["without_opponent"] = {k: omitted[family][k] for k in ("change", "interval")}
            continue
        # The family retains its weight. Its remaining opponents split it equally.
        factor = 1 / (count * (size - 1))
        change = avg + factor * (groups[family] - row["change"])
        weights = overall.copy()
        for seed, value in influence[family].items():
            weights[seed] += factor * value
        n = row["pairs"]
        scale = factor / math.sqrt(n * (n - 1))
        for seed, (a, b) in enumerate(zip(old["scores"], new["scores"], strict=True), row["seed"]):
            weights[seed] -= scale * (b - a - row["change"])
        row["without_opponent"] = dict(change=change, interval=_interval(change, weights))
    return omitted


def compare(matches):
    """Each entry is (family, incumbent report, challenger report).

    Give each family equal weight, then each opponent in that family equal
    weight. Both seats in a seed are already averaged in the arena report.
    """
    matches = list(matches)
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
        rival = _policy(old, 1)
        if rival != _policy(new, 1) or (rival, old["full_view"]) in opponents:
            raise ValueError("mismatched or repeated opponent")
        opponents.add((rival, old["full_view"]))
        participants.add((old["fingerprint"], _policy(old, 0), _policy(new, 0)))
        if len(participants) != 1:
            raise ValueError("mixed challengers or rulesets")
        delta = [b - a for a, b in zip(_series(old), _series(new), strict=True)]
        n = len(delta)
        avg = statistics.fmean(delta)
        se = statistics.stdev(delta) / math.sqrt(n)
        details.append(dict(family=family, opponent=rival, full_view=old["full_view"], seed=old["seed"], pairs=n,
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
    sensitivity = _sensitivity(groups, influence, overall, avg, sizes, details, matches)
    return dict(change=avg, interval=_interval(avg, overall), by_family=dict(groups),
                family_intervals=intervals, opponents=details, seeds=len(overall),
                without_family=sensitivity)


def _group(item, actors):
    ids = item if actors else [item]
    if (not isinstance(ids, list) or len(ids) != (2 if actors else 1)
            or any(type(x) is not int or x < 0 for x in ids)):
        raise ValueError("use local nonnegative indices with one consistent grouping format")
    return tuple(ids)


def balance(drafts, groups, minimum, seed):
    """Allocate more deals to rare players, keeping all their original decks equally likely."""
    if minimum < 1:
        raise ValueError("expected a positive number of pairs per player")
    entries = {}
    for draft, item in zip(drafts, groups, strict=True):
        key = _group(item, True)
        if (not isinstance(draft, dict) or not {"cards", "event"} <= draft.keys()
                or draft.keys() - {"cards", "event", "edit"}):
            raise ValueError("expected one opposing draft per line")
        if key in entries:
            raise ValueError("input must have one original deck per game and player, without redeals")
        entries[key] = draft
    counts = Counter(owner for _, owner in entries)
    if len(counts) < 2:
        raise ValueError("need at least two different players")
    order = [key for key in entries for _ in range(1 + (minimum - 1) // counts[key[1]])]
    random.Random(seed).shuffle(order)
    return [(entries[key], key) for key in order]


def _paired_scores(old, new, groups):
    """Keep complete games separate from recorded lineups.

    A row is a local game index or [game index, opposing seat owner's index].
    No group identities or per-player scores are included in the output.
    With no grouping file, both policies must draft from scratch.
    """
    fixed = groups is not None
    if fixed and (len(groups) != old["pairs"] or not old.get("drafts_sha256")
                  or old["drafts_sha256"] != new.get("drafts_sha256")):
        raise ValueError("expected identical lineups and one group per seed")
    if (_policy(old, 1) != _policy(new, 1)
            or old.get("opponent_drafts") != new.get("opponent_drafts")
            or any(old[k] != new[k] for k in ("seed", "pairs", "full_view", "fingerprint"))):
        raise ValueError("expected identical seeds, rules, visibility and opponent")
    if groups and isinstance(groups[0], list) and not old.get("opponent_drafts"):
        raise ValueError("player weighting requires a fixed opposing lineup")
    return _series(old, lineups=fixed), _series(new, lineups=fixed)


def controlled(old, new, groups):
    """Compare two models against one opponent on the same historical deals."""
    if groups is None:
        raise ValueError("expected groups for a controlled comparison")
    return _grouped(groups, *_paired_scores(old, new, groups))


def crossover(batches):
    """Measure the effect of changing opponent on the improvement, paired within deal."""
    streams = [[], [], [], []]
    groups, seen, runs = [], set(), set()
    for a, b, c, d, labels in batches:
        x, y = _paired_scores(a, b, labels)
        z, w = _paired_scores(c, d, labels)
        if (any(a[k] != c[k] for k in ("seed", "pairs", "full_view", "fingerprint"))
                or a.get("drafts_sha256") != c.get("drafts_sha256")
                or a.get("opponent_drafts") != c.get("opponent_drafts")
                or _policy(a, 0) != _policy(c, 0) or _policy(b, 0) != _policy(d, 0)
                or _policy(a, 1) == _policy(c, 1)):
            raise ValueError("change only the opponent, keeping deals and both models fixed")
        runs.add((a["fingerprint"], a["full_view"], labels is None, bool(a.get("opponent_drafts")),
                  _policy(a, 0), _policy(b, 0), _policy(a, 1), _policy(c, 1)))
        seeds = range(a["seed"], a["next_seed"])
        if len(runs) != 1 or not seen.isdisjoint(seeds):
            raise ValueError("use consistent models, opponents, rules and visibility with disjoint seeds")
        seen.update(seeds)
        groups.extend(seeds if labels is None else labels)
        for dest, series in zip(streams, (x, y, z, w), strict=True):
            dest.extend(series)
    if not groups:
        raise ValueError("no matched deals")
    a, b, c, d = streams
    # Subtract within seed before aggregating. The two changes share the
    # same starting randomness and are not independent measurements.
    first = [v - u for u, v in zip(a, b, strict=True)]
    second = [v - u for u, v in zip(c, d, strict=True)]
    return dict(first=_grouped(groups, a, b), second=_grouped(groups, c, d),
                interaction=_grouped(groups, first, second))


def _grouped(groups, before, after):
    actors = isinstance(groups[0], list)
    games = defaultdict(list)
    for item, a, b in zip(groups, before, after, strict=True):
        games[_group(item, actors)].append((a, b))

    # Average redeals first, so a heavily sampled lineup gains no extra weight.
    rows = []
    for key, scores in games.items():
        a, b = zip(*scores)
        rows.append((key, statistics.fmean(a), statistics.fmean(b)))

    def report(by):
        counts = Counter(key[by] for key, _, _ in rows)
        scale = {k: 1 / (n * len(counts)) for k, n in counts.items()}
        base = sum(scale[k[by]] * a for k, a, _ in rows)
        final = sum(scale[k[by]] * b for k, _, b in rows)
        delta = final - base
        # Report sensitivity to each source of dependence separately.
        intervals, leave_out = {}, []
        for i, axis in enumerate(("game", "player") if actors else ("game",)):
            influence = Counter()
            for key, a, b in rows:
                influence[key[i]] += scale[key[by]] * (b - a - delta)
            n = len(influence)
            if n < 2:
                raise ValueError("need at least two distinct groups")
            correction = math.sqrt(n / (n - 1))
            intervals[axis] = _interval(delta, {k: v * correction for k, v in influence.items()})
            if i == by:
                # Each group has equal weight, even when its number of recorded decks differs.
                leave_out = [delta - n * v / (n - 1) for v in influence.values()]
        draws = Counter()
        for key, scores in games.items():
            draws[key[by]] += len(scores)
        return dict(groups=len(counts), before=base, after=final, change=delta, intervals=intervals,
                    leave_one_out=[min(leave_out), max(leave_out)],
                    sources_per_group=[min(counts.values()), max(counts.values())],
                    pairs_per_group=[min(draws.values()), max(draws.values())])

    result = dict(pairs=len(groups), by_game=report(0))
    if actors:
        result["by_player"] = report(1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--match", action="append", nargs=3,
                      metavar=("FAMILY", "BEFORE", "AFTER"), help="arena JSON reports with --by-seed")
    mode.add_argument("--lineups", nargs=3, type=Path, metavar=("BEFORE", "AFTER", "GROUPS"),
                      help="controlled arena reports, plus one anonymous group per seed in JSONL")
    mode.add_argument("--cross", nargs=5, type=Path, action="append",
                      metavar=("OLD_A", "NEW_A", "OLD_B", "NEW_B", "GROUPS"),
                      help="does the change in score depend on the opposing policy?")
    mode.add_argument("--cross-seeds", nargs=4, type=Path, action="append",
                      metavar=("OLD_A", "NEW_A", "OLD_B", "NEW_B"),
                      help="compare two opponents on common seeds with both sides drafting")
    mode.add_argument("--balance", nargs=3, type=Path, metavar=("DRAFTS", "GROUPS", "OUT"),
                      help="allocate redeals from original opposing decks and anonymous [game, player] pairs")
    parser.add_argument("--min-pairs", type=int, help="minimum paired redeals per player for --balance")
    parser.add_argument("--seed", type=int, help="shuffle seed for --balance")
    args = parser.parse_args()
    if args.balance:
        if args.min_pairs is None or args.seed is None:
            parser.error("--balance needs --min-pairs and --seed")
        drafts, groups, folder = args.balance
        with drafts.open() as d, groups.open() as g:
            plan = balance(map(json.loads, d), map(json.loads, g), args.min_pairs, args.seed)
        folder.mkdir(mode=0o700)
        with (folder / "opponents.jsonl").open("x") as d, (folder / "groups.jsonl").open("x") as g:
            for draft, group in plan:
                print(json.dumps(draft, separators=(",", ":")), file=d)
                print(json.dumps(group), file=g)
        print(json.dumps(dict(pairs=len(plan), players=len({key[1] for _, key in plan}))))
        return
    if args.min_pairs is not None or args.seed is not None:
        parser.error("--min-pairs and --seed require --balance")

    def load(files, *, grouped=True):
        labels = None
        if grouped:
            *files, path = files
            with path.open() as groups:
                labels = [json.loads(line) for line in groups]
        return [json.loads(f.read_bytes()) for f in files] + [labels]

    if args.lineups or args.cross or args.cross_seeds:
        if args.lineups:
            results = controlled(*load(args.lineups))
        else:
            results = crossover(load(files, grouped=bool(args.cross)) for files in args.cross or args.cross_seeds)
        print(json.dumps(results, indent=2))
        return
    pairs = [(kind, json.loads(Path(old).read_bytes()), json.loads(Path(new).read_bytes()))
             for kind, old, new in args.match]
    print(json.dumps(compare(pairs), indent=2))


if __name__ == "__main__":
    main()
