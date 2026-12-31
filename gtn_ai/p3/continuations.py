"""Compare the effect of one alternative move against different opponents."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .comparison import paired_result
from .improve import read_trials

try:
    import orjson
except ImportError:
    orjson = None


def _signature(row):
    # Keep a compact check of the *whole* menu and control line. Parallel
    # rollouts can finish in different orders and a seed may have many sites.
    if orjson is None:
        data = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    else:
        data = orjson.dumps(row, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(data).digest()


def _load(files, *, match=True):
    report, archive = files
    info = json.loads(report.read_bytes())
    if (not info.get("continuation") or info.get("followup_margin") is not None
            or info["stage"] not in ("battle", "draft") or info.get("errors")):
        raise ValueError("expected a one-step trial with a second opponent")
    positions, visits = {}, Counter()
    policy = SimpleNamespace(fingerprint=info["fingerprint"])
    for row in read_trials([archive], policy, one_step=True):
        seed = row["seed"]
        if (not info["seed"] <= seed < info["next_seed"] or row["stage"] != info["stage"]
                or row["policy"] != info["policies"][0]):
            raise ValueError("trial does not match the report")
        pair = paired_result(row)
        if "rival_gain" not in pair:
            raise ValueError("missing opponent continuation")
        del row["rival_control"], row["rival_treatment"]
        signature = _signature(row) if match else None
        positions[seed, visits[seed]] = (signature, row["treatment"] - row["control"], pair["rival_gain"])
        visits[seed] += 1
    if not positions or len(positions) != info["compared"] or len(visits) != info["sampled_games"]:
        raise ValueError("empty or incomplete trial")
    a, b = np.asarray([v[1:] for v in positions.values()]).T
    counts = directions(a, b)
    totals = dict(original_only=counts["first_only"], rival_only=counts["second_only"],
                  same_direction=counts["same"], opposite=counts["opposite"],
                  changed_result=int(np.count_nonzero(a)))
    if any(n != info.get(k, 0) for k, n in totals.items()):
        raise ValueError("reported outcomes differ from the archive")
    return info, positions


def aligned(first, *others):
    """Order by deal, then site within deal. Never silently intersect archives."""
    info, base = _load(first, match=bool(others))
    keys = sorted(base)
    ids = {info["continuation"]}
    values = [[k[0], *base[k][1:]] for k in keys]
    for files in others:
        other, sample = _load(files)
        if (other["continuation"] in ids or any(other.get(k) != info.get(k) for k in
                ("policies", "fingerprint", "seed", "next_seed", "stage", "contrast", "proposer"))
                or sample.keys() != base.keys()):
            raise ValueError("different trials or duplicated continuation")
        ids.add(other["continuation"])
        for key, line in zip(keys, values, strict=True):
            if sample[key][0] != base[key][0]:
                raise ValueError(f"changed position, choice or control scores at {key}")
            line.append(sample[key][2])
    seeds, *scores = zip(*values)
    return np.asarray(seeds, dtype=np.uint64), *map(np.asarray, scores)


def directions(a, b):
    return dict(same=int((a * b > 0).sum()), opposite=int((a * b < 0).sum()),
                first_only=int(((a != 0) & (b == 0)).sum()), second_only=int(((a == 0) & (b != 0)).sum()),
                neither=int(((a == 0) & (b == 0)).sum()))


def estimate(seeds, x):
    """Average over sampled sites. Correlate all choices within one game."""
    games, index = np.unique(seeds, return_inverse=True)
    n = len(games)
    mean = float(x.mean()) if n else None
    bounds = None
    if n > 1:
        grouped = np.bincount(index, weights=x - mean)
        radius = 1.96 * np.linalg.norm(grouped) * (n / (n - 1)) ** .5 / len(x)
        bounds = [mean - radius, mean + radius]
    return dict(sites=len(x), games=n, mean=mean, interval=bounds)


def compare(trial, repeat=None, reference=None):
    files = [p for p in (trial, repeat, reference) if p]
    seeds, a, b, *extras = aligned(*files)
    report = dict(primary=estimate(seeds, a), alternate=estimate(seeds, b),
                  difference=estimate(seeds, a - b), directions=directions(a, b))
    target = b
    if repeat:
        # Independent draws b,c of the same style. For a fixed game and
        # deterministic a, E[(a-b)(a-c)] = (a-E[b])², without sampling variance.
        c = extras[0]
        target = (b + c) / 2
        report.update(repeat=directions(b, c), sampling_variance=estimate(seeds, (b - c) ** 2 / 2),
                      primary_gap=estimate(seeds, (a - b) * (a - c)))
    if reference:
        d = extras[-1]
        report.update(reference=directions(d, b), models=directions(a, d))
        for name, mask in (("agree", a * d > 0), ("disagree", a * d < 0)):
            report[name] = estimate(seeds[mask], np.sign(a[mask]) * target[mask])
        if repeat:
            report.update(reference_gap=estimate(seeds, (d - b) * (d - c)),
                          excess_gap=estimate(seeds, (d - b) * (d - c) - (a - b) * (a - c)))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "repeat", "reference"):
        p.add_argument("--" + key, type=Path, nargs=2, metavar=("REPORT", "ARCHIVE"), required=key == "trial")
    print(json.dumps(compare(**vars(p.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
