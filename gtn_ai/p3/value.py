"""Cross-fitted value targets for matched battle decisions, for training only.

Estimate the difference between continuations starting at the same menu.
All frames, branches and final scores of a seed belong to the same fold.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
from array import array
from collections import defaultdict
from math import copysign, log1p
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .arena import decode_batch


def features(frame):
    turn, active, first, opening, opposing, pending, card, me, rival = frame
    sparse = defaultdict(float)

    def add(name, x=1.):
        if x:
            sparse[name] += x

    add(("event", opening))
    add(("other", opposing))
    add(("wait", pending))
    if card:
        add(("pending", card[0]))
    dense = [turn / 10, active, first, turn == 1, turn >= 6, turn >= 10,
             card[4] * max(1, card[5]) / 15 if card else 0., card[6] / 15 if card else 0.]

    def player(i, seat, target, moving):
        stats, hand, gear, status, deck = seat
        h, limit, e, m, armor, cap, n, discard, exile, blood, taken, dealt = [x or 0 for x in stats]
        hp = h + blood
        defense = target[0][4] or 0
        life = (target[0][0] or 0) + (target[0][9] or 0)
        for key, value in status.items():
            if isinstance(value, (int, float)):
                add((i, "status", key), copysign(log1p(abs(value)), value))
        for key, own, _, age, uses in gear:
            add((i, "equipment", key, own))
            add((i, "ready", key), int((age or 0) > 0 and not uses))
        for j, key in enumerate(deck):
            add((i, "deck", key), .45)
            if i and j < 3:
                add((i, "draw", key), 1 / (j + 1))

        # Static hand potential only. Actual triggers and game outcomes come
        # from the Rust transitions. No card-specific effects are simulated.
        playable = guards = thorns = total = healing = available_guards = cost_e = cost_m = attacks = 0
        available = blocked = burn = poison = recovery = free = hits = 0
        best = best_heal = affordable = efficient = 0
        for key, kind, ce, cm, damage, count, heal, fire, toxin, _ in hand:
            ce, cm = ce or 0, cm or 0
            ready = ce <= e and cm <= m
            add((i, "hand", key))
            add((i, "readyhand", key), .75 * ready)
            if kind == "guard":
                guards += 1
                available_guards += ready
                continue
            power = max(0, damage - defense) * max(1, count)
            thorns += kind == "thorn"
            playable += ready
            cost_e += ce
            cost_m += cm
            total += power
            healing += heal
            burn += fire
            poison += toxin
            free += ce + cm == 0
            blocked += max(0, damage) * max(1, count) - power
            best = max(best, power)
            best_heal = max(best_heal, heal)
            efficient = max(efficient, power / max(1, ce + cm))
            attacks += power > 0
            if ready:
                affordable = max(affordable, power)
                available += power
                recovery += heal
                hits += power > 0
        return [
            hp / 100, h / max(1, limit), (limit - h) / 35, limit / 100, e / 5, m / 5, armor / 4,
            cap / 10, n / 15, discard / 15, exile / 10, blood / 20, taken / 25, dealt / 25,
            hp <= 10, hp <= 20, hp <= 40, hp <= 60, h == limit, len(hand) / 5, len(hand) >= cap,
            len(gear) / 3, len(status) / 3, playable / 4, guards / 2, thorns / 3, total / 40, healing / 25,
            cost_e / 10, cost_m / 6, attacks / 3, available / 40, blocked / 10, burn / 3, poison / 10,
            best / 20, best_heal / 15, affordable / 20, efficient / 10, free / 2, available_guards,
            recovery / 25, hits / 3, min(recovery, limit - h) / 15,
            best >= life > 0, affordable >= life > 0, available >= life > 0, total >= life > 0,
            moving * affordable / 20, moving * int(affordable >= life > 0),
            moving * int(available >= life > 0), moving * int(playable > 0),
        ]

    mine = player(0, me, rival, active)
    theirs = player(1, rival, me, 1 - active)
    gap = mine[0] - theirs[0]
    dense.extend(mine)
    dense.extend(theirs)
    dense.extend(x - y for x, y in zip(mine, theirs))
    dense.extend((gap * 3, abs(gap), gap * turn / 3))
    return dense, sparse


def horizons(line, start, base):
    """Next decision, first decision one and two rounds later, third decision."""
    def at(turn):
        return next((i for i in range(start + 1, len(line)) if line[i][0] >= turn), len(line))

    turn = line[start][0]
    offsets = start + 1, at(turn + 1), at(turn + 2), start + 3
    return [base + i if i < len(line) else -1 for i in offsets]


def pack(paths, rows):
    # Rows have already passed the policy, seat, game outcome and rules checks.
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["seed"]].append(i)
    vocab, seen, active = {}, set(), {}
    rows_ix, cols = array("i"), array("i")
    dense, values, scores = array("f"), array("f"), array("f")
    folds = array("i")
    pair = [None] * len(rows)
    for path in paths:
        with gzip.open(path, "rb") as stream:
            for seed, point, score, starts, line in map(decode_batch, stream):
                if score not in (0, .5, 1):
                    raise ValueError("invalid position outcome")
                if point is None:
                    if seed in seen or len(starts) != len(groups[seed]):
                        raise ValueError("duplicate or inconsistent position group")
                    seen.add(seed)
                    for index, start in zip(groups[seed], starts, strict=True):
                        r = rows[index]
                        if not 0 <= start < len(line) or r["control"] != score or line[start] != r["snapshot"]:
                            raise ValueError(f"incorrect control position for seed {seed}")
                        active[index] = horizons(line, start, len(scores))
                else:
                    if starts or not 0 <= point < len(groups[seed]):
                        raise ValueError("unexpected replay point")
                    index = groups[seed][point]
                    r = rows[index]
                    if index not in active or r["treatment"] != score or not line or line[0] != r["snapshot"]:
                        raise ValueError(f"incorrect alternative position for seed {seed}")
                    pair[index] = [active.pop(index), horizons(line, 0, len(scores) - 1)]
                    # The restored start has already been included on the control line.
                    line = line[1:]
                for frame in line:
                    x, tokens = features(frame)
                    dense.extend(x)
                    for key, weight in tokens.items():
                        rows_ix.append(len(scores))
                        cols.append(vocab.setdefault(key, len(vocab)))
                        values.append(weight)
                    scores.append(score)
                    folds.append(seed % 5)
    if active or any(p is None for p in pair) or len(set(folds)) < 2:
        raise ValueError("incomplete position data or insufficient independent folds")
    dense = torch.frombuffer(dense, dtype=torch.float32).view(len(scores), -1)
    indices = tuple(torch.frombuffer(t, dtype=torch.int32) for t in (rows_ix, cols))
    # A large study can contain hundreds of thousands of frames. Assemble
    # directly into the final matrix instead of allocating a second copy.
    width = dense.shape[1]
    x = torch.zeros(len(scores), width + len(vocab))
    x[:, :width] = dense
    x[:, width:][indices] = torch.frombuffer(values, dtype=torch.float32)
    return (x.clamp_(-5, 5), torch.frombuffer(scores, dtype=torch.float32),
            torch.frombuffer(folds, dtype=torch.int32), torch.tensor(pair))


def estimate(x, scores, folds):
    predictions = torch.zeros_like(scores)
    for fold in range(5):
        valid = folds == fold
        if not valid.any():
            continue
        torch.random.default_generator.manual_seed(70412 + fold)
        if x.is_cuda:
            torch.cuda.default_generators[x.get_device()].manual_seed(70412 + fold)
        train = (~valid).nonzero().flatten()
        if len(train) < 2:
            raise ValueError("insufficient independent training positions")
        valid, train = valid.to(x.device), train.to(x.device)
        # Do not use a holdout position to fit scaling or network parameters.
        mean, dev = x[train].mean(0), x[train].std(0).clamp_min(.45)
        z = ((x - mean) / dev).clamp_(-6, 6)
        for _ in range(2):
            net = nn.Sequential(nn.Linear(z.shape[1], 96), nn.SiLU(), nn.Dropout(.2),
                                nn.Linear(96, 40), nn.SiLU(), nn.Linear(40, 1)).to(x.device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.08)
            for _ in range(4):
                for batch in train[torch.randperm(len(train), device=x.device)].split(384):
                    logits = net(z[batch]).flatten()
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, scores[batch])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
                    optimizer.step()
            net.eval()
            with torch.no_grad():
                predictions[valid] += net(z[valid]).flatten().sigmoid() / 2
    return predictions


def _forecast(paths, rows, outcomes, device):
    x, scores, folds, pair = pack(paths, rows)
    # Transfer once. Keep the fitted models and training batches on one
    # device, then bring back only one scalar per position for the labels.
    x = x.to(device)
    with torch.random.fork_rng(devices=[x.get_device()] if x.is_cuda else []):
        forecast = estimate(x, scores.to(device), folds).cpu()
    if not torch.isfinite(forecast).all():
        raise ValueError("non-finite position estimates")
    # A line that ended before a horizon uses its real outcome, not a prediction.
    values = torch.where(pair >= 0, forecast[pair], outcomes[:, :, None])
    weights = torch.tensor([1., 1., 2., 1.])
    return values @ (weights / weights.sum())


def _cache_key(paths, rows, device):
    # Changing an action model or its ridge penalty does not change these
    # estimates. Changing the source grouping, order or any root does.
    key = hashlib.sha256(Path(__file__).read_bytes())
    key.update(f"{torch.__version__}/{device}/{torch.get_num_threads()}".encode())
    for path in paths:
        digest = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        key.update(digest.digest())
    for row in rows:
        root = [row[k] for k in ("seed", "control", "treatment", "snapshot")]
        key.update(json.dumps(root, separators=(",", ":"), allow_nan=False).encode())
    return key.hexdigest()


def gains(paths, rows, weight, device="cpu", *, cache=None):
    """Cache only the two held-out means per decision, before outcome blending."""
    outcomes = torch.tensor([[r["control"], r["treatment"]] for r in rows])
    dest = Path(cache) / (_cache_key(paths, rows, device) + ".npz") if cache else None
    if dest and dest.exists():
        with np.load(dest, allow_pickle=False) as data:
            scores = torch.from_numpy(data["scores"])
            if (data["key"].item() != dest.stem or scores.shape != outcomes.shape
                    or scores.dtype != torch.float32 or not ((scores >= 0) & (scores <= 1)).all()):
                raise ValueError("invalid cached position forecasts")
    else:
        scores = _forecast(paths, rows, outcomes, device)
        if dest:
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                file = Path(tmp) / dest.name
                np.savez(file, key=dest.stem, scores=scores.numpy())
                file.replace(dest)
    blend = outcomes * (1 - weight) + scores * weight
    return blend[:, 1] - blend[:, 0]
