"""Cross-fitted value targets for matched battle decisions, for training only.

Estimate the difference between continuations starting at the same menu.
All frames, branches and final scores of a seed belong to the same fold.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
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


def _chunk(lines):
    """Encode complete lines independently. The parent verifies the matched roots."""
    vocab, meta = {}, []
    dense, values = array("f"), array("f")
    rows, cols = array("i"), array("i")
    count = 0
    for seed, point, score, starts, line in map(decode_batch, lines):
        if score not in (0, .5, 1) or (point is not None and starts):
            raise ValueError("invalid replay point or outcome")
        # Alternative lines share their first position with the original.
        skip = 0 if point is None else 1
        roots = []
        for start in (starts if point is None else [0]):
            if not 0 <= start < len(line):
                raise ValueError(f"incorrect position for seed {seed}")
            roots.append((line[start], horizons(line, start, -skip)))
        if skip:
            line = line[skip:]
        meta.append((seed, point, score, roots, len(line)))
        for frame in line:
            x, tokens = features(frame)
            dense.extend(x)
            for key, weight in tokens.items():
                rows.append(count)
                cols.append(vocab.setdefault(key, len(vocab)))
                values.append(weight)
            count += 1
    return meta, list(vocab), dense, rows, cols, values


def _chunks(paths):
    from itertools import islice

    for path in paths:
        with gzip.open(path, "rb") as stream:
            while lines := list(islice(stream, 80)):
                yield lines


def _packed(paths):
    workers = int(os.environ.get("PHELREN_PACK_WORKERS", "1"))
    if not 1 <= workers <= 32:
        raise ValueError("PHELREN_PACK_WORKERS must be between 1 and 32")
    if workers == 1:
        yield from map(_chunk, _chunks(paths))
    else:
        from multiprocessing import get_context

        # Consume the chunks in file order, even when a matched pair straddles a boundary.
        with get_context("spawn").Pool(workers) as pool:
            yield from pool.imap(_chunk, _chunks(paths))


def pack(paths, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["seed"]].append(i)
    vocab, seen, active = {}, set(), {}
    rows_ix, cols = array("i"), array("i")
    dense, values, scores = array("f"), array("f"), array("f")
    folds = array("i")
    pair = [None] * len(rows)
    for meta, keys, x, ix, ci, v in _packed(paths):
        # Local indices make transport cheap. Extend the global vocabulary in
        # first-seen order so that worker count cannot change initialization.
        remap = np.array([vocab.setdefault(k, len(vocab)) for k in keys], np.int32)
        rows_ix.frombytes((np.frombuffer(ix, np.int32) + len(scores)).tobytes())
        cols.frombytes(remap[np.frombuffer(ci, np.int32)].tobytes())
        dense.extend(x)
        values.extend(v)
        for seed, point, score, roots, n in meta:
            if point is None:
                if seed in seen or len(roots) != len(groups[seed]):
                    raise ValueError("duplicate or inconsistent position group")
                seen.add(seed)
                indices = groups[seed]
            else:
                if not 0 <= point < len(groups[seed]):
                    raise ValueError("unexpected replay point")
                indices = [groups[seed][point]]
            for i, (frame, offsets) in zip(indices, roots, strict=True):
                r = rows[i]
                if frame != r["snapshot"] or r["control" if point is None else "treatment"] != score:
                    raise ValueError(f"incorrect position for seed {seed}")
                offsets = [j + len(scores) if j >= 0 else -1 for j in offsets]
                if point is None:
                    active[i] = offsets
                elif i in active:
                    pair[i] = [active.pop(i), offsets]
                else:
                    raise ValueError(f"unexpected alternative for seed {seed}")
            scores.extend([score] * n)
            folds.extend([seed % 5] * n)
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


def _train_fold_net(net, z, scores, train, *, replay):
    width = 384
    replay = replay and len(train) >= 5 * width
    options = dict(capturable=True, foreach=True) if replay else {}
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.08, **options)

    def update(batch, *, capture=False):
        logits = net(z.index_select(0, batch)).flatten()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, scores.index_select(0, batch))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=not capture)
        optimizer.step()
        return norm

    # The first real batches initialize kernels and optimizer state. Capture
    # only a full step. Each replay gets new indices and a fresh dropout mask.
    graph = None
    for epoch in range(4):
        order = train[torch.randperm(len(train), device=z.device)]
        for i, batch in enumerate(order.split(width)):
            if not replay or len(batch) != width or (epoch == 0 and i < 4):
                update(batch)
                continue
            if graph is None:
                fixed = batch.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    norm = update(fixed, capture=True)
            else:
                fixed.copy_(batch)
            graph.replay()
            # Host checks cannot run during capture. Validate each replay
            # before another update or any prediction can use these weights.
            if not torch.isfinite(norm):
                raise ValueError("non-finite forecast gradient")


def _fit_fold(x, scores, folds, fold, *, replay=False):
    # Keep initialization, dropout, and permutations local to this fold.
    torch.random.default_generator.manual_seed(70412 + fold)
    if x.is_cuda:
        torch.cuda.default_generators[x.get_device()].manual_seed(70412 + fold)
    train = (folds != fold).nonzero().flatten().to(x.device)
    valid = (folds == fold).nonzero().flatten().to(x.device)
    if len(train) < 2:
        raise ValueError("insufficient independent training positions")
    # Gather the training rows once for both statistics. No held-out row
    # contributes to normalization or to a training batch.
    points = x.index_select(0, train)
    mean, dev = points.mean(0), points.std(0).clamp_min_(.45)
    del points
    z = (x - mean).div_(dev).clamp_(-6, 6)
    result = scores.new_zeros(len(valid))
    for _ in range(2):
        net = nn.Sequential(nn.Linear(z.shape[1], 96), nn.SiLU(), nn.Dropout(.2),
                            nn.Linear(96, 40), nn.SiLU(), nn.Linear(40, 1)).to(x.device)
        _train_fold_net(net, z, scores, train, replay=replay)
        net.eval()
        with torch.no_grad():
            result += net(z.index_select(0, valid)).flatten().sigmoid() / 2
    return result


def _shared_fold(job):
    path, fold = job
    torch.set_num_threads(1)
    data = torch.load(path, mmap=True, weights_only=True)
    return _fit_fold(*data, fold).numpy()


def _use_graph(device):
    return torch.device(device).type == "cuda" and os.environ.get("PHELREN_FORECAST_GRAPH") == "1"


def estimate(x, scores, folds):
    if not _use_graph(x.device):
        return _estimate(x, scores, folds, replay=False)
    # Accelerator graph warmup and capture run on a non-default stream.
    with torch.cuda.device(x.device):
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            result = _estimate(x, scores, folds, replay=True)
        caller.wait_stream(stream)
        result.record_stream(caller)
        return result


def _estimate(x, scores, folds, *, replay):
    active = [i for i in range(5) if (folds == i).any()]
    workers = 1 if x.is_cuda else int(os.environ.get("PHELREN_FORECAST_WORKERS", "1"))
    if not 1 <= workers <= 5:
        raise ValueError("PHELREN_FORECAST_WORKERS must be between 1 and 5")
    predictions = torch.zeros_like(scores)
    if workers == 1 or len(active) < 2:
        for i in active:
            indices = (folds == i).nonzero().flatten().to(x.device)
            predictions.index_copy_(0, indices, _fit_fold(x, scores, folds, i, replay=replay))
        return predictions

    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    # One read-only input on disk. Avoid sending a potentially multi-GB tensor
    # through worker queues or requiring the same amount of shared memory.
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "positions.pt"
        torch.save((x, scores, folds), path)
        with ProcessPoolExecutor(min(workers, len(active)), mp_context=get_context("spawn")) as pool:
            outputs = pool.map(_shared_fold, [(path, i) for i in active])
            for i, out in zip(active, outputs, strict=True):
                predictions[folds == i] = torch.from_numpy(out)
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
    key.update(f"{torch.__version__}/{device}/{torch.get_num_threads()}/{_use_graph(device)}".encode())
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
