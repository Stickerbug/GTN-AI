"""Encode once on CPU; imitate the Rust policy or make a bounded on-policy update."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import tempfile
import time
from itertools import groupby
from pathlib import Path

import torch

from .features import FORMAT, opponent_view, rules
from .model import Network, batch, device_for, digest_of, encode, load_policy

SPLIT_VERSION = 2


def validation_groups(seeds):
    # Single games assign policy A by seed parity. Keep both seats and all
    # swapped matches of each seed together, regardless of completion order.
    held = []
    for seat in (0, 1):
        group = [seed for seed in seeds if seed % 2 == seat]
        if len(group) < 2:
            continue
        selected = [seed for seed in group if seed % 20 < 2]
        if not selected or len(selected) == len(group):
            selected = sorted(group)[::10]
        held.extend(seeds[seed] for seed in selected)
    # With exactly one seed per seat only one can be held out.
    return sorted(held) or [seeds[min(seeds)]]


def episodes(paths):
    seen = set()
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
            for name, group in groupby(map(json.loads, stream), lambda r: r["episode"]):
                if not name or name in seen:
                    raise ValueError(f"duplicate or non-contiguous episode {name!r}")
                seen.add(name)
                yield list(group)


def training_rows(game, source):
    seed = game[0]["seed"]
    seats = [[], []]
    for row in game:
        seat, chosen = row["seat"], row["chosen"]
        if (seat not in (0, 1) or seat != row["observation"]["seat"] or row["seed"] != seed
                or row["outcome"] not in (-1, 0, 1) or not isinstance(chosen, int)
                or not 0 <= chosen < len(row["legal_actions"])):
            raise ValueError("malformed or mislabeled arena decision")
        seats[seat].append(row)
    for turn in seats:
        if len({(r["policy"], r["outcome"]) for r in turn}) > 1:
            raise ValueError("policy or outcome changed mid-episode")
        if not turn or turn[0]["policy"] != source:
            continue
        # GAE with terminal outcome only, gamma=1, lambda=.95. One step
        # per decision by this seat; the opponent never enters its return.
        advantage, after = 0.0, turn[0]["outcome"]
        for row in reversed(turn):
            if source == "baseline":
                row["logp"] = row["value"] = 0.0
            logp, value = row["logp"], row["value"]
            if not (math.isfinite(logp) and logp <= 0 and -1 <= value <= 1):
                raise ValueError("invalid action likelihood or value")
            advantage = after - value + 0.95 * advantage
            row["advantage"] = advantage
            after = value
        yield from turn


def prepare(paths, directory, source):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("use an empty cache directory or omit input files to reuse it")
    fingerprint = None
    view = None
    seeds, buffer = {}, []
    shards = count = skipped = 0
    stats = []

    def flush():
        nonlocal shards
        shard = encode(buffer)
        shard["chosen"] = torch.tensor([r["chosen"] for r in buffer])
        shard["group"] = torch.tensor([seeds[r["seed"]] for r in buffer])
        shard["labels"] = torch.tensor([[r[k] for k in ("outcome", "logp", "value", "advantage")]
                                        for r in buffer], dtype=torch.float32)
        shard.update(format=FORMAT, fingerprint=fingerprint, source=source)
        torch.save(shard, directory / f"{shards:06d}.pt")
        shards += 1
        buffer.clear()

    for game in episodes(paths):
        for row in game:
            fp = rules(row)
            fingerprint = fingerprint or fp
            if fp != fingerprint:
                raise ValueError("mixed rulesets in trajectories")
        kept = 0
        for row in training_rows(game, source):
            perspective = opponent_view(row["observation"])
            view = view or perspective
            if perspective != view:
                raise ValueError("training cannot mix public and full opponent views")
            group = seeds.setdefault(row["seed"], len(seeds))
            if group == len(stats):
                stats.append([0, 0., 0.])
            stats[group][0] += 1
            stats[group][1] += row["advantage"]
            stats[group][2] += row["advantage"] ** 2
            count += 1
            kept += 1
            buffer.append(row)
            if len(buffer) == 2048:
                flush()
        skipped += len(game) - kept
    if len(seeds) < 2:
        raise ValueError("need at least two distinct seeds using the requested training policy")
    if buffer:
        flush()
    holdout = validation_groups(seeds)
    held = set(holdout)
    # Fit the advantage normalization exclusively on the training partition.
    n, total, square = (sum(stat[k] for i, stat in enumerate(stats) if i not in held) for k in range(3))
    manifest = dict(format=FORMAT, split_version=SPLIT_VERSION, fingerprint=fingerprint, source=source, opponent_view=view,
                    count=count, skipped=skipped, shards=shards, seeds=len(seeds), holdout=holdout,
                    mean=total / n, std=math.sqrt(max(square / n - (total / n)**2, 1e-8)))
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def batches(args, info, rng, split):
    held = torch.zeros(info["seeds"], dtype=torch.bool)
    held[info["holdout"]] = True
    shards = list(range(info["shards"]))
    if split == "train":
        rng.shuffle(shards)
    for shard_id in shards:
        data = torch.load(args.cache / f"{shard_id:06d}.pt", map_location="cpu", weights_only=True)
        if any(data[key] != info[key] for key in ("format", "fingerprint", "source")):
            raise ValueError("incompatible cache shard")
        ids = torch.arange(len(data["chosen"]))
        if split != "check":
            ids = ids[held[data["group"]] == (split == "validation")]
        if not ids.numel():
            continue
        # Limit padding on large draft or mulligan menus. Shuffle ties and batches each epoch.
        if split == "train":
            ids = ids[torch.randperm(ids.numel())]
        ids = ids[data["menus"].diff()[ids].argsort(stable=True)]
        chunks = list(ids.split(args.batch_size))
        if split == "train":
            rng.shuffle(chunks)
        for index in chunks:
            yield (batch(data, args.device, index), data["chosen"][index].to(args.device),
                   data["labels"][index].to(args.device))


def run(args, info, net, rng, split, optimizer=None):
    train = optimizer is not None
    net.train(train)
    count = 0
    sums = torch.zeros(4, device=args.device)
    error = torch.zeros((), device=args.device)
    start = time.perf_counter()
    with torch.set_grad_enabled(train):
        for inputs, chosen, labels in batches(args, info, rng, split):
            logits, value = net(*inputs)
            log_probs = logits.log_softmax(-1)
            logp = log_probs.gather(1, chosen[:, None]).squeeze(1)
            outcome, old_logp, old_value, advantage = labels.unbind(1)
            if split == "check":
                error = torch.maximum(error, (logp - old_logp).abs().max())
                error = torch.maximum(error, (value - old_value).abs().max())
                continue
            if args.objective == "ppo":
                ratio = (logp - old_logp).exp()
                adv = (advantage - info["mean"]) / info["std"]
                policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                target = old_value + advantage
            else:
                policy = -logp.mean()
                target = outcome
            value_loss = (value - target).square().mean()
            entropy = -(log_probs.exp() * log_probs).sum(1).mean()
            loss = policy + 0.25 * value_loss - (0.005 if args.objective == "ppo" else 0) * entropy
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            count += len(chosen)
            hits = (logits.argmax(-1) == chosen).float().mean()
            sums += torch.stack((policy, value_loss, entropy, hits)).detach() * len(chosen)
    if split == "check":
        if not float(error) < 0.002:
            raise ValueError(f"behavior logits or values do not match checkpoint ({float(error)})")
        return
    metrics = (sums / count).tolist()
    if not all(map(math.isfinite, metrics)):
        raise ValueError("non-finite model output")
    return dict(samples=count, decisions_s=round(count / (time.perf_counter() - start)),
                **dict(zip(("policy_loss", "value_mse", "entropy", "agreement"), metrics)))


def save_epoch(path, checkpoint):
    # Publish atomically. Never overwrite a checkpoint from a previous or
    # concurrent run; later epochs replace only this run's first candidate.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        tmp = Path(target.name)
        try:
            torch.save(checkpoint, target)
            target.close()
            if checkpoint["epoch"] == 1:
                path.hardlink_to(tmp)
            else:
                tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--objective", choices=("imitate", "ppo"), default="imitate")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    ppo = args.objective == "ppo"
    if ppo and not args.init:
        parser.error("PPO requires --init pointing to the exact sampling policy")
    if not args.prepare_only and not args.output:
        parser.error("--output required for training")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("output must be a new checkpoint path")
    if args.epochs is None:
        args.epochs = 1 if ppo else 3
    if args.batch_size <= 0 or args.epochs <= 0 or (args.lr is not None and not 0 < args.lr < math.inf):
        parser.error("batch size, epochs and learning rate must be positive")

    args.device = device_for(args.device)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    init = load_policy(args.init, args.device, trainable=True) if args.init else None
    source = init.digest if ppo else "baseline"
    if args.inputs:
        info = prepare(args.inputs, args.cache, source)
    else:
        info = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if info.get("split_version") != SPLIT_VERSION:
        raise ValueError("stale train/validation split; rebuild the cache from JSONL in a new directory")
    if (info["format"] != FORMAT or info["source"] != source
            or (init and (init.fingerprint != info["fingerprint"] or
                          init.opponent_view != info.get("opponent_view", "public")))):
        raise ValueError("cache, ruleset or sampling policy mismatch")
    print(json.dumps(dict(device=str(args.device), torch=torch.__version__, samples=info["count"],
                          ignored=info["skipped"], seeds=info["seeds"], held_out=len(info["holdout"]),
                          fingerprint=info["fingerprint"])), flush=True)
    if args.prepare_only:
        return
    net = init.net if init else Network().to(args.device)
    if ppo:
        run(args, info, net, rng, "check")
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr or (1e-4 if ppo else 0.003))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train = run(args, info, net, rng, "train", optimizer)
        val = run(args, info, net, rng, "validation")
        weights = net.state_dict()
        digest = digest_of(weights)
        save_epoch(args.output, dict(format=FORMAT, weights=weights, fingerprint=info["fingerprint"],
                                     digest=digest, epoch=epoch, parent=init.digest if init else None,
                                     opponent_view=info.get("opponent_view", "public"),
                                     objective=args.objective, train=train, validation=val))
        print(json.dumps(dict(epoch=epoch, train=train, validation=val, digest=digest)), flush=True)


if __name__ == "__main__":
    main()
