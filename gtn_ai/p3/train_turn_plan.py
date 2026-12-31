"""Fit a second estimate of continuing the turn from ordinary paired outcomes."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from . import comparison, model, tactics, timing
from .turn_plan import STATE
from .features import greedy_index
from .improve import read_trials
from .planning import Plan
from .rank import Ranker
from .train import save_epoch


def pack(paths, policy, secondary):
    # Reconstruct the decision just before timing and sequencing. The actual
    # rollout compares stopping with the final, possibly reordered active play.
    ranker = policy.ranker
    labels = ranker.labels
    spec = {k: v for k, v in policy.tactics.items() if k not in ("sequence", "timing")}
    anchor = model.Policy(policy.net, policy.fingerprint, policy.digest, policy.device, "full", spec)
    meta, codes, contexts, moves, targets, attributes = [], [], [], [], [], []
    names, weights, seeds = {}, [], []
    stream = read_trials(paths, policy, one_step=True)
    while batch := list(islice(stream, 128)):
        for row, (votes, _) in zip(batch, anchor.predict(batch), strict=True):
            actions, obs = row["legal_actions"], row["observation"]
            i, j = row["original"], row["other"]
            played = actions[i]["kind"] != "end_turn"
            act, stop = (i, j) if played else (j, i)
            if actions[act]["kind"] not in ("play_card", "use_trigger") or actions[stop]["kind"] != "end_turn":
                raise ValueError("expected end_turn trials")
            best = greedy_index(votes)
            score, votes[stop] = votes[stop], -float("inf")
            go = greedy_index(votes)
            menu = tactics.Menu(obs, budget=ranker.budget)
            left, src = menu.features(actions[stop])
            right, dst = menu.features(actions[go])
            contexts.append(menu.context)
            moves.append([b - a for a, b in zip(left, right, strict=True)])
            codes.append((labels.get(src, len(labels)), labels.get(dst, len(labels))))
            meta.append((votes[go] - score, best == go, played, go != act, obs["round"], len(actions)))
            values = Plan(obs).features(actions[act])
            attributes.append([(names.setdefault(k, len(names)), v) for k, v in values.items()])
            pair = comparison.paired_result(row)
            gain = pair["treatment"] - pair["control"]
            if secondary:
                if "rival_gain" not in pair:
                    raise ValueError("missing second continuation")
                gain = (1 - secondary) * gain + secondary * pair["rival_gain"]
            targets.append(-gain if played else gain)
            weights.append(row.get("eligible_sites", 1))
            seeds.append(row["seed"])
    if not targets:
        raise ValueError("no decisions")
    gap, original, played, changed, turn, options = torch.tensor(meta).T
    stop, go = torch.tensor(codes).T
    delta, context = torch.tensor(moves), torch.tensor(contexts)
    head = ranker.timing
    clipped, state = delta.clamp(-3, 3), context.clamp(-3, 3)
    base = ranker.gain(state, clipped, stop, go)
    factors = timing.factors(base, gap, original, state, clipped)
    ids = torch.nn.functional.one_hot(go, len(labels) + 1).float()
    # Preserve the training design matrix, including its identity scaling.
    design = torch.cat((factors, ids[:, :-1] * timing.CARD_SCALE), 1)
    coefficient = torch.cat((head.weight, head.bias[:-1] / timing.CARD_SCALE))
    estimate = torch.from_numpy(design.numpy() @ coefficient.numpy())
    chosen = torch.where(estimate.abs() > head.threshold, estimate > 0, original.bool())
    if not torch.equal(chosen, played.bool()):
        raise ValueError("stop choices do not match the supplied model")
    extra = np.zeros((len(seeds), len(names)), np.float32)
    for i, row in enumerate(attributes):
        for key, value in row:
            extra[i, key] = value
    x = np.column_stack([estimate, gap.clamp(-50, 50), original, played, changed, turn, options,
                         state, delta, ids, extra])
    useful = (np.count_nonzero(x, axis=0) > 40) & (np.std(x, axis=0) > 1e-5)
    counts = Counter(seeds)
    weight = np.asarray(weights, dtype=float) / [counts[s] for s in seeds]
    if not np.isfinite(x).all() or not useful.any() or min(weight) <= 0:
        raise ValueError("invalid examples")
    # Partial correction for sampling only a few sites in long games.
    return (np.ascontiguousarray(x[:, useful]), np.array(targets), np.sqrt(weight / weight.mean()),
            np.flatnonzero(useful), list(names), len(counts))


def compact(model, columns, names, kinds, threshold):
    depth, roots, nodes, terms = 0, [], [], {}

    def visit(node, level):
        nonlocal depth
        depth = max(depth, level)
        i = len(nodes)
        if "leaf_value" in node:
            nodes.append((0, 0., i, i, node["leaf_value"]))
            return i
        if node["decision_type"] != "<=":
            raise ValueError("expected numeric splits")
        col = int(columns[node["split_feature"]])
        if col >= STATE + kinds:
            key = names[col - STATE - kinds]
            col = STATE + kinds + terms.setdefault(key, len(terms))
        # The model compares floats against doubles. Round a cut downward
        # to preserve the exact <= test for float32 observations.
        cut = np.float32(node["threshold"])
        if float(cut) > node["threshold"]:
            cut = np.nextafter(cut, np.float32(-np.inf))
        nodes.append(None)
        left = visit(node["left_child"], level + 1)
        right = visit(node["right_child"], level + 1)
        nodes[i] = (col, float(cut), left, right, 0.)
        return i

    for tree in model.dump_model()["tree_info"]:
        roots.append(visit(tree["tree_structure"], 0))
    return dict(terms=list(terms), threshold=threshold, kinds=kinds, nodes=nodes, roots=roots, depth=depth)


def train(examples, kinds, threshold):
    import lightgbm

    x, y, weight, columns, keys, _ = examples
    data = lightgbm.Dataset(x, label=y, weight=weight)
    params = dict(objective="regression", learning_rate=.072, num_leaves=9, min_data_in_leaf=118,
                  lambda_l2=35, feature_fraction=.81, bagging_fraction=.93, bagging_freq=1,
                  deterministic=True, force_col_wise=True, max_bin=63, num_threads=1, verbosity=-1, seed=933)
    forest = lightgbm.train(params, data, num_boost_round=100)
    return compact(forest, columns, keys, kinds, threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.025)
    parser.add_argument("--continuation-weight", type=float, default=0.)
    args = parser.parse_args()
    if args.output.exists() or not 0 < args.threshold < 1 or not 0 <= args.continuation_weight <= 1:
        parser.error("choose a new output, a threshold in (0,1), and a continuation weight in [0,1]")
    torch.set_num_threads(1)
    p = model.load_policy(args.init)
    if p.opponent_view != "full" or p.ranker is None or p.ranker.timing is None or p.ranker.planning is not None:
        parser.error("expected a full-view battle model with a timing estimate and no planner")
    examples = pack(args.trials, p, args.continuation_weight)
    planner = train(examples, len(p.ranker.labels) + 1, args.threshold)
    summary = dict(samples=len(examples[1]), starts=examples[-1], trees=len(planner["roots"]),
                   opponent_weight=args.continuation_weight, threshold=args.threshold)
    data = torch.load(args.init, map_location="cpu", weights_only=True)
    spec = data["tactics"]
    spec["timing"]["planner"] = planner
    Ranker(spec)
    data.update(parent=p.digest, digest=model.digest_of(data["weights"], spec), tactics=spec, epoch=1,
                objective="continuation", train=summary)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_epoch(args.output, data)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
