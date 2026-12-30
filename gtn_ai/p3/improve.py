"""Fit action preferences to paired game outcomes, then distill into the existing policy."""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from .arena import decode_batch
from .decks import matchup_matrix, pick_features, profile
from .features import FORMAT, VOCAB, greedy_index, opponent_view, rules
from .model import _ranges, batch, device_for, digest_of, encode, load_policy
from .positions import snapshot
from .train import batches, save_epoch
from .trials import DRAFT_TARGETS, MULTI_SITE, stage


class NoImprovement(ValueError):
    """The matched decisions give no reason to fit another model."""


def read_trials(paths, policy, previous=(), *, one_step=False):
    seen = {r["seed"] for r in previous}
    focus = previous[0]["stage"] if previous else None

    def check(row):
        if (stage(row) != focus or row["stage"] != focus
                or rules(row) != policy.fingerprint or opponent_view(row["observation"]) != "full"
                or row["original"] == row["other"]
                or any(not 0 <= row[k] < len(row["legal_actions"]) for k in ("original", "other"))
                or not {row["control"], row["treatment"]} <= {0, 0.5, 1}):
            raise ValueError("incompatible trial or mixed stages")

    for path in paths:
        with gzip.open(path, "rb") as stream:
            for packet in map(decode_batch, stream):
                seed = packet["seed"]
                if seed in seen:
                    raise ValueError("duplicate trial seed")
                seen.add(seed)
                sites = packet.get("sites", (packet,))
                if not sites or (len(sites) > 1 and sites[0]["stage"] not in MULTI_SITE):
                    raise ValueError("invalid intervention group")
                focus = focus or sites[0]["stage"]
                control = {k: sites[0][k] for k in ("seat", "policy", "control")}
                for row in sites:
                    if row["seed"] != seed or any(row[k] != v for k, v in control.items()):
                        raise ValueError("inconsistent control line")
                    check(row)
                    # Treat the entire tree as one seed. Both initial moves can
                    # benefit from an improved follow-up, even the original move.
                    children = row.pop("followups", {})
                    if not one_step:
                        for arm, branch in children.items():
                            check(branch)
                            if (focus != "battle" or arm not in ("control", "treatment")
                                    or branch["control"] != row[arm]
                                    or any(branch[k] != row[k] for k in ("seed", "seat", "policy"))
                                    or any(branch["observation"][k] != row["observation"][k]
                                           for k in ("round", "current_player"))):
                                raise ValueError("unrelated follow-up decision")
                            row[arm] = max(row[arm], branch["treatment"])
                    yield row
                    if not one_step:
                        yield from children.values()


def reroll_features(player):
    """Value a redraw relative to this pool and the remaining draft, during fitting only."""
    pool = player["draft_options"]
    kind = pool[0]["card_type"]
    target, budget = player["draft_target"], player["rerolls"]
    left = target - len(player["draft_picks"])
    picked = Counter(c["card_type"] for c in player["draft_picks"])
    yield ("draw", kind), 1.
    yield ("available", budget), 1.
    for name, x in (("draws", budget / 3), ("left", left / target), ("per", min(1., budget / left)),
                    ("near", left <= 3), ("last", left == 1), ("fresh", not picked[kind])):
        if x:
            yield (name,), x
            yield ("draw", kind, name), x
    for card in pool:
        yield ("set", card["def_id"]), .6
    for name, count in picked.items():
        yield ("picked", name), count / 3


def pack_trials(args, policy):
    # Keep only labels once the encoder has consumed each complete position.
    rows, current, split, picks = [], 0, None, []
    profiles = {}
    # Keep only nonzeros until the number of different pools/cards is known.
    columns, slots, keys, values = {}, [], [], []
    start = 0

    def consume(paths):
        nonlocal start
        for row in read_trials(paths, policy, rows, one_step=args.one_step):
            rows.append({k: row[k] for k in ("stage", "seed", "original", "other", "control", "treatment")})
            if args.positions and row["stage"] == "battle":
                rows[-1]["snapshot"] = snapshot(row["observation"])
            elif args.positions and row["stage"] == "draft":
                obs = row["observation"]
                rows[-1]["openings"] = tuple(obs[k]["opening_event"]["id"] for k in ("self", "opponent"))
                player = obs["self"]
                for card in player["draft_picks"] + player["draft_options"]:
                    if card["def_id"] not in profiles:
                        profiles[card["def_id"]] = profile(card)
            if row["stage"] == "opening" and args.field_trials:
                # Event refreshes share their budget with later card offers.
                for i, action in enumerate(row["legal_actions"]):
                    if action["kind"] == "reroll_opening_event":
                        slots.append(start + i)
                        amount = row["observation"]["self"]["rerolls"]
                        keys.append(columns.setdefault(amount, len(columns)))
                        values.append(1.)
                start += len(row["legal_actions"])
            elif args.draft_targets == "budget" and row["stage"] == "draft":
                context = list(pick_features(row["observation"])) if args.field_trials else None
                for i, action in enumerate(row["legal_actions"]):
                    if action["kind"] == "draft_reroll":
                        for key, weight in reroll_features(row["observation"]["self"]):
                            slots.append(start + i)
                            keys.append(columns.setdefault(key, len(columns)))
                            values.append(1.5 * weight)
                    elif context:
                        picks.append((start + i, *context[action["payload"]["candidate_slot"]]))
                start += len(row["legal_actions"])
            elif args.draft_targets == "cards":
                rows[-1]["reroll"] = next((i for i, a in enumerate(row["legal_actions"])
                                            if a["kind"] == "draft_reroll"), None)
            yield row

    def menus():
        nonlocal current, split
        yield from consume(args.trials)
        if not rows:
            raise NoImprovement("no matched decisions")
        if args.field_trials:
            split = len(rows)
            yield from consume(args.field_trials)
            if split == len(rows):
                raise NoImprovement("no field trials")
        current = len(rows)
        if args.evidence:
            yield from consume(args.evidence)

    data = encode(menus())
    if picks:
        data["matchups"] = matchup_matrix(picks, start)
    if split is not None:
        data["field_start"] = split
    if profiles:
        data["draft_profiles"] = profiles
    if slots:
        budget = torch.zeros(start, len(columns))
        budget.index_put_((torch.tensor(slots), torch.tensor(keys)), torch.tensor(values), accumulate=True)
        data["budget"] = budget
    return rows, data, current


def action_differences(rows, data, extra, gain):
    # Reuse the exact encoded action features. Each menu starts with a
    # state bag, followed by the action bags in the server's original order.
    menus = data["menus"].long()
    actions = torch.ones(len(data["offsets"]) - 1, dtype=torch.bool)
    actions[menus[:-1]] = False
    offsets = menus - torch.arange(len(menus))
    bounds, flat = _ranges(data["offsets"], actions.nonzero().flatten())
    positions = torch.repeat_interleave(torch.arange(len(bounds) - 1), bounds.diff())
    nonzero = data["weights"][flat] != 0
    positions, flat = positions[nonzero], flat[nonzero]
    keys, values = data["ids"][flat].long(), data["weights"][flat]
    # Stable first-seen column order preserves existing training runs.
    first = torch.full((VOCAB,), len(keys))
    first.scatter_reduce_(0, keys, torch.arange(len(keys)), reduce="amin")
    columns = first.argsort()[:(first < len(keys)).sum()]
    first[columns] = torch.arange(len(columns))
    pairs = offsets[:-1, None] + torch.tensor([(r["original"], r["other"]) for r in rows])
    n = int(offsets[-1])
    keep = slice(None)
    if rows[0]["stage"] == "battle":
        # The battle objective only assigns credit to the two moves tried.
        # Avoid materializing a dense matrix for all their legal alternatives.
        keep = pairs.flatten()
        selected = torch.full((n,), -1)
        selected[keep] = torch.arange(len(keep))
        positions = selected[positions]
        mask = positions >= 0
        positions, keys, values = positions[mask], keys[mask], values[mask]
        n = len(keep)
        pairs = torch.arange(n).view(-1, 2)
    x = torch.zeros(n, len(columns))
    x.index_put_((positions, first[keys]), values, accumulate=True)
    x.clamp_(-1, 1)
    if extra:
        x = torch.cat((x, torch.cat(extra)[keep]), dim=1)
    if "matchups" in data:
        x = torch.cat((x, data.pop("matchups")), dim=1)
    if "budget" in data:
        x = torch.cat((x, data["budget"]), dim=1)
    features = x[pairs[:, 1]] - x[pairs[:, 0]]
    outcome = gain if gain is not None else torch.tensor([row["treatment"] - row["control"] for row in rows])
    return x, offsets, features, outcome


def estimate(features, outcome, ridge):
    gram = features.T @ features
    gram.diagonal().add_(ridge)
    inverse = torch.linalg.inv(gram)
    coef = inverse @ (features.T @ outcome)
    noise = (outcome - features @ coef).square().mean()
    return coef, inverse * noise


def field_targets(reference, x, offsets, differences, outcomes, split, args):
    """Estimate changes separately before mixing. A large disagreement is
    evidence for retaining the current decision, not for memorizing a rival.
    """
    current = len(reference)
    ids = torch.arange(len(differences))
    field = (ids >= split) & (ids < current)

    def effect(mask):
        ridge = args.ridge * int(mask.sum()) / len(mask)
        return estimate(differences[mask], outcomes[mask], ridge)

    history, old_cov = effect(~field)
    public, field_cov = effect(field)
    weight = args.field_weight
    cov = old_cov * (1 - weight) ** 2 + field_cov * weight ** 2
    old = torch.tensor(reference) + offsets[:current]
    indices = torch.repeat_interleave(torch.arange(current), offsets[:current + 1].diff())
    delta = x[:offsets[current]] - x[old[indices]]
    a, b = (delta @ torch.stack([history, public], 1)).T
    error = ((delta @ cov) * delta).sum(-1).clamp_min(0).sqrt()
    merit = torch.lerp(a, b, weight) - args.disagreement * (a - b).abs() - args.caution * error
    # Ties prefer the incumbent, then the first legal option in menu order.
    peak = torch.zeros(current)
    peak.scatter_reduce_(0, indices, merit, reduce="amax")
    best = torch.full((current,), len(merit))
    candidates = (merit >= peak[indices]).nonzero().flatten()
    best.scatter_reduce_(0, indices[candidates], candidates, reduce="amin")
    chosen = torch.where(peak > 0, best, old)
    return chosen - offsets[:current], int((chosen != old).sum())


@torch.no_grad()
def targets(rows, data, net, args, current, gain=None):
    # Optional interaction terms use the incumbent's frozen representation
    # of this actual position, including opponent hand and deck information.
    reference, extra = [], []
    for ids in torch.arange(len(rows) if args.context else current).split(args.batch_size):
        keys, offsets, weights, states, actions, valid = batch(data, "cpu", ids)
        features = net.emb(keys, offsets, per_sample_weights=weights)
        x, _ = net.representations(features, states, actions, valid)
        if len(reference) < current:
            scores = net.score(x).squeeze(-1).masked_fill(~valid, -1e9)
            reference.extend(map(greedy_index, scores.tolist()))
        if args.context:
            extra.append(x[valid].tanh())
    x, offsets, differences, outcomes = action_differences(rows, data, extra, gain)
    if args.field_trials:
        labels, changed = field_targets(reference[:current], x, offsets, differences, outcomes,
                                        data["field_start"], args)
        if not changed:
            raise NoImprovement("no changes supported across opponents")
        return labels, changed
    coef, cov = estimate(differences, outcomes, args.ridge)
    if rows[0]["stage"] == "battle":
        # Focused trials compare near ties. Extrapolating to the whole menu
        # can label untested actions (e.g. healing the opponent) as optimal.
        pairs = torch.tensor([(r["original"], r["other"]) for r in rows[:current]])
        if pairs[:, 0].tolist() != reference[:current]:
            raise ValueError("battle trials must use the initial policy, pass older pairs via --evidence")
        delta = differences[:current]
        # Smooth preference around the uncertainty threshold. Weak evidence
        # should not teach the network that one move is always correct.
        error = ((delta @ cov) * delta).sum(1).clamp_min(0).sqrt()
        strength = (delta @ coef) / error.clamp_min(1e-6) - args.caution
        changed = int((strength > 0).sum())
        if not changed:
            raise NoImprovement("no supported changes in the paired evidence")
        return (pairs, (2 * strength).sigmoid()), changed

    labels = []
    changed = 0
    # Historical pairs inform the payoff estimate but their old menu
    # distribution must not displace the current policy's decisions.
    for i, old in enumerate(reference[:current]):
        delta = x[offsets[i]:offsets[i + 1]] - x[offsets[i] + old]
        error = ((delta @ cov) * delta).sum(1).clamp_min(0).sqrt()
        gain = delta @ coef - args.caution * error
        row = rows[i]
        if args.draft_targets == "tested":
            # Require an actual rollout of the proposed replacement at this menu.
            if old != row["original"]:
                raise ValueError("tested targets need the incumbent's picks; pass older trials via --evidence")
            alt = row["other"]
            best = alt if gain[alt] > 0 else old
        elif row.get("reroll") == old:
            best = old
        else:
            # A redraw spends a shared budget. An average across pools and
            # remaining picks can erase the incumbent's timing policy.
            if row.get("reroll") is not None:
                gain[row["reroll"]] = -math.inf
            best = int(gain.argmax()) if gain.max() > 0 else old
        changed += int(best != old)
        labels.append(best)
    if not changed:
        raise NoImprovement("no supported changes in the paired evidence")
    return torch.tensor(labels), changed


@torch.no_grad()
def preferences(rows, data, net, size, gain=None):
    """Compare just the two evaluated actions, relative to the incumbent's own odds."""
    pairs = torch.tensor([(r["original"], r["other"]) for r in rows])
    if gain is None:
        gain = torch.tensor([r["treatment"] - r["control"] for r in rows], dtype=torch.float32)
    if not (gain > 0).any():
        raise NoImprovement("no alternative beat the incumbent in these trials")
    margins = []
    for ids in torch.arange(len(rows)).split(size):
        logits, _ = net(*batch(data, "cpu", ids))
        if list(map(greedy_index, logits.tolist())) != pairs[ids, 0].tolist():
            raise ValueError("preferences require decisions made by the initial policy")
        margins.append(logits.gather(1, pairs[ids]).diff().flatten())
    return pairs, torch.cat(margins), gain


def preference_loss(logits, targets, ids):
    pairs, margins, gain = [t[ids].to(logits.device) for t in targets]
    a, b = logits.log_softmax(-1).gather(1, pairs).unbind(1)
    # A draw vs a win carries half the weight. Equal outcomes give no
    # preference, even when the incumbent was confident about its choice.
    return F.binary_cross_entropy_with_logits(b - a - margins, (gain.sign() + 1) / 2, weight=gain.abs())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", nargs="+", type=Path)
    p.add_argument("--evidence", nargs="+", type=Path, default=[],
                   help="older pairs for this stage, used only to estimate action effects")
    p.add_argument("--field-trials", type=Path, nargs="+",
                   help="independent opponent pool for opening trials or budget-aware draft training")
    p.add_argument("--field-weight", type=float, help="weight of the second group (default 0.5)")
    p.add_argument("--disagreement", type=float, help="penalty per point of disagreement (default 0.25)")
    p.add_argument("--init", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path, help="rehearsal positions from the same ruleset")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", help="optimizer device; effect estimation stays on CPU")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--ridge", type=float, help="regularization for the effect estimator (default 12)")
    p.add_argument("--caution", type=float, help="uncertainty penalty in standard errors (default 1)")
    p.add_argument("--draft-targets", choices=DRAFT_TARGETS, default="all",
                   help="consider all moves, keep rerolls, compare tested alternatives or model the redraw budget")
    p.add_argument("--one-step", action="store_true", help="ignore all follow-ups for a matched ablation")
    p.add_argument("--preference-weight", type=float, help="learn relative action odds directly from paired results")
    p.add_argument("--positions", nargs="+", type=Path,
                   help="matching deal or battle traces generated with --record-positions")
    p.add_argument("--position-weight", type=float, help="forecast weight (draft .72, battle .65)")
    p.add_argument("--forecast-cache", type=Path, help="reuse held-out battle position estimates in this directory")
    p.add_argument("--isolate-deck", action="store_true",
                   help="discount variation in opponents, first player and random opening hands")
    p.add_argument("--context", action="store_true", help="condition action effects on the current position")
    args = p.parse_args(argv)
    if args.output.exists() or args.epochs <= 0 or not 0 < args.lr < math.inf:
        p.error("use a new output path and positive training parameters")
    if args.position_weight is not None and (not args.positions or not 0 < args.position_weight <= 1):
        p.error("--position-weight requires --positions and a weight in (0, 1]")
    if args.field_trials:
        args.field_weight = .5 if args.field_weight is None else args.field_weight
        args.disagreement = .25 if args.disagreement is None else args.disagreement
        if not 0 < args.field_weight < 1 or not 0 <= args.disagreement < math.inf:
            p.error("use a weight in (0,1) and a finite nonnegative disagreement penalty")
    elif args.field_weight is not None or args.disagreement is not None:
        p.error("field weights and disagreement require --field-trials")
    if args.preference_weight is not None:
        if not 0 < args.preference_weight < math.inf:
            p.error("--preference-weight must be finite and positive")
        if (args.evidence or args.field_trials or args.context or args.draft_targets != "all"
                or args.ridge is not None or args.caution is not None):
            p.error("preference updates cannot use the regression teacher or historical evidence")
    else:
        args.ridge = 12 if args.ridge is None else args.ridge
        args.caution = 1. if args.caution is None else args.caution
        if not 0 < args.ridge < math.inf or not 0 <= args.caution < math.inf:
            p.error("use finite positive regularization and a nonnegative caution penalty")
    args.batch_size, args.device = 128, device_for(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    policy = load_policy(args.init, trainable=True)
    info = json.loads((args.cache / "manifest.json").read_text())
    if (info["fingerprint"] != policy.fingerprint or info.get("opponent_view") != "full"
            or policy.opponent_view != "full"):
        p.error("expected a full-view policy and matching rehearsal data")
    rows, data, current = pack_trials(args, policy)
    if args.draft_targets != "all" and rows[0]["stage"] != "draft":
        p.error("--draft-targets requires draft trials")
    if args.field_trials and rows[0]["stage"] != "opening" and args.draft_targets != "budget":
        p.error("--field-trials requires opening trials or --draft-targets budget")
    if args.isolate_deck and (not args.positions or rows[0]["stage"] != "draft"):
        p.error("--isolate-deck requires draft trials with --positions")
    summary = dict(stage=rows[0]["stage"], trials=current, seed=args.seed, epochs=args.epochs, lr=args.lr,
                   outcome_changes=sum(r["control"] != r["treatment"] for r in rows[:current]))
    gain = None
    if args.forecast_cache and (not args.positions or rows[0]["stage"] != "battle"):
        p.error("--forecast-cache requires --positions for battle trials")
    if args.positions:
        if rows[0]["stage"] == "battle":
            if args.preference_weight is None or len(args.positions) != len(args.trials):
                p.error("battle estimates require --preference-weight and one positions file per trials file")
            from .value import gains

            weight = args.position_weight or .65
            gain = gains(args.positions, rows, weight, args.device, cache=args.forecast_cache)
        elif rows[0]["stage"] == "draft":
            from .decks import gains

            weight = args.position_weight or .72
            gain = gains(args.positions, rows, data.pop("draft_profiles"), weight, args.isolate_deck)
            if args.isolate_deck:
                summary["isolate_deck"] = True
        else:
            p.error("position targets require draft or battle trials")
        summary["position_weight"] = weight
    if args.preference_weight is not None:
        labels = preferences(rows, data, policy.net, args.batch_size, gain)
        summary.update(preference_weight=args.preference_weight, better=int((labels[2] > 0).sum()))
    else:
        labels, changed = targets(rows, data, policy.net, args, current, gain)
        summary.update(revised=changed, context=args.context, ridge=args.ridge, caution=args.caution)
    if args.field_trials:
        summary.update(field_trials=current - data["field_start"], field_weight=args.field_weight,
                       disagreement=args.disagreement)
    summary["roots"] = len({r["seed"] for r in rows[:current]})
    summary["device"] = str(args.device)
    if summary["stage"] == "draft" and args.preference_weight is None:
        summary["draft_targets"] = args.draft_targets
    if args.evidence:
        summary["historical"] = len(rows) - current
    print(json.dumps(summary), flush=True)
    policy.net.to(args.device)
    net = copy.deepcopy(policy.net).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    # Rehearse old decisions on unrelated positions to limit forgetting.
    def replay():
        while True:
            for inputs, _, _ in batches(args, info, rng, "train"):
                with torch.no_grad():
                    scores, values = policy.net(*inputs)
                yield inputs, scores, values
    memory = replay()
    for _ in range(args.epochs):
        for ids in torch.randperm(current).split(args.batch_size):
            inputs, scores, values = next(memory)
            old, value = net(*inputs)
            retain = F.kl_div((old / 2).log_softmax(-1), (scores / 2).softmax(-1), reduction="batchmean")
            logits, _ = net(*batch(data, args.device, ids))
            if args.preference_weight is not None:
                task = args.preference_weight * preference_loss(logits, labels, ids)
            elif summary["stage"] == "battle":
                pairs, probability = labels
                # Normalize over every legal action, assigning probability
                # mass only to the two choices played through to the end.
                first, second = logits.log_softmax(-1).gather(1, pairs[ids].to(args.device)).unbind(1)
                task = -torch.lerp(first, second, probability[ids].to(args.device)).mean()
            else:
                task = F.cross_entropy(logits, labels[ids].to(args.device))
            loss = task + 4 * retain + F.mse_loss(value, values)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite update")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    weights = net.cpu().state_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_epoch(args.output, dict(weights=weights, digest=digest_of(weights), parent=policy.digest,
                                format=FORMAT, fingerprint=policy.fingerprint, epoch=1,
                                objective="paired", opponent_view="full", train=summary))


if __name__ == "__main__":
    main()
