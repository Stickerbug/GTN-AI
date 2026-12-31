"""Cross-fitted deck scores for draft interventions. Never used during a match."""
from __future__ import annotations

import gzip
from array import array
from collections import Counter, defaultdict

import torch

from .arena import decode_batch
from .composition import curve


def profile(card):
    """Shared axes for interactions. Cards retain their identity as well."""
    energy, magic = card.get("cost_e") or 0, card.get("cost_m") or 0
    damage = (card.get("base_damage") or 0) * max(1, card.get("base_hits", 1))
    kind = card.get("card_type")
    return (energy / 4 - .5, magic / 3, energy <= 1, energy >= 4, card.get("base_heal", 0) / 12,
            damage / 16, kind == "thorn" and magic > 0, kind == "root" and magic > 0, magic > 0)


def pick_features(obs):
    """Use only picks already visible at this turn. A second copy can
    help for one card and hurt for another. Do not assign a global price.
    """
    own = obs["self"]
    mine = Counter(c["def_id"] for c in own["draft_picks"])
    seen = obs["opponent"]["draft_picks"]
    enemy = Counter(c["def_id"] for c in seen)
    damage, healing, magic, energy, _, equipment = curve(seen)
    pressure = [energy, magic, damage, healing, equipment]
    for card in own["draft_options"]:
        key = card["def_id"]
        yield key, [min(2, mine[key]), enemy[key], *pressure]


def matchup_matrix(picks, count):
    slots, names, values = zip(*picks)
    ids = {key: i for i, key in enumerate(dict.fromkeys(names))}
    x = torch.tensor(values, dtype=torch.float32)
    x[:, 1:] *= .45
    x = x.clamp_(-2, 2) * 1.25
    matrix = torch.zeros(count, len(ids) * x.shape[1])
    columns = torch.tensor([ids[k] for k in names])[:, None] + len(ids) * torch.arange(x.shape[1])
    matrix[torch.tensor(slots)[:, None], columns] = x
    return matrix


def features(deal, profiles, source):
    seat, first, opening, opposing, mine, theirs = deal
    x = Counter({"bias": 1., "seat": .5 - seat, "first": first - .5, ("source", source): 1.})
    # Center the cost curve, recovery and damage around a typical small duel
    # deck before forming quadratic terms. These are scales, not target quotas.
    center = (-1., 1., 4., 4., 1., 4., 1., 1., 3.)

    def side(sign, event, cards):
        hand, pile = cards
        x["event", event] += sign
        counts = Counter(hand + pile)
        stats = [0.] * len(center)
        for key, n in counts.items():
            x["card", key] += sign * n
            if n > 1:
                x["extra", key] += sign * .45 * (n - 1)
            for i, v in enumerate(profiles.get(key, ())):
                stats[i] += n * v
        for key, n in Counter(hand).items():
            x["hand", key] += sign * n * .7
        # Own pile is unordered. Only the opponent's projected queue is ordered.
        if sign < 0:
            for j, key in enumerate(pile[:3]):
                x["draw", key] -= .3 / (j + 1)
        for i, mean in enumerate(center):
            z = stats[i] = stats[i] - mean
            x["stat", i] += sign * z * .3
            x["curve", i] += sign * z * z * .12
            x["opening", event, i] += sign * z * .45
        for key, n in counts.items():
            for i, z in enumerate(stats):
                x["context", key, i] += sign * z * n * .13
        for key, n in counts.items():
            x["synergy", key, event] += sign * n * .35

    side(1, opening, mine)
    side(-1, opposing, theirs)
    return x


def isolated(deal, profiles, source):
    # Remove the opposing deck and first move. Replace a lucky or unlucky
    # opening hand with the expected count of each card in a random hand.
    seat, _, opening, opposing, (hand, pile), _ = deal
    cards = hand + pile
    average = (seat, .5, opening, opposing, ([], cards), ([], []))
    x = features(average, profiles, source)
    fraction = len(hand) / max(1, len(cards))
    for key, count in Counter(cards).items():
        x["hand", key] = .7 * count * fraction
    return x


def intervention(row, profiles):
    from .comparison import paired_result

    if row["stage"] != "draft":
        raise ValueError("expected a draft decision")
    obs = row["observation"]
    sample = paired_result(row)
    sample["openings"] = tuple(obs[side]["opening_event"]["id"] for side in ("self", "opponent"))
    for cards in (obs["self"]["draft_picks"], obs["self"]["draft_options"], obs["opponent"]["draft_picks"]):
        for card in cards:
            if card["def_id"] not in profiles:
                profiles[card["def_id"]] = profile(card)
    return sample


def pack(paths, rows, profiles, isolate):
    """Join by seed and site, including the effect of every subsequent pick."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["seed"]].append(i)
    columns, starts = {}, {}
    pairs = [None] * len(rows)
    row_ids, col_ids, values = array("i"), array("i"), array("f")
    labels, folds = array("f"), array("i")
    encoders = (features, isolated) if isolate else (features,)
    for source, path in enumerate(paths):
        with gzip.open(path, "rb") as stream:
            for seed, point, outcome, deal in map(decode_batch, stream):
                if outcome not in (0., .5, 1.) or deal[0] != seed % 2 or deal[1] not in (0, 1):
                    raise ValueError("invalid draft outcome or seat")
                idx = len(labels)
                if point is None:
                    if seed in starts:
                        raise ValueError("duplicate pregame seed")
                    starts[seed] = (source, idx)
                else:
                    if not 0 <= point < len(groups[seed]) or seed not in starts:
                        raise ValueError("unexpected draft replay")
                    file, base = starts[seed]
                    i = groups[seed][point]
                    row = rows[i]
                    if (source != file or pairs[i] is not None or labels[base] + .5 != row["control"]
                            or outcome != row["treatment"] or tuple(deal[2:4]) != row["openings"]):
                        raise ValueError("draft replay does not match original trial")
                    pairs[i] = (base, idx)
                if groups[seed] and tuple(deal[2:4]) != rows[groups[seed][0]]["openings"]:
                    raise ValueError("opening events changed during the draft")
                for offset, encoder in enumerate(encoders):
                    for k, v in encoder(deal, profiles, source).items():
                        if v:
                            row_ids.append(idx * len(encoders) + offset)
                            col_ids.append(columns.setdefault(k, len(columns)))
                            values.append(v)
                labels.append(outcome - .5)
                folds.append(seed % 5)
    if any(p is None for p in pairs) or len(set(folds)) < 2:
        raise ValueError("missing interventions or insufficient independent seeds")
    x = torch.zeros(len(labels) * len(encoders), len(columns))
    indices = tuple(torch.frombuffer(a, dtype=torch.int32) for a in (row_ids, col_ids))
    x[indices] = torch.frombuffer(values, dtype=torch.float32)
    return (x.view(len(labels), len(encoders), -1), torch.frombuffer(labels, dtype=torch.float32), torch.frombuffer(folds, dtype=torch.int32),
            torch.tensor(pairs))


def gains(paths, rows, profiles, weight, isolate=False):
    tables, y, folds, pairs = pack(paths, rows, profiles, isolate)
    x = tables[:, 0]
    predicted = torch.zeros_like(y)
    if isolate:
        own = torch.zeros_like(y)
    for fold in range(5):
        test = folds == fold
        if test.any():
            train = x[~test]
            gram = train.T @ train
            gram.diagonal().add_(72)
            coef = torch.linalg.solve(gram, train.T @ y[~test])
            predicted[test] = x[test] @ coef
            if isolate:
                own[test] = tables[:, 1][test] @ coef
    # Each target combines the actual score and a held-out forecast. Both
    # continuations and every other decision for their seed share the fold.
    observed = y[pairs] + .5
    if isolate:
        # A control variate: discount only the difference in extraneous
        # fortune inside each pair, keeping the actual game score as evidence.
        def center(v):
            return v - v.mean(1, keepdim=True)

        observed -= center(predicted[pairs] - own[pairs])
        forecast = .5 + center(own[pairs])
    else:
        forecast = predicted.clamp(-.5, .5)[pairs] + .5
    result = torch.lerp(observed, forecast, weight)
    return result[:, 1] - result[:, 0]
