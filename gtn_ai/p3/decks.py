"""Cross-fitted deck scores for draft interventions. Never used during a match."""
from __future__ import annotations

from array import array
from collections import Counter, defaultdict
from functools import lru_cache, partial

import torch

from . import packing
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


def _deck(x, event, hand, pile, profiles, *, ordered=False):
    # Center the cost curve, recovery and damage around a typical small duel
    # deck before forming quadratic terms. These are scales, not target quotas.
    center = (-1., 1., 4., 4., 1., 4., 1., 1., 3.)
    x["event", event] = 1.
    counts = Counter(hand + pile)
    stats = [0.] * len(center)
    for key, n in counts.items():
        x["card", key] = n
        if n > 1:
            x["extra", key] = .45 * (n - 1)
        for i, v in enumerate(profiles.get(key, ())):
            stats[i] += n * v
    for key, n in Counter(hand).items():
        x["hand", key] = n * .7
    if ordered:
        for j, key in enumerate(pile[:3]):
            draw = ("draw", key)
            x[draw] = x.get(draw, 0.) + .3 / (j + 1)
    for i, mean in enumerate(center):
        z = stats[i] = stats[i] - mean
        x["stat", i] = z * .3
        x["curve", i] = z * z * .12
        x["opening", event, i] = z * .45
    for key, n in counts.items():
        for i, z in enumerate(stats):
            x["context", key, i] = z * n * .13
    for key, n in counts.items():
        x["synergy", key, event] = n * .35
    return counts


def _projections(deal, profiles, source, opponent, isolate):
    seat, first, opening, opposing, (hand, pile), (other_hand, queue) = deal
    x = {"bias": 1., "seat": .5 - seat, "first": first - .5, ("source", source): 1.}
    counts = _deck(x, opening, hand, pile, profiles)
    if isolate:
        # Keep the same own deck. Remove initiative and opposing cards,
        # and move expected hand counts to the end to preserve feature order.
        avg = x.copy()
        avg["first"] = 0.
        for key in hand:
            avg.pop(("hand", key), None)
        for k, v in opponent(opposing, (), ()):
            avg[k] = avg.get(k, 0.) - v
        fraction = len(hand) / max(1, len(hand) + len(pile))
        for key, n in counts.items():
            avg["hand", key] = .7 * n * fraction

    for k, v in opponent(opposing, tuple(other_hand), tuple(queue)):
        x[k] = x.get(k, 0.) - v
    return (x, avg) if isolate else (x,)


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


def _chunk(job, *, profiles, isolate):
    source, lines = job
    columns, meta = {}, []
    row_ids, col_ids, values = array("i"), array("i"), array("f")

    # Aligned continuations usually share the entire opposing deal.
    # Key by actual contents, so changed hands or draw orders are never conflated.
    @lru_cache(256)
    def opponent(event, hand, queue):
        x = {}
        _deck(x, event, hand, queue, profiles, ordered=True)
        return x.items()

    idx = 0
    for seed, point, outcome, deal in map(decode_batch, lines):
        if outcome not in (0., .5, 1.) or deal[0] != seed % 2 or deal[1] not in (0, 1):
            raise ValueError("invalid draft outcome or seat")
        meta.append((seed, point, outcome, tuple(deal[2:4])))
        for features in _projections(deal, profiles, source, opponent, isolate):
            for k, v in features.items():
                if v:
                    col_ids.append(columns.setdefault(k, len(columns)))
                    values.append(v)
            row_ids.extend(array("i", [idx]) * (len(values) - len(row_ids)))
            idx += 1
    return source, meta, list(columns), row_ids, col_ids, values


def pack(paths, rows, profiles, isolate):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["seed"]].append(i)
    sparse, starts = packing.Columns(), {}
    pairs = [None] * len(rows)
    labels, folds = array("f"), array("i")
    width = 2 if isolate else 1
    encode = partial(_chunk, profiles=profiles, isolate=isolate)
    for source, meta, keys, ix, ci, v in packing.packed(encode, paths, 384):
        sparse.append(len(labels) * width, keys, ix, ci, v)
        for seed, point, outcome, openings in meta:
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
                        or outcome != row["treatment"] or openings != row["openings"]):
                    raise ValueError("draft replay does not match original trial")
                pairs[i] = (base, idx)
            if groups[seed] and openings != rows[groups[seed][0]]["openings"]:
                raise ValueError("opening events changed during the draft")
            labels.append(outcome - .5)
            folds.append(seed % 5)
    if any(p is None for p in pairs) or len(set(folds)) < 2:
        raise ValueError("missing interventions or insufficient independent seeds")
    x = torch.zeros(len(labels) * width, len(sparse.vocab))
    indices = tuple(torch.frombuffer(a, dtype=torch.int32) for a in (sparse.rows, sparse.cols))
    x[indices] = torch.frombuffer(sparse.values, dtype=torch.float32)
    return (x.view(len(labels), width, -1), torch.frombuffer(labels, dtype=torch.float32), torch.frombuffer(folds, dtype=torch.int32),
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
