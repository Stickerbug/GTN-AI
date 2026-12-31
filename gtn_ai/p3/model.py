"""Shared policy-state and variable-action encoder used for training and serving."""
from __future__ import annotations

import hashlib
import json
from array import array

import torch
from torch import nn

from .features import EMBEDDINGS, FORMAT, VOCAB, menu_features, rules


def encode(rows, *, group_actions=False):
    """CSR-like packing. Each menu is one state bag followed by its legal action bags."""
    ids, weights, offsets, menus = array("i"), array("f"), [0], [0]

    groups = []
    key_buffer, weight_buffer = [], []

    def flush():
        ids.fromlist(key_buffer)
        weights.fromlist(weight_buffer)
        key_buffer.clear()
        weight_buffer.clear()

    def bag(features):
        for key, weight in features:
            key_buffer.append(key)
            weight_buffer.append(weight)
        offsets.append(len(ids) + len(key_buffer))

    for row in rows:
        keys = [] if group_actions else None
        if group_actions:
            groups.append(keys)
        for features in menu_features(row, keys):
            bag(features)
        menus.append(len(offsets) - 1)
        # Buffer only a few menus. A training stream can be far larger
        # than an inference batch and must not keep every Python object.
        if len(key_buffer) >= 65536:
            flush()
    flush()
    data = {
        "ids": torch.frombuffer(ids, dtype=torch.int32),
        "weights": torch.frombuffer(weights, dtype=torch.float32),
        "offsets": torch.tensor(offsets, dtype=torch.int32),
        "menus": torch.tensor(menus, dtype=torch.int32),
    }
    if group_actions:
        data["groups"] = groups
    return data


def _ranges(offsets, index):
    starts = offsets.index_select(0, index)
    lengths = offsets.index_select(0, index + 1) - starts
    new = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    flat = torch.arange(new[-1]) + torch.repeat_interleave(starts - new[:-1], lengths)
    return new, flat


def batch(data, device, index=None):
    """Gather variable length features on CPU. Pad only the last action-scoring step."""
    ids, weights = data["ids"], data["weights"]
    menus, offsets = data["menus"], data["offsets"]
    if index is not None:
        menus, bags = _ranges(menus, index)
        offsets, flat = _ranges(offsets, bags)
        ids, weights = ids.index_select(0, flat), weights.index_select(0, flat)
    sizes = menus.diff() - 1
    slots = torch.arange(sizes.max())
    valid = slots < sizes[:, None]
    actions = (menus[:-1, None] + 1 + slots).masked_fill(~valid, 0)
    return tuple(t.to(device, non_blocking=True) for t in
                 (ids.long(), offsets.long(), weights, menus[:-1].long(), actions, valid))


class Network(nn.Module):
    """Pool the complete offer into context so even a reroll can depend on its quality."""

    def __init__(self, vocabulary=EMBEDDINGS):
        super().__init__()
        if vocabulary not in (VOCAB, EMBEDDINGS):
            raise ValueError("unexpected P3 embedding table size")
        d = 64
        self.emb = nn.EmbeddingBag(vocabulary, d, mode="sum", include_last_offset=True)
        self.state = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU())
        self.action = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1, bias=False))
        self.value = nn.Sequential(nn.Linear(d, 1), nn.Tanh())

    def forward(self, ids, offsets, weights, states, actions, valid):
        features = self.emb(ids, offsets, per_sample_weights=weights)
        return self.score_features(features, states, actions, valid)

    def representations(self, features, states, actions, valid):
        state = self.state(features[states])
        options = self.action(features)[actions]
        pooled = (options * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        context = self.context(torch.cat((state, pooled), -1))
        return torch.cat((options, options * context.unsqueeze(1)), -1), context

    def score_features(self, features, states, actions, valid):
        x, context = self.representations(features, states, actions, valid)
        logits = self.score(x).squeeze(-1).masked_fill(~valid, -1e9)
        return logits, self.value(context).squeeze(-1)


def device_for(name):
    device = torch.device(name)
    # Even accelerator runs gather small variable-length indices on the CPU.
    torch.set_num_threads(1)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda device unavailable; check the vendor PyTorch/DTK build")
    # Explicitly fail on an unsupported device, never silently fall back.
    torch.empty(1, device=device)
    return device


def digest_of(state, tactics=None, draft=None):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().data)
    for prefix, data in ((b"battle-comparison-v1", tactics), (b"draft-comparison-v1", draft)):
        if data is None:
            continue
        spec = dict(data)
        weights = spec.pop("coefficients")
        digest.update(prefix)
        digest.update(json.dumps(spec, sort_keys=True, allow_nan=False).encode())
        digest.update(weights.detach().cpu().contiguous().numpy().data)
    return digest.hexdigest()


class Policy:
    def __init__(self, net, fingerprint, digest, device, opponent_view, tactics=None, draft=None, *, parent=None):
        self.net = net.eval()
        self.fingerprint = fingerprint
        self.digest = digest
        self.parent = parent
        self.opponent_view = opponent_view
        self.device = device
        self.draft = draft
        self.composer = None
        if draft is not None:
            from .draft_rank import DraftRanker
            if tactics or opponent_view != "full":
                raise ValueError("draft comparisons require a full-view opening policy")
            self.composer = DraftRanker(draft).eval()
        self.tactics = tactics
        self.ranker = None
        if tactics is not None:
            from .rank import Ranker
            self.ranker = Ranker(tactics).eval()

    @torch.inference_mode()
    def predict(self, rows):
        if not rows:
            return []
        if any(rules(row) != self.fingerprint for row in rows):
            raise ValueError("policy was trained on a different ruleset")
        data = encode(rows, group_actions=self.ranker is not None)
        logits, values = self.net(*batch(data, self.device))
        if self.ranker is not None:
            logits = self.ranker.revise(rows, logits.cpu(), data["groups"])
        if self.composer is not None:
            logits = self.composer.revise(rows, logits.cpu())
        return [(scores[:len(row["legal_actions"])], value)
                for row, scores, value in zip(rows, logits.tolist(), values.tolist())]


def load_policy(path, device="cpu", *, trainable=False):
    target = device_for(device)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    spec = saved.get("tactics")
    draft = saved.get("draft_comparison")
    if trainable and (spec or draft):
        raise ValueError("use the original neural checkpoint for further neural training")
    if saved["format"] != FORMAT or saved["digest"] != digest_of(saved["weights"], spec, draft):
        raise ValueError("incompatible or invalid P3 checkpoint")
    net = Network(saved["weights"]["emb.weight"].shape[0])
    net.load_state_dict(saved["weights"])
    return Policy(net.to(target), saved["fingerprint"], saved["digest"], target,
                  saved.get("opponent_view", "public"), spec, draft, parent=saved.get("parent"))


class StagedPolicy:
    """Batched equivalent of the deployed ONNX If, including its model identity."""
    def __init__(self, opening, battle):
        if getattr(battle, "composer", None) is not None:
            raise ValueError("a draft comparison belongs on the opening policy")
        if opening.ranker is not None:
            raise ValueError("the tactical comparison is a battle specialist")
        if opening.fingerprint != battle.fingerprint or opening.opponent_view != battle.opponent_view:
            raise ValueError("opening and battle models must have the same rules and view")
        self.fingerprint = battle.fingerprint
        self.opponent_view = battle.opponent_view
        self.digest = hashlib.sha256((opening.digest + battle.digest).encode()).hexdigest()
        self.opening, self.battle = opening, battle

    def predict(self, rows):
        result = [None] * len(rows)
        groups = ([], [])
        for i, row in enumerate(rows):
            groups[row["observation"]["round"] != 0].append(i)
        for net, ids in zip((self.opening, self.battle), groups):
            if ids:
                values = net.predict([rows[i] for i in ids])
                for i, prediction in zip(ids, values, strict=True):
                    result[i] = prediction
        return result
