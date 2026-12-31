"""Batched turn planning from a portable additive ensemble."""
from __future__ import annotations

import torch
from torch import nn

from . import tactics
from .planning import Terms


STATE = 7 + tactics.CONTEXT + tactics.MOVE + tactics.TRADE


class TurnPlan(nn.Module):
    def __init__(self, params, labels):
        super().__init__()
        self.terms = Terms(params["terms"])
        self.threshold = params["threshold"]
        self.depth = params["depth"]
        self.kinds = params["kinds"]
        nodes = params["nodes"]
        roots = torch.tensor(params["roots"], dtype=torch.long)
        if (not 0 < self.threshold < 1 or not 1 <= self.depth <= 24 or not 1 <= self.kinds <= labels + 1
                or len(nodes) < 1 or roots.ndim != 1 or len(roots) == 0):
            raise ValueError("invalid continuation ensemble")
        feature, cut, left, right, value = zip(*nodes, strict=True)
        for key, values in (("roots", roots), ("feature", feature), ("left", left), ("right", right),
                            ("cut", cut), ("value", value)):
            typ = torch.float32 if key in ("cut", "value") else torch.long
            arr = torch.as_tensor(values, dtype=typ)
            limit = STATE + self.kinds + self.terms.width - 2 if key == "feature" else len(nodes)
            if not torch.isfinite(arr).all() or (typ == torch.long and (arr.min() < 0 or arr.max() >= limit)):
                raise ValueError("invalid continuation node")
            self.register_buffer(key, arr)

        # Preorder layout also lets ONNX assign local node ids without a lookup.
        offsets = params["roots"] + [len(nodes)]
        if offsets[0] != 0:
            raise ValueError("invalid continuation root")
        for first, last in zip(offsets, offsets[1:]):
            stack = [(first, 0)]
            for i in range(first, last):
                if not stack:
                    raise ValueError("unreachable continuation node")
                slot, depth = stack.pop()
                if slot != i or depth > self.depth:
                    raise ValueError("invalid continuation path")
                if left[i] != i or right[i] != i:
                    stack.extend([(right[i], depth + 1), (left[i], depth + 1)])
            if stack:
                raise ValueError("incomplete continuation tree")

    def evaluate(self, x):
        # Leaves point to themselves. Shallow trees finish early without scalar branches.
        node = self.roots[None, :].expand(x.shape[0], -1)
        for _ in range(self.depth):
            low = x.gather(1, self.feature[node]) <= self.cut[node]
            node = torch.where(low, self.left[node], self.right[node])
        return self.value[node].sum(-1, keepdim=True)

    def inputs(self, plans, choice, eligible):
        if torch.is_tensor(plans):
            return plans[choice.flatten()]
        rows = self.terms.selected(plans, choice.flatten().tolist(), eligible.flatten().tolist())
        return torch.from_numpy(rows)

    def forward(self, gain, gap, originally_playing, play, reordered, context, delta, ids, plans, chosen, eligible):
        extra = self.inputs(plans, chosen, eligible)
        classes = torch.arange(self.kinds, device=ids.device) == ids.clamp_max(self.kinds - 1)
        x = torch.cat((gain, gap.clamp(-50, 50), originally_playing.float(), play.float(), reordered.float(),
                       extra[:, :2], context, delta, classes.float(), extra[:, 2:]), 1)
        # Public-view positions and menus without an active card have no plan.
        return self.evaluate(x) * (extra[:, 1:2] > 0).float()
