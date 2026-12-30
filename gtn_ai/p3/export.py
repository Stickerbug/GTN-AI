"""Export an ONNX CPU candidate only after checking it against held-out menus."""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import onnx
import torch

from .features import FORMAT
from .model import load_policy
from .runtime import OnnxPolicy, inputs
from .train import episodes


class SingleSeat(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ids, weights, indices, actions):
        # Dynamic, weighted segmented sum; no padded [menu, max_features, d] tensor.
        x = self.net.emb.weight[ids] * weights[:, None]
        features = x.new_zeros((actions.shape[0] + 1, x.shape[1])).scatter_add(
            0, indices[:, None].expand_as(x), x)
        logits, value = self.net.score_features(
            features, actions.new_zeros(1), actions[None, :], torch.ones_like(actions[None, :], dtype=torch.bool))
        return logits[0], value


def export(policy, rows, output):
    args = inputs(rows[0])
    buffer = io.BytesIO()
    torch.onnx.export(SingleSeat(policy.net).eval(), tuple(torch.from_numpy(x) for x in args.values()),
                      buffer, input_names=list(args), output_names=["logits", "value"],
                      opset_version=18, dynamo=False, dynamic_axes={
                          name: {0: "options" if name in ("actions", "logits") else "tokens"}
                          for name in [*args, "logits"]})
    model = onnx.load_model_from_string(buffer.getvalue())
    onnx.helper.set_model_props(model, dict(format=FORMAT, ruleset_fingerprint=policy.fingerprint,
                                           opponent_view=policy.opponent_view, digest=policy.digest))
    onnx.checker.check_model(model)
    blob = model.SerializeToString()
    cpu = OnnxPolicy(blob)
    for row, (logits, value) in zip(rows, policy.predict(rows), strict=True):
        actual, head = cpu.scores(row)
        np.testing.assert_allclose(actual, logits, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(head, value, rtol=2e-5, atol=2e-5)
        if actual.argmax() != np.argmax(logits) and max(logits) - logits[actual.argmax()] > 2e-5:
            raise ValueError("ONNX changed action ranking")
    with output.open("xb") as stream:
        stream.write(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--verify", required=True, type=Path, help="Rust arena trajectory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    policy = load_policy(args.checkpoint)
    rows = []
    for ep in episodes([args.verify]):
        rows.extend(ep)
        if len(rows) >= 128:
            break
    rows = rows[:256]
    if not rows or len({len(row["legal_actions"]) for row in rows}) < 2:
        parser.error("need multiple menu lengths for parity testing")
    export(policy, rows, args.output)
    print(f"{args.output}: checked {len(rows)} Rust decisions, rules {policy.fingerprint}")


if __name__ == "__main__":
    main()
