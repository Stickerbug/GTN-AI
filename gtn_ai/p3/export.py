"""Export an ONNX CPU candidate only after checking it against held-out menus."""
from __future__ import annotations

import argparse
import copy
import io
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from .features import FORMAT, greedy_index
from .model import StagedPolicy, load_policy
from .runtime import OnnxPolicy, inputs
from .train import episodes


class _SumRows(torch.autograd.Function):
    """A single destination index per feature vector, including repeated tokens."""

    @staticmethod
    def forward(ctx, base, indices, vectors):
        return base.index_add(0, indices[:, 0], vectors)

    @staticmethod
    def symbolic(graph, base, indices, vectors):
        return graph.op("ScatterND", base, indices, vectors, reduction_s="add")


def _tree_op(plan):
    """Lower the trees to one standard ONNX-ML operator in the single-seat graph."""
    from collections import defaultdict

    nodes = list(zip(plan.feature.tolist(), plan.cut.tolist(), plan.left.tolist(),
                     plan.right.tolist(), plan.value.tolist(), strict=True))
    bounds = plan.roots.tolist() + [len(nodes)]
    attr = defaultdict(list)
    for tree, (start, end) in enumerate(zip(bounds, bounds[1:])):
        for i, (column, cut, left, right, weight) in enumerate(nodes[start:end]):
            leaf = left == right == start + i
            attr["nodes_treeids_i"].append(tree)
            attr["nodes_nodeids_i"].append(i)
            attr["nodes_featureids_i"].append(column)
            attr["nodes_modes_s"].append("LEAF" if leaf else "BRANCH_LEQ")
            attr["nodes_values_f"].append(cut)
            attr["nodes_truenodeids_i"].append(0 if leaf else left - start)
            attr["nodes_falsenodeids_i"].append(0 if leaf else right - start)
            if leaf:
                attr["target_treeids_i"].append(tree)
                attr["target_nodeids_i"].append(i)
                attr["target_ids_i"].append(0)
                attr["target_weights_f"].append(weight)

    evaluate = plan.evaluate

    class Ensemble(torch.autograd.Function):
        @staticmethod
        def symbolic(graph, x, *buffers):
            output = graph.op("ai.onnx.ml::TreeEnsembleRegressor", x, n_targets_i=1, **attr)
            return output.setType(x.type().with_sizes([1, 1]))

        @staticmethod
        def forward(ctx, x, *buffers):
            return evaluate(x)

    return lambda x: Ensemble.apply(x, *plan.buffers())


class SingleSeat(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.net, self.ranker, self.composer = policy.net, policy.ranker, policy.composer
        if self.ranker is not None and self.ranker.planning is not None:
            self.ranker = copy.deepcopy(self.ranker)
            planner = self.ranker.timing.planner
            planner.evaluate = _tree_op(planner)

    def forward(self, ids, weights, indices, actions, *extra):
        # Dynamic, weighted segmented sum; no padded [menu, max_features, d] tensor.
        x = self.net.emb.weight[ids] * weights[:, None]
        sums = x.new_zeros((actions.shape[0] + 1, x.shape[1]))
        features = _SumRows.apply(sums, indices[:, None], x)
        logits, value = self.net.score_features(
            features, actions.new_zeros(1), actions[None, :], torch.ones_like(actions[None, :], dtype=torch.bool))
        if self.composer is not None:
            return self.composer(logits, extra[0][None])[0], value
        return (self.ranker(logits[0], *extra) if self.ranker is not None else logits[0]), value


def trace(policy, example):
    ranker = policy.ranker
    args = (inputs(example, ranker.labels, ranker.responses, ranker.budget, ranker.equipment, ranker.planning)
            if ranker else inputs(example))
    if policy.composer is not None:
        from .composition import inputs as draft_inputs
        args["draft_terms"] = draft_inputs(example, policy.composer.labels)
    per_action = {"actions", "logits", "moves", "kinds", "groups", "response_roles", "response_features",
                  "equipment_slots", "plan"}
    axes = {name: {0: "options" if name in per_action else "tokens"}
            for name in [*args, "logits"] if name != "context"}
    if "draft_terms" in args:
        axes["draft_terms"] = {0: "draft_slots"}
    return graph_for(SingleSeat(policy), args, ["logits", "value"], axes)


def graph_for(module, args, outputs, axes):
    buffer = io.BytesIO()
    torch.onnx.export(module.eval(), tuple(torch.from_numpy(x) for x in args.values()),
                      buffer, input_names=list(args), output_names=outputs,
                      opset_version=18, dynamo=False, dynamic_axes=axes)
    return onnx.load_model_from_string(buffer.getvalue())


def route_opening(model, setup, exchange=None):
    # Only the selected network runs. The other branch accepts empty captures.
    def branch(graph, prefix):
        body = onnx.compose.add_prefix_graph(graph, prefix, rename_inputs=False)
        del body.input[:]
        return body

    fields = {t.name: t for t in [*model.graph.input, *setup.graph.input]}

    def flag(name):
        fields[name] = onnx.helper.make_tensor_value_info(name, onnx.TensorProto.BOOL, [])
        return [name]

    steps = [onnx.helper.make_node("If", flag("pregame"), ["prior" if exchange else "logits", "value"],
                                  then_branch=branch(setup.graph, "setup_"),
                                  else_branch=branch(model.graph, "battle_"))]
    if exchange:
        # Evaluate the opening hand once per game, never during ordinary draft picks.
        fields.update({t.name: t for t in exchange.graph.input if t.name != "prior"})
        skip = onnx.helper.make_graph([onnx.helper.make_node("Identity", ["prior"], ["unchanged"])],
                                      "keep", [], [onnx.helper.make_tensor_value_info(
                                          "unchanged", onnx.TensorProto.FLOAT, ["options"])])
        steps.append(onnx.helper.make_node("If", flag("mulligan"), ["logits"],
                                           then_branch=branch(exchange.graph, "swap_"), else_branch=skip))
    model.graph.CopyFrom(onnx.helper.make_graph(steps, "phelren", list(fields.values()), model.graph.output))


def export(policy, rows, output, opening=None):
    if policy.composer is not None:
        raise ValueError("a draft comparison must be passed via --opening")
    example = rows[0]
    if policy.ranker is not None:
        example = next((r for r in rows if r["observation"]["round"]), None)
        if not opening or not example:
            raise ValueError("a tactical policy requires --opening and a battle verification menu")
    model = trace(policy, example)
    meta = dict(format=FORMAT, ruleset_fingerprint=policy.fingerprint,
                opponent_view=policy.opponent_view, digest=policy.digest)
    if policy.ranker is not None:
        meta["tactical_labels"] = json.dumps(list(policy.ranker.labels), separators=(",", ":"))
        if policy.ranker.budget:
            meta["tactical_budget"] = policy.ranker.budget
        if policy.ranker.responses is not None:
            meta["response_labels"] = json.dumps(policy.tactics["response"]["labels"], separators=(",", ":"))
        if policy.ranker.equipment is not None:
            meta["equipment_labels"] = json.dumps(policy.tactics["equipment"]["labels"], separators=(",", ":"))
        if policy.ranker.planning is not None:
            meta["planning_terms"] = json.dumps(list(policy.ranker.planning.labels), separators=(",", ":"))
    predictor = policy
    if opening:
        predictor = StagedPolicy(opening, policy)
        ids = [i for i, row in enumerate(rows) if row["observation"]["round"] == 0]
        if not 0 < len(ids) < len(rows):
            raise ValueError("verification needs both opening and battle decisions")
        sample = rows[ids[0]]
        exchange = None
        if opening.composer is not None:
            sample = next((r for r in rows if r["legal_actions"][0]["kind"] == "draft_pick"), None)
            if sample is None:
                raise ValueError("draft comparison verification needs a draft pick")
            meta["draft_labels"] = json.dumps(list(opening.composer.labels), separators=(",", ":"))
            if opening.composer.exchange is not None:
                from .mulligan import inputs as exchange_inputs
                hand = next((r for r in rows if r["legal_actions"][0]["kind"] == "mulligan_submit"), None)
                if hand is None:
                    raise ValueError("opening-hand verification needs a mulligan")
                swap = opening.composer.exchange
                meta["exchange_labels"] = json.dumps(list(swap.labels), separators=(",", ":"))
                args = {"prior": np.zeros(len(hand["legal_actions"]), np.float32), **exchange_inputs(hand, swap.labels)}
                exchange = graph_for(swap, args, ["revised"], {
                    "prior": {0: "options"}, "offers": {0: "options", 1: "slots"},
                    "cards": {0: "hand_and_draw"}, "revised": {0: "options"}})
        route_opening(model, trace(opening, sample), exchange)
        meta.update(opening_digest=opening.digest, battle_digest=policy.digest, digest=predictor.digest)
    onnx.helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    blob = model.SerializeToString()
    cpu = OnnxPolicy(blob)
    for row, (logits, value) in zip(rows, predictor.predict(rows), strict=True):
        actual, head = cpu.scores(row)
        np.testing.assert_allclose(actual, logits, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(head, value, rtol=2e-5, atol=2e-5)
        if greedy_index(actual) != greedy_index(logits):
            raise ValueError("ONNX changed action ranking")
    with output.open("xb") as stream:
        stream.write(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--opening", type=Path, help="optional specialist for all round-zero menus")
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
    export(policy, rows, args.output, load_policy(args.opening) if args.opening else None)
    print(f"{args.output}: checked {len(rows)} Rust decisions, rules {policy.fingerprint}")


if __name__ == "__main__":
    main()
