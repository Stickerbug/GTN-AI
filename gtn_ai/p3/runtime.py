"""Single-seat inference with the same policy features. The runtime needs no torch."""
from __future__ import annotations

import numpy as np

from .features import FORMAT, action_features, greedy_index, opponent_view, rules, state_features


def inputs(row):
    obs = row["observation"]
    bags = [state_features(obs)] + [action_features(obs, a) for a in row["legal_actions"]]
    ids, weights, indices = [], [], []
    for index, bag in enumerate(bags):
        for key, weight in bag:
            ids.append(key)
            weights.append(weight)
            indices.append(index)
    return dict(ids=np.asarray(ids, dtype=np.int64), weights=np.asarray(weights, dtype=np.float32),
                indices=np.asarray(indices, dtype=np.int64), actions=np.arange(1, len(bags), dtype=np.int64))


class OnnxPolicy:
    pregame = True

    def __init__(self, path):
        import onnxruntime as ort

        config = ort.SessionOptions()
        config.intra_op_num_threads = config.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, config, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("format") != FORMAT or not meta.get("ruleset_fingerprint"):
            raise ValueError("not a versioned Phelren 3 model")
        self.ruleset_fingerprint = meta["ruleset_fingerprint"]
        self.opponent_view = meta.get("opponent_view", "public")
        self.digest = meta["digest"]
        self.name = "phelren-3-" + self.digest[:12]
        self.split = "opening_digest" in meta

    def scores(self, row):
        if opponent_view(row["observation"]) != self.opponent_view:
            raise ValueError("observation does not match the policy's opponent view")
        if rules(row) != self.ruleset_fingerprint:
            raise ValueError("policy was trained on a different ruleset")
        feed = inputs(row)
        if self.split:
            feed["pregame"] = np.asarray(row["observation"]["round"] == 0)
        logits, value = self.session.run(["logits", "value"], feed)
        if logits.shape != (len(row["legal_actions"]),) or not np.isfinite(logits).all():
            raise ValueError("invalid scores")
        return logits, float(value.item())

    def predict(self, rows):
        for row in rows:
            logits, value = self.scores(row)
            yield logits.tolist(), value

    def select_action(self, observation, legal_actions):
        row = dict(observation=observation, legal_actions=[a.to_dict() for a in legal_actions])
        scores, _ = self.scores(row)
        return legal_actions[greedy_index(scores)]
