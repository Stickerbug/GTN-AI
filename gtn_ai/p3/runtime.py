"""Single-seat inference with the same policy features. The runtime needs no torch."""
from __future__ import annotations

import json

import numpy as np

from .features import FORMAT, greedy_index, menu_features, opponent_view, rules


def inputs(row, labels=None, responses=None, budget=None, equipment=None, planning=None):
    ids, weights, indices = [], [], []
    groups = [] if labels is not None else None
    for index, bag in enumerate(menu_features(row, groups)):
        for key, weight in bag:
            ids.append(key)
            weights.append(weight)
            indices.append(index)
    feed = dict(ids=np.asarray(ids, dtype=np.int64), weights=np.asarray(weights, dtype=np.float32),
                indices=np.asarray(indices, dtype=np.int64),
                actions=np.arange(1, 1 + len(row["legal_actions"]), dtype=np.int64))
    if labels is not None:
        from . import tactics
        feed.update(tactics.inputs(row, labels, groups, budget))
    if responses is not None:
        roles, features = responses.pack([row], len(row["legal_actions"]))
        feed.update(response_roles=roles[0], response_features=features[0])
    if equipment is not None:
        feed["equipment_slots"] = equipment.pack([row], len(row["legal_actions"]))[0]
    if planning is not None:
        feed["plan"] = planning.encode(row)
    return feed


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
        self.budget = meta.get("tactical_budget")
        if self.budget is not None and (self.budget not in ("shared", "thorn") or "tactical_labels" not in meta):
            raise ValueError("invalid tactical budget metadata")
        self.labels = None
        if "tactical_labels" in meta:
            keys = json.loads(meta["tactical_labels"])
            self.labels = {tuple(key): i for i, key in enumerate(keys)}
            if not self.split or self.opponent_view != "full" or len(keys) != len(self.labels):
                raise ValueError("invalid tactical model metadata")

        self.draft_labels = None
        if "draft_labels" in meta:
            keys = json.loads(meta["draft_labels"])
            self.draft_labels = {tuple(k): i for i, k in enumerate(keys)}
            if not self.split or self.opponent_view != "full" or len(keys) != len(self.draft_labels):
                raise ValueError("invalid draft comparison metadata")

        self.exchange_labels = None
        if "exchange_labels" in meta:
            keys = json.loads(meta["exchange_labels"])
            self.exchange_labels = {key: i for i, key in enumerate(keys)}
            if self.draft_labels is None or len(keys) != len(self.exchange_labels):
                raise ValueError("invalid opening-hand metadata")

        self.responses = None
        if "response_labels" in meta:
            from .guard import Responses
            if self.labels is None:
                raise ValueError("response labels require a tactical model")
            self.responses = Responses(json.loads(meta["response_labels"]))

        self.equipment = None
        if "equipment_labels" in meta:
            from .equipment import Equipment
            if self.labels is None:
                raise ValueError("equipment labels require a tactical model")
            self.equipment = Equipment(json.loads(meta["equipment_labels"]))

        self.planning = None
        if "planning_terms" in meta:
            from .planning import Terms
            if self.labels is None:
                raise ValueError("turn planning requires a tactical model")
            self.planning = Terms(json.loads(meta["planning_terms"]))

    def scores(self, row):
        if opponent_view(row["observation"]) != self.opponent_view:
            raise ValueError("observation does not match the policy's opponent view")
        if rules(row) != self.ruleset_fingerprint:
            raise ValueError("policy was trained on a different ruleset")
        feed = inputs(row, self.labels, self.responses, self.budget, self.equipment, self.planning)
        if self.draft_labels is not None:
            from .composition import inputs as draft_inputs
            feed["draft_terms"] = draft_inputs(row, self.draft_labels)
        if self.exchange_labels is not None:
            from .mulligan import inputs as exchange_inputs
            feed["mulligan"] = np.asarray(row["legal_actions"][0]["kind"] == "mulligan_submit")
            feed.update(exchange_inputs(row, self.exchange_labels))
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
