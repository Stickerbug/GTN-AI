"""Offline benchmark only. No legacy game engine or checkpoint conversion."""
from __future__ import annotations

import hashlib
from pathlib import Path

import onnxruntime as ort

from ..protocol import Action
from ..structured_features import StructuredFeatureConfig, encode_structured_decision
from ..structured_model import StructuredModelConfig, collate_structured_decisions


class LegacyBattle:
    """Use the existing v2 encoder for the old battle-only ONNX opponent."""

    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        digest = hashlib.sha256()
        for component in (Path(path), Path(path + ".data")):
            if component.is_file():
                with component.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(chunk)
        self.digest = digest.hexdigest()
        self.features = StructuredFeatureConfig()
        self.config = StructuredModelConfig()

    def pick(self, row):
        actions = [Action.from_dict(x) for x in row["legal_actions"]]
        decision = encode_structured_decision(row["observation"], actions,
                                              config=self.features, selected_index=0)
        data = collate_structured_decisions([decision], config=self.config, device="cpu")
        scores, _ = self.session.run(None, {x.name: data[x.name].numpy() for x in self.session.get_inputs()})
        if scores.shape != (1, len(actions)):
            raise ValueError("V24 action count mismatch")
        return int(scores[0].argmax())
