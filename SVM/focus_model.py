"""Prediction rule shared by validation and the serialized V3 model."""

import numpy as np
import pandas as pd

FOCUS = ("Analysis", "Backdoor")


def decide(v1, raw, classes, shifts, gates):
    ix = pd.Index(classes)
    normal = ix.get_loc("Normal")
    focus = ix.get_indexer(FOCUS)
    adjusted = raw + shifts
    # Do not penalize Normal or override it with a weaker rare-class margin.
    adjusted[:, normal] = raw[:, normal]
    for j in focus:
        adjusted[raw[:, normal] >= raw[:, j], j] = -np.inf
    pred = adjusted.argmax(axis=1)
    # Reconsider DoS/Exploits only if both SVMs support a priority class.
    active = np.isin(pred, ix.get_indexer(["DoS", "Exploits"]))
    active &= v1[:, focus].max(axis=1) >= gates[0]
    active &= raw[:, focus].max(axis=1) >= gates[1]
    pred[active] = focus[raw[active][:, focus].argmax(axis=1)]
    return pred


class FocusSVM:
    def __init__(self, v1, v2, shifts, gates):
        self.v1, self.v2 = v1, v2
        self.shifts, self.gates = shifts, gates
        self.classes_ = v2.classes_
        self.feature_names_in_ = v2.feature_names_in_
        if (not np.array_equal(v1.classes_, self.classes_)
                or not np.array_equal(v1.feature_names_in_, self.feature_names_in_)):
            raise ValueError("Both classifiers need identical classes and input features")

    def predict(self, x):
        raw = self.v2.decision_function(x) - self.shifts
        index = decide(self.v1.decision_function(x), raw, self.classes_, self.shifts, self.gates)
        return self.classes_[index]


def backdoor_rule(v1, raw, classes, shifts, gates, limits):
    """Keep V1's Backdoor votes unless contradicted, add only strong V2 votes."""
    j = pd.Index(classes).get_loc("Backdoor")
    base = decide(v1, raw, classes, shifts, gates)
    other = raw + shifts
    normal = pd.Index(classes).get_loc("Normal")
    other[:, normal] = raw[:, normal]
    other[:, j] = -np.inf
    fallback = np.where(base == j, other.argmax(axis=1), base)
    gap = raw[:, j] - np.delete(raw, j, axis=1).max(axis=1)
    if limits is None:
        # Fixed routing preserves both positive and negative V1 Backdoor decisions.
        return np.where(v1.argmax(axis=1) == j, j, fallback)
    keep = (v1.argmax(axis=1) == j) & (gap >= limits[0])
    return np.where(keep | (raw[:, j] >= limits[1]), j, fallback)


class BackdoorSVM(FocusSVM):
    def __init__(self, v3, limits):
        super().__init__(v3.v1, v3.v2, v3.shifts, v3.gates)
        self.limits = limits

    def predict(self, x):
        raw = self.v2.decision_function(x) - self.shifts
        index = backdoor_rule(self.v1.decision_function(x), raw, self.classes_,
                              self.shifts, self.gates, self.limits)
        return self.classes_[index]
