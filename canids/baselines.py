"""Classic detectors on the same windows, for comparison.

rules  fixed thresholds on the window features (what a simple IDS would ship)
forest RandomForest on the window features, trained on the train split
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEATS = ["frames_per_s", "n_ids", "unknown_id_frac", "id0_frac", "id_entropy", "max_rate_ratio",
         "mean_rate_ratio", "max_gap_z", "const_byte_violation_frac", "novel_payload_frac", "dlc_mismatch_frac"]


def rules(f: dict) -> tuple[str, str]:
    if f["id0_frac"] > 0.05:
        return "attack", "dos"
    if f["unknown_id_frac"] > 0.05:
        return "attack", "fuzzy"
    if f["max_rate_ratio"] > 2.0:
        return "attack", "spoofing"
    if f["const_byte_violation_frac"] > 0.02:
        return "attack", "masquerade"
    return "normal", "none"


def train_forest(X: list[dict], y: list[str], seed: int = 0) -> RandomForestClassifier:
    clf = RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced")
    clf.fit(np.array([[x[k] for k in FEATS] for x in X]), y)
    return clf


def predict_forest(clf, X: list[dict]) -> list[str]:
    return list(clf.predict(np.array([[x[k] for k in FEATS] for x in X])))
