"""Windows of consecutive frames, a normal-traffic profile, and window features.

A window is labelled attack if at least `min_injected` of its frames are injected.
The attack type comes from the source file (dos, fuzzy, gear, rpm, masquerade, ...).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd


def windows(df: pd.DataFrame, n: int = 200, stride: int | None = None) -> list[pd.DataFrame]:
    stride = stride or n
    return [df.iloc[i:i + n] for i in range(0, max(len(df) - n + 1, 0), stride)]


def profile(normal: pd.DataFrame, max_payloads: int = 5000) -> dict:
    """Per-ID behaviour on attack-free traffic: frames/s, gap mean/std, usual DLC,
    bytes that never change (index -> value), and a sample of payloads seen."""
    dur = max(normal["ts"].iloc[-1] - normal["ts"].iloc[0], 1e-6)
    prof = {}
    for cid, g in normal.groupby("id"):
        gaps = g["ts"].diff().dropna()
        datas = [d for d in g["data"]]
        byts = [bytes.fromhex(d) for d in datas if d]
        const = {}
        if byts:
            L = min(len(b) for b in byts)
            const = {k: byts[0][k] for k in range(L) if len({b[k] for b in byts}) == 1}
        prof[int(cid)] = {"rate_hz": len(g) / dur,
                          "gap_ms": float(gaps.mean() * 1000) if len(gaps) else None,
                          "gap_std_ms": float(gaps.std() * 1000) if len(gaps) > 1 else None,
                          "dlc": int(g["dlc"].mode().iloc[0]), "const_bytes": const,
                          "payloads": set(datas[:max_payloads]) if len(set(datas)) <= max_payloads else None}
    return prof


def _entropy(values) -> float:
    c = Counter(values)
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values()) if n else 0.0


def features(w: pd.DataFrame, prof: dict) -> dict:
    """Numbers a rule or ML detector can use; also shown to the LLM in the 'summary' view."""
    dur = max(w["ts"].iloc[-1] - w["ts"].iloc[0], 1e-6)
    ids = [int(i) for i in w["id"]]
    rate_ratios, gap_z = [], []
    for cid, g in w.groupby("id"):
        p = prof.get(int(cid))
        if not p or len(g) < 2:
            continue
        rate_ratios.append((len(g) / dur) / max(p["rate_hz"], 1e-6))
        gaps = g["ts"].diff().dropna() * 1000
        if p["gap_ms"] and p["gap_std_ms"] is not None:
            gap_z.append(abs(gaps.mean() - p["gap_ms"]) / max(p["gap_std_ms"], 0.05))
    const_viol = novel = known_n = dlc_mis = 0
    for cid, dlc, d in zip(ids, w["dlc"], w["data"]):
        p = prof.get(cid)
        if not p:
            continue
        known_n += 1
        dlc_mis += int(p["dlc"] != dlc)
        b = bytes.fromhex(d) if d else b""
        const_viol += int(any(k < len(b) and b[k] != v for k, v in p["const_bytes"].items()))
        if p["payloads"] is not None:
            novel += int(d not in p["payloads"])
    kn = max(known_n, 1)
    return {
        "frames_per_s": round(float(len(w) / dur), 1),
        "n_ids": len(set(ids)),
        "unknown_id_frac": round(sum(i not in prof for i in ids) / len(ids), 3),
        "id0_frac": round(ids.count(0) / len(ids), 3),
        "id_entropy": round(_entropy(ids), 3),
        "max_rate_ratio": round(float(max(rate_ratios)), 2) if rate_ratios else 0.0,
        "mean_rate_ratio": round(float(np.mean(rate_ratios)), 2) if rate_ratios else 0.0,
        "max_gap_z": round(float(max(gap_z)), 2) if gap_z else 0.0,
        "const_byte_violation_frac": round(const_viol / kn, 3),
        "novel_payload_frac": round(novel / kn, 3),
        "dlc_mismatch_frac": round(dlc_mis / kn, 3),
    }
