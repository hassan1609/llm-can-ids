"""The two inputs compared in the ablation.

raw      the frames themselves (time offset ms, ID, DLC, data), up to max_frames,
         plus a compact profile of normal traffic so the model knows what "usual" looks like
summary  the window's feature numbers next to the normal profile (what a rule/ML IDS sees)
"""
from __future__ import annotations

import json

import pandas as pd

from canids.windows import features


def profile_text(prof: dict, max_ids: int = 60) -> str:
    lines = ["Normal traffic profile (from attack-free capture):", "  ID     rate_hz  gap_ms   dlc  constant_bytes(index=value)"]
    for cid in sorted(prof)[:max_ids]:
        p = prof[cid]
        cb = ",".join(f"{k}={v:02x}" for k, v in sorted(p["const_bytes"].items()))
        lines.append(f"  {cid:03X}    {p['rate_hz']:7.1f}  {p['gap_ms'] or 0:6.2f}   {p['dlc']}    {cb or '-'}")
    return "\n".join(lines)


def raw_view(w: pd.DataFrame, prof: dict, max_frames: int = 200) -> str:
    t0 = w["ts"].iloc[0]
    rows = [f"  {1000 * (t - t0):9.3f}  {i:03X}  {d}  {data}" for t, i, d, data in
            zip(w["ts"].head(max_frames), w["id"].head(max_frames), w["dlc"].head(max_frames), w["data"].head(max_frames))]
    return (profile_text(prof) + f"\n\nWindow of {len(w)} consecutive frames (time_ms  ID  DLC  data):\n" + "\n".join(rows))


def summary_view(w: pd.DataFrame, prof: dict) -> str:
    f = features(w, prof)
    per_id = w.groupby("id").size().sort_values(ascending=False).head(10)
    top = ", ".join(f"{i:03X}:{n}" for i, n in per_id.items())
    return (profile_text(prof) + "\n\nWindow statistics vs. the profile:\n" + json.dumps(f, indent=1) +
            f"\nMost frequent IDs in this window (ID:count): {top}")
