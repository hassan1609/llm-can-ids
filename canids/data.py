"""Load CAN logs into one DataFrame: ts (s), id (int), dlc, data (hex str), label (1 = injected).

Supported formats
  HCRL Car-Hacking CSV : Timestamp, CAN ID (hex), DLC, DATA[0..7], Flag (T injected / R normal).
                         Rows with DLC < 8 have fewer data columns; the flag is the last field.
  candump log (ROAD)   : "(1600000000.123456) can0 1A2#DEADBEEF". Labels come from an optional
                         CSV of attack intervals (start_s,end_s[,id_hex]) relative to the first frame,
                         or absolute if --absolute is passed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_CANDUMP = re.compile(r"\((\d+\.\d+)\)\s+\S+\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)")


def load_hcrl(path: str | Path, limit: int | None = None) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            p = [x.strip() for x in line.strip().split(",")]
            if len(p) < 4 or not p[0][0].isdigit():
                continue
            dlc = int(p[2])
            data = "".join(x.zfill(2) for x in p[3:3 + dlc])
            flag = p[-1].upper() if p[-1].upper() in ("T", "R") else "R"
            rows.append((float(p[0]), int(p[1], 16), dlc, data.lower(), 1 if flag == "T" else 0))
    return pd.DataFrame(rows, columns=["ts", "id", "dlc", "data", "label"])


def load_candump(path: str | Path, intervals: str | Path | None = None, absolute: bool = False,
                 limit: int | None = None) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            m = _CANDUMP.search(line)
            if m:
                data = m.group(3).lower()
                rows.append((float(m.group(1)), int(m.group(2), 16), len(data) // 2, data, 0))
    df = pd.DataFrame(rows, columns=["ts", "id", "dlc", "data", "label"])
    if intervals and len(df):
        t0 = 0.0 if absolute else df["ts"].iloc[0]
        iv = pd.read_csv(intervals)
        for _, r in iv.iterrows():
            m = (df["ts"] - t0 >= r["start_s"]) & (df["ts"] - t0 <= r["end_s"])
            if "id_hex" in iv.columns and pd.notna(r.get("id_hex")):
                m &= df["id"] == int(str(r["id_hex"]), 16)
            df.loc[m, "label"] = 1
    return df
