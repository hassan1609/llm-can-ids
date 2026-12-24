"""Detection quality for LLMs vs. rules vs. RandomForest -> results/<dataset>/report.md

    python -m analysis.report --dataset synthetic
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} ({p:.0%}, CI {max(0, c - h):.0%}-{min(1, c + h):.0%})"


def block(df: pd.DataFrame, v: str, ty: str, families: list[str]) -> str:
    """One row: recall per attack family, false-positive rate on normal, F1, type accuracy."""
    att = df[df["family"] != "none"]
    nor = df[df["family"] == "none"]
    tp = int((att[v] == "attack").sum())
    fp = int((nor[v] == "attack").sum())
    fn = len(att) - tp
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    cells = [wilson(int((df[(df['family'] == f)][v] == "attack").sum()), int((df["family"] == f).sum())) for f in families]
    typed = att[att[v] == "attack"]
    type_acc = wilson(int((typed[ty] == typed["family"]).sum()), len(typed))
    return " | ".join(cells + [wilson(fp, len(nor)), f"{f1:.2f}", type_acc])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic")
    a = ap.parse_args()
    d = ROOT / "results" / a.dataset
    base = pd.read_json(d / "baselines.jsonl", lines=True)
    families = sorted(f for f in base["family"].unique() if f != "none")
    head = "| Detector | " + " | ".join(f"Recall: {f}" for f in families) + " | False alarms on normal | F1 | Attack type correct |"
    sep = "|" + " --- |" * (len(families) + 4)
    md = [f"# Results: {a.dataset}", "", head, sep,
          f"| Rules | {block(base, 'rules_verdict', 'rules_type', families)} |",
          f"| RandomForest | {block(base, 'forest_verdict', 'forest_type', families)} |"]
    vp = d / "verdicts.jsonl"
    if vp.exists():
        v = pd.read_json(vp, lines=True)
        v = v[v["repeat"] == 1]
        for (m, view), x in v.groupby(["model", "view"]):
            md.append(f"| {m} ({view}) | {block(x, 'verdict', 'attack_type', families)} |")
        md += ["", "## Did the model name the injected ID? (attack windows it flagged)", "", "| Model | View | ID named |", "| --- | --- | --- |"]
        for (m, view), x in v.groupby(["model", "view"]):
            fl = x[(x["family"] != "none") & (x["verdict"] == "attack") & x["injected_ids"].map(len).gt(0)]
            hit = sum(any(int(str(s), 16) in set(ids) for s in (sug or []) if str(s).strip())
                      for sug, ids in zip(fl["suspicious_ids"], fl["injected_ids"])) if len(fl) else 0
            md.append(f"| {m} | {view} | {wilson(int(hit), len(fl))} |")
        md += ["", "## Speed: can it keep up with the bus?", "",
               "| Model | View | Mean window length (ms) | Mean model latency (s) | Slower than real time by |", "| --- | --- | --- | --- | --- |"]
        for (m, view), x in v.groupby(["model", "view"]):
            ratio = x["latency_s"].mean() * 1000 / max(x["window_ms"].mean(), 1e-6)
            md.append(f"| {m} | {view} | {x['window_ms'].mean():.0f} | {x['latency_s'].mean():.1f} | {ratio:,.0f}x |")
    (d / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {d / 'report.md'}")


if __name__ == "__main__":
    main()
