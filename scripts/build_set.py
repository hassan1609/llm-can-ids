"""Cut captures into windows, split by time (first half train, second half test), sample a test set.

    python -m scripts.build_set --dataset synthetic

Writes results/<dataset>/windows.pkl with: profile (from the first half of the normal capture),
train windows (features + labels, for the forest), and test windows (frames + labels).
"""
from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path

import yaml

from canids.data import load_candump, load_hcrl
from canids.windows import features, profile, windows

ROOT = Path(__file__).resolve().parents[1]


def load(spec, fmt):
    if fmt == "hcrl":
        return load_hcrl(ROOT / spec)
    if isinstance(spec, dict):
        return load_candump(ROOT / spec["log"], ROOT / spec["intervals"] if spec.get("intervals") else None)
    return load_candump(ROOT / spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    ds, wc = cfg["datasets"][a.dataset], cfg["window"]
    rng = random.Random(wc["seed"])
    n = wc["frames"]

    normal = load(ds["normal"], ds["format"])
    half = len(normal) // 2
    prof = profile(normal.iloc[:half])            # profile only from the first half
    train, test_pool = [], {"normal": []}

    def add(ws, kind, split_at):
        for i, w in enumerate(ws):
            inj = w["label"].mean()
            lab = kind if inj >= wc["min_injected_frac"] else ("normal" if inj == 0 else None)
            if lab is None:
                continue                          # windows with a trace of attack are ambiguous: skip
            item = {"kind": lab, "source": kind, "frames": w[["ts", "id", "dlc", "data", "label"]].reset_index(drop=True),
                    "injected_ids": sorted({int(x) for x in w.loc[w["label"] == 1, "id"]})}
            if i < split_at:
                train.append({"features": features(w, prof), "kind": lab})
            else:
                test_pool.setdefault(lab, []).append(item)

    nws = windows(normal.iloc[half:], n)
    add(nws, "normal", len(nws) // 2)
    for kind, spec in ds["attacks"].items():
        ws = windows(load(spec, ds["format"]), n)
        add(ws, kind, len(ws) // 2)

    test = []
    for lab, items in test_pool.items():
        k = wc["normal_test"] if lab == "normal" else wc["per_type_test"]
        test += rng.sample(items, min(k, len(items)))
    rng.shuffle(test)
    for j, t in enumerate(test):
        t["wid"] = f"w{j:04d}"
    out = ROOT / "results" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "windows.pkl", "wb") as f:
        pickle.dump({"profile": prof, "train": train, "test": test}, f)
    counts = {}
    for t in test:
        counts[t["kind"]] = counts.get(t["kind"], 0) + 1
    print(f"{a.dataset}: train {len(train)} windows, test {counts}")


if __name__ == "__main__":
    main()
