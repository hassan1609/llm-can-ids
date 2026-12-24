"""Ask each model about every test window (raw and summary views); also score the baselines.

    python -m scripts.run_eval --dataset synthetic --provider mock --limit 20   # offline smoke test
    python -m scripts.run_eval --dataset hcrl --models claude --views raw --limit 10   # pilot
    python -m scripts.run_eval --dataset road

Appends to results/<dataset>/verdicts.jsonl; writes baselines.jsonl. Resumable.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import yaml

from canids.baselines import predict_forest, rules, train_forest
from canids.views import raw_view, summary_view
from canids.windows import features
from eval.llm import complete, extract_json

ROOT = Path(__file__).resolve().parents[1]
FAMILY = {"dos": "dos", "fuzzy": "fuzzy", "fuzzing": "fuzzy", "masquerade": "masquerade"}


def family(kind: str) -> str:
    """Map dataset-specific labels (spoofing_gear, masquerade_speed, ...) to the five families."""
    if kind == "normal":
        return "none"
    for k, v in FAMILY.items():
        if kind.startswith(k):
            return v
    return "spoofing" if kind.startswith("spoof") else "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="synthetic")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--provider")
    ap.add_argument("--views", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    d = ROOT / "results" / a.dataset
    data = pickle.loads((d / "windows.pkl").read_bytes())
    prof, test = data["profile"], data["test"][: a.limit or None]

    # baselines (cheap, always recomputed)
    clf = train_forest([t["features"] for t in data["train"]], [family(t["kind"]) for t in data["train"]])
    feats = [features(t["frames"], prof) for t in test]
    rf = predict_forest(clf, feats)
    with open(d / "baselines.jsonl", "w") as f:
        for t, ft, pr in zip(test, feats, rf):
            v, ty = rules(ft)
            f.write(json.dumps({"wid": t["wid"], "kind": t["kind"], "family": family(t["kind"]),
                                "rules_verdict": v, "rules_type": ty,
                                "forest_verdict": "normal" if pr == "none" else "attack", "forest_type": pr}) + "\n")

    system = (ROOT / "prompts" / "system.md").read_text()
    out = d / "verdicts.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            done.add((r["wid"], r["model"], r["view"], r["repeat"]))
    for mname in a.models or list(cfg["models"]):
        m = dict(cfg["models"][mname])
        if a.provider:
            m["provider"] = a.provider
        for view in a.views or cfg["run"]["views"]:
            for t in test:
                for r in range(1, cfg["run"]["repeats"] + 1):
                    if (t["wid"], mname, view, r) in done:
                        continue
                    w = t["frames"]
                    user = raw_view(w, prof) if view == "raw" else summary_view(w, prof)
                    res = complete(provider=m["provider"], model=m["model"], system=system, user=user,
                                   max_tokens=cfg["run"]["max_tokens"])
                    p = extract_json(res.text) or {}
                    rec = {"wid": t["wid"], "kind": t["kind"], "family": family(t["kind"]), "injected_ids": t["injected_ids"],
                           "window_ms": round(1000 * float(w["ts"].iloc[-1] - w["ts"].iloc[0]), 2),
                           "model": mname, "model_id": res.model, "view": view, "repeat": r,
                           "verdict": p.get("verdict", "invalid"), "attack_type": p.get("attack_type", "invalid"),
                           "suspicious_ids": p.get("suspicious_ids", []), "confidence": p.get("confidence"),
                           "reason": p.get("reason", ""), "raw_text": res.text,
                           "tokens_in": res.input_tokens, "tokens_out": res.output_tokens, "latency_s": round(res.latency_s, 2)}
                    with open(out, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"{mname}/{view} {t['wid']} {t['kind']}: {rec['verdict']}/{rec['attack_type']}")


if __name__ == "__main__":
    main()
