"""Synthetic CAN traffic for testing the pipeline (NOT for results).

    python -m scripts.make_synthetic --out data/synthetic

Writes normal.csv plus dos.csv, fuzzy.csv, spoof.csv, masquerade.csv in HCRL format.
15 periodic ECUs with counters, constant bytes and slowly varying signals; attacks:
  dos        ID 0x000 every 0.3 ms (HCRL-style flooding)
  fuzzy      random ID and data every 0.5 ms
  spoof      a fixed payload for one ID every 1 ms on top of normal traffic
  masquerade one ID's real frames are replaced (same timing) by frames with a changed signal byte
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

ECUS = [(0x043F, 10), (0x0316, 10), (0x0260, 20), (0x02A0, 20), (0x0329, 10), (0x0545, 10), (0x0153, 10),
        (0x018F, 10), (0x01F1, 20), (0x0440, 10), (0x04B1, 20), (0x05F0, 50), (0x0690, 100), (0x02C0, 10), (0x0350, 20)]


def normal_frames(dur: float, rng: random.Random):
    out = []
    for k, (cid, period_ms) in enumerate(ECUS):
        t = rng.random() * period_ms / 1000
        n = 0
        while t < dur:
            sig = int(120 + 40 * __import__("math").sin(t / 3 + k)) & 0xFF
            data = [0x05, 0x20 + k, sig, n & 0x0F, 0x00, 0x00, 0xFF if k % 2 else 0x00, (sig + n) & 0xFF]
            out.append([t, cid, 8, data, "R"])
            n += 1
            t += period_ms / 1000 * (1 + rng.gauss(0, 0.01))
    return out


def write(path: Path, frames, t0=1478198376.0):
    frames.sort(key=lambda f: f[0])
    with open(path, "w") as f:
        for t, cid, dlc, data, flag in frames:
            f.write(f"{t0 + t:.6f},{cid:04x},{dlc}," + ",".join(f"{b:02x}" for b in data[:dlc]) + f",{flag}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seconds", type=float, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    write(out / "normal.csv", normal_frames(a.seconds, rng))
    for kind in ("dos", "fuzzy", "spoof", "masquerade"):
        fr = normal_frames(a.seconds, rng)
        # attacks in bursts of 3 s every 8 s, like the HCRL captures
        for s in range(3, int(a.seconds) - 3, 8):
            if kind == "dos":
                t = s
                while t < s + 3:
                    fr.append([t, 0x0000, 8, [0] * 8, "T"]); t += 0.0003
            elif kind == "fuzzy":
                t = s
                while t < s + 3:
                    fr.append([t, rng.randrange(0x800), 8, [rng.randrange(256) for _ in range(8)], "T"]); t += 0.0005
            elif kind == "spoof":
                t = s
                while t < s + 3:
                    fr.append([t, 0x0316, 8, [0x05, 0x21, 0x68, 0x09, 0x21, 0x21, 0x00, 0x6F], "T"]); t += 0.001
            else:
                for f in fr:
                    if f[1] == 0x0260 and s <= f[0] < s + 3 and f[4] == "R":
                        f[3] = list(f[3]); f[3][2] = (f[3][2] + 90) & 0xFF; f[4] = "T"
        write(out / f"{kind}.csv", fr)
    print(f"wrote synthetic CAN logs to {out}")


if __name__ == "__main__":
    main()
