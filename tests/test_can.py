import subprocess
import sys
from pathlib import Path

import pytest

from canids.baselines import rules
from canids.data import load_candump, load_hcrl
from canids.views import raw_view, summary_view
from canids.windows import features, profile, windows

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    out = tmp_path_factory.mktemp("syn")
    subprocess.run([sys.executable, "-m", "scripts.make_synthetic", "--out", str(out), "--seconds", "12"], check=True, cwd=ROOT)
    return out


def test_hcrl_parser_handles_short_dlc(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("1478198376.389427,0316,8,05,21,68,09,21,21,00,6f,R\n1478198376.389636,018f,2,fe,5b,T\n")
    df = load_hcrl(f)
    assert list(df["id"]) == [0x316, 0x18F] and list(df["dlc"]) == [8, 2]
    assert df["data"].iloc[1] == "fe5b" and list(df["label"]) == [0, 1]


def test_candump_parser_and_intervals(tmp_path):
    log = tmp_path / "a.log"
    log.write_text("(100.000000) can0 1A2#DEADBEEF\n(101.500000) can0 0C0#00\n(103.000000) can0 1A2#00\n")
    iv = tmp_path / "a.csv"
    iv.write_text("start_s,end_s,id_hex\n1.0,2.0,0C0\n")
    df = load_candump(log, iv)
    assert list(df["label"]) == [0, 1, 0] and df["data"].iloc[0] == "deadbeef"


def test_features_separate_flooding_from_normal(syn):
    prof = profile(load_hcrl(syn / "normal.csv"))
    dos = [w for w in windows(load_hcrl(syn / "dos.csv"), 200) if w["label"].mean() > 0.3][0]
    nor = windows(load_hcrl(syn / "normal.csv"), 200)[3]
    assert features(dos, prof)["id0_frac"] > 0.3 and rules(features(dos, prof))[0] == "attack"
    assert rules(features(nor, prof))[0] == "normal"


def test_views_do_not_leak_labels(syn):
    prof = profile(load_hcrl(syn / "normal.csv"))
    w = windows(load_hcrl(syn / "spoof.csv"), 200)[40]
    for text in (raw_view(w, prof), summary_view(w, prof)):
        assert "label" not in text.lower() and ",T" not in text and "injected" not in text.lower()
