# Can a Frontier LLM Read the CAN Bus? Zero-Shot Intrusion Detection on In-Vehicle Networks

**Question.** Given a profile of a car's normal CAN traffic and one window of frames, can today's frontier models (Claude, GPT-6.x via Codex, Gemini), with no training on CAN data, say whether an attack is happening, which kind, and which ID is forged? Where do they beat, match or lose to classic detectors? And is it the crude flooding attacks or the stealthy ones where reasoning helps?

**Status:** pipeline complete and tested on synthetic traffic. Real-data runs to come.

## Why this, why now

- Most LLM work on CAN intrusion detection **fine-tunes** models: CAN-BERT, CAN-SecureBERT/CAN-LLAMA2 (arXiv 2311.12074), and PA-JJAMA (fine-tuned SecureBERT, LLaMA-2 and LLaMA-3 on the Car-Hacking dataset). CAN-QA (arXiv 2604.24935, April 2026) benchmarks LLM *question answering* over CAN traffic, and CANMentor (arXiv 2611.07853) pairs large and small models.
- The most-used dataset, HCRL Car-Hacking, has **easy flooding attacks**: DoS injects ID 0x000 every 0.3 ms, and fuzzy and spoofing attacks inject at a 0.5–1 ms rate. Simple rate rules catch them.
- The ROAD dataset (ORNL, arXiv 2012.14600) adds **stealthy masquerade attacks**, where forged frames replace real ones at the normal rate and only the payload is wrong. Classic detectors struggle there.

**This study's angle:** a zero-shot, current-model evaluation that splits the result by attack stealth. It compares models with rules and a trained RandomForest on identical windows, tests whether the model gets raw frames or a statistical summary (the ablation), and reports the latency gap to real time honestly.

## Design

| Part | What |
| --- | --- |
| Data | HCRL Car-Hacking (DoS, fuzzy, gear and RPM spoofing) and ROAD (masquerade, fuzzing); `scripts/make_synthetic.py` for offline tests |
| Windows | 200 consecutive frames; attack if ≥1% injected; windows with only a trace of injection are skipped as ambiguous |
| No leakage | normal profile built only from the first half of the attack-free capture; train/test split by time within each file; labels never shown (tested) |
| Views (ablation) | **raw**: the frames + profile. **summary**: window statistics vs. profile (rates, unknown IDs, constant-byte violations, novel payloads, timing) |
| Baselines | threshold rules; RandomForest on the same statistics, trained on the train half |
| Output | JSON verdict, attack family, suspicious IDs, confidence, reason |
| Metrics | recall per attack family, false-alarm rate on normal windows, F1, attack-type accuracy, injected-ID localisation, latency vs. window length (Wilson 95% CIs) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Data (not redistributed; cite the datasets):
- **HCRL Car-Hacking:** request/download from the HCRL datasets page, then place the CSVs under `data/raw/hcrl/`.
- **ROAD:** download from ORNL; place the logs under `data/raw/road/` and write an intervals CSV (`start_s,end_s,id_hex`) per attack log from its metadata.

Models: `claude_cli`, `codex_cli`, `antigravity_cli` (or `gemini_cli`) use your subscriptions; API providers are also supported (see `eval/llm.py`).

## Running

```bash
python -m scripts.make_synthetic && python -m scripts.build_set --dataset synthetic
python -m scripts.run_eval --dataset synthetic --provider mock --limit 20    # offline smoke test
python -m scripts.build_set --dataset hcrl && python -m scripts.run_eval --dataset hcrl --models claude --limit 10   # pilot
python -m scripts.run_eval --dataset hcrl && python -m scripts.run_eval --dataset road
python -m analysis.report --dataset hcrl && python -m analysis.report --dataset road
```

Budget: about 300 test windows × 2 views × 3 models ≈ 1,800 calls per dataset; raw-view prompts are long (~6k tokens). Spread runs over days on subscription limits, or run the raw view on a 100-window subset.

## Plan (3 weeks)

- **Week 1:** get both datasets; build and check windows; pilot 10 windows per view; freeze the prompt.
- **Week 2:** full runs on HCRL and ROAD; baselines.
- **Week 3:** analysis, with the headline split: flooding (HCRL) vs. masquerade (ROAD); case studies where the model's stated reason is right, right for the wrong reason, or wrong; paper.

## Limitations

Window-level, offline detection (not in-vehicle); two vehicles; LLM latency is orders of magnitude above real time, so the realistic use is alert triage and explanation. CLI runs describe models as shipped in their agents; log the model IDs and dates.

## Paper outline

1. Introduction. 2. Related work (fine-tuned LLM IDS, CAN-QA, dataset critiques). 3. Data, windows and leakage controls. 4. Protocol. 5. Results by attack stealth. 6. Explanations: are the reasons faithful? 7. Limitations: latency and deployment. 8. Conclusion.
