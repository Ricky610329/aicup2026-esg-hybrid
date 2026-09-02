**English** | [繁體中文](README.zh-TW.md)

> [!IMPORTANT]
> **Private leaderboard rank 5 (0.6465768) — final result NOT counted.**
> The organizers did not receive our technical report because of a document-upload error, so this
> result was excluded from the final ranking and awards. The report is now published in this repo:
> [`docs/TEAM_10339_report.pdf`](docs/TEAM_10339_report.pdf).

# AI CUP 2026 ESG Promise Verification — #5o Submission Package (private 0.6466 / public 0.6237)

AI CUP 2026 ESG Promise Verification Competition, TEAM_10339. This package reproduces our final
submission **#5o** (private weighted macro-F1 = **0.6465768**, rank 5; public = 0.6237, rank 20).

The system classifies each ESG-report passage into 4 fields:

| Field | Classes | Weight |
|---|---|---|
| promise_status | Yes / No | 0.20 |
| verification_timeline | already / within_2_years / between_2_and_5_years / more_than_5_years / N/A | 0.15 |
| evidence_status | Yes / No / N/A | 0.30 |
| evidence_quality | Clear / Not Clear / Misleading / N/A | 0.35 |

Score = weighted macro-F1 across the 4 fields.

## What this is

A **hybrid system**, organized into three clearly separated lines:

1. **`agent/`** — an agentic LLM pipeline (o4-mini / gpt-5.x-nano) for the
   reasoning-bound judgments (promise gating signals, timeline reasoning).
2. **`encoder/`** — fine-tuned Chinese-encoder discriminators (MacBERT / RoBERTa /
   LERT, 5-fold CV) for the convention-bound boundaries that prompting cannot reach.
3. **`integration/`** — version assembly: merges the encoder/LLM probabilities into
   the final submission CSV (`build_v5o.py` → `make_submission.py`).

Intermediate **`probs/`** (out-of-fold + 5-fold-mean probability JSONs) are shipped so
the grader can reproduce the CSV **without retraining anything** (Route A below).

The full technical report (15 pages, Traditional Chinese) is in
[`docs/TEAM_10339_report.pdf`](docs/TEAM_10339_report.pdf).

## Directory layout

```
release/
├── README.md                  ← this file (English)
├── README.zh-TW.md            ← 繁體中文版
├── REPRODUCIBILITY.md         ← step-by-step checklist to reproduce #5o
├── docs/TEAM_10339_report.pdf ← technical report (15 pp., zh-TW)
├── requirements_agent.txt     ← ① LLM pipeline deps (openai, python-dotenv)
├── requirements_encoder.txt   ← ② encoder training deps (torch/transformers/sklearn/numpy)
├── agent/                     ← ① LLM agent pipeline + prompts
├── encoder/                   ← ② encoder training (scripts, data, Colab notebooks)
├── integration/              ← ③ version assembly → submission CSV
├── probs/                    ← intermediate probabilities (reproduce CSV without retraining)
│   ├── oof/                       out-of-fold probs (integration fitting + evaluate_val.py)
│   ├── test/                      5-fold-mean test probs (gate / es / eq3 / timeline)
│   ├── joint_<model>-large_s42/   jointeq (es+eq 2-head) test probs — shipped
│   └── tl4_<model>-large_s42/     tl4 (conditional 4-class timeline) test probs — shipped
├── datasets/                 ← official data — download yourself (see datasets/README.md)
└── results/test_nano/        ← #5k base (merged_test_v5k.json) + reference submission_v5o.csv
```

> ✅ **Everything for Route A is shipped — it runs after a plain `git clone`.** The jointeq
> (es+eq 2-head) test probs are under `probs/joint_<model>-large_s42/` and the tl4
> (conditional 4-class timeline) test probs under `probs/tl4_<model>-large_s42/`, alongside
> the 10 oof + 10 test encoder JSONs in `probs/oof/` and `probs/test/`. The #5k base that
> `build_v5o.py` builds on is shipped at `results/test_nano/merged_test_v5k.json`. (Route B
> can regenerate any of these via `encoder/train_joint_eseq.py` and the Colab notebooks.)

## Two reproduce routes

### Route A — reproduce the CSV without retraining (~5 min, no GPU)
Prereq: nothing to fetch — all probability JSONs **and** the #5k base are already in the
repo (see the note above). Just install the assembler deps below.

```bash
pip install -r requirements_encoder.txt   # numpy/sklearn for the assembler

# 1) assemble #5o predictions — reads the shipped #5k base
#    (results/test_nano/merged_test_v5k.json) + the jointeq/tl4 test probs,
#    then swaps timeline = tl4 argmax and eq = jointeq argmax.
python integration/build_v5o.py
#    → results/test_nano/merged_test_v5o_mean.json

# 2) build the official-format CSV (structural consistency + label canon)
python integration/make_submission.py \
    --data datasets/test/vpesg4k_test_2000.json \
    --pred results/test_nano/merged_test_v5o_mean.json \
    --out  results/test_nano/submission_v5o.csv
```

### Route B — retrain the encoders from scratch (~1 h, Colab GPU)
Follow `encoder/COLAB_RUNBOOK.md` on an A100/H100:

```text
python encoder/train_encoder.py --task gate       → oof_/test_ gate probs
python encoder/train_encoder.py --task es         → oof_/test_ es probs
python encoder/train_encoder.py --task eq3         → oof_/test_ eq3 probs
python encoder/train_encoder.py --task timeline    → oof_/test_ timeline probs
python encoder/train_joint_eseq.py                 → jointeq probs
# run encoder/notebooks/esg_cond_train.ipynb       → tl4 (conditional 4-class) probs
# download all probs → release/probs/ → then run Route A
```

## #5k → #5o (what changed)

| Field | #5k | #5o (final) |
|---|---|---|
| promise (gate) | RoBERTa + FGM ensemble | unchanged |
| evidence_status | ens6 ensemble | unchanged |
| verification_timeline | o4 5-class anchor | **tl4 4-class encoder-mean argmax** (drops N/A; +0.0257 transferred) |
| evidence_quality | single MacBERT | **jointeq double-head mean argmax** (field +0.0218 → weighted +0.0076) |

## Notes

- **API keys**: the LLM pipeline needs an OpenAI key in a `.env` file
  (`OPENAI_API_KEY=...`). `.env` is **never** committed (see `.gitignore`).
- **Label note**: train/prompts use `longer_than_5_years`; the official GT and CSV use
  `more_than_5_years` — canonicalized in `integration/eval.py`, renamed in
  `make_submission.py`.
- For the full step-by-step grader checklist, see `REPRODUCIBILITY.md`.
