# AI CUP 2026 ESG Promise Verification — #5o Submission Package (public 0.6237)

AI CUP 2026 ESG Promise Verification Competition. This package reproduces our final
submission **#5o** (public weighted macro-F1 = **0.6237**, rank 20).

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

## Directory layout

```
release/
├── README.md                  ← this file
├── REPRODUCIBILITY.md         ← step-by-step checklist to reproduce #5o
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

---

## 繁體中文

# AI CUP 2026 ESG 永續承諾驗證競賽 — #5o 繳交封裝包（public 0.6237）

AI CUP 2026 ESG 承諾驗證競賽。此封裝包可重現我們的最終繳交版本
**#5o**（public 加權 macro-F1 = **0.6237**，rank 20）。

系統將每一段 ESG 報告書文字分類為 4 個欄位：

| 欄位 | 類別 | 權重 |
|---|---|---|
| promise_status | Yes / No | 0.20 |
| verification_timeline | already / within_2_years / between_2_and_5_years / more_than_5_years / N/A | 0.15 |
| evidence_status | Yes / No / N/A | 0.30 |
| evidence_quality | Clear / Not Clear / Misleading / N/A | 0.35 |

分數 = 4 個欄位的加權 macro-F1。

## 這是什麼

一套**混合系統**，分為三條清楚分離的路線：

1. **`agent/`** — 一條代理式 LLM 流程（o4-mini / gpt-5.x-nano），負責
   推理導向的判斷（承諾分流訊號、時程推理）。
2. **`encoder/`** — 微調過的中文編碼器判別器（MacBERT / RoBERTa /
   LERT，5-fold CV），負責提示工程無法觸及、由標註慣例界定的邊界。
3. **`integration/`** — 版本組裝：將編碼器／LLM 的機率合併成
   最終的繳交 CSV（`build_v5o.py` → `make_submission.py`）。

中介的 **`probs/`**（out-of-fold + 5-fold-mean 機率 JSON）也一併附上，讓
評分者可以**無需重新訓練任何東西**就能重現 CSV（見下方 Route A）。

## 目錄結構

```
release/
├── README.md                  ← this file
├── REPRODUCIBILITY.md         ← step-by-step checklist to reproduce #5o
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

> ✅ **Route A 所需檔案全部隨附——`git clone` 後即可直接執行。** jointeq（es+eq 雙頭）
> test 機率值在 `probs/joint_<model>-large_s42/`，tl4（條件式 4 類時程）test 機率值在
> `probs/tl4_<model>-large_s42/`，連同 `probs/oof/` 與 `probs/test/` 的 10 個 oof + 10 個 test
> 編碼器 JSON。`build_v5o.py` 依賴的 #5k base 也已隨附於
> `results/test_nano/merged_test_v5k.json`。（任一檔皆可透過 Route B 以
> `encoder/train_joint_eseq.py` 與 Colab notebooks 重新產生。）

## 兩種重現路線

### Route A — 不重新訓練即可重現 CSV（約 5 分鐘，無需 GPU）
前置條件：無需另外下載——所有機率 JSON **與** #5k base 都已在 repo 內（見上方說明）。
只需安裝下方的組裝器套件。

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

### Route B — 從頭重新訓練編碼器（約 1 小時，Colab GPU）
在 A100/H100 上依照 `encoder/COLAB_RUNBOOK.md` 進行：

```text
python encoder/train_encoder.py --task gate       → oof_/test_ gate probs
python encoder/train_encoder.py --task es         → oof_/test_ es probs
python encoder/train_encoder.py --task eq3         → oof_/test_ eq3 probs
python encoder/train_encoder.py --task timeline    → oof_/test_ timeline probs
python encoder/train_joint_eseq.py                 → jointeq probs
# run encoder/notebooks/esg_cond_train.ipynb       → tl4 (conditional 4-class) probs
# download all probs → release/probs/ → then run Route A
```

## #5k → #5o（變動內容）

| 欄位 | #5k | #5o（最終） |
|---|---|---|
| promise (gate) | RoBERTa + FGM ensemble | unchanged |
| evidence_status | ens6 ensemble | unchanged |
| verification_timeline | o4 5-class anchor | **tl4 4-class encoder-mean argmax**（捨棄 N/A；+0.0257 已轉移） |
| evidence_quality | single MacBERT | **jointeq double-head mean argmax**（欄位 +0.0218 → 加權 +0.0076） |

## 備註

- **API 金鑰**：LLM 流程需要在 `.env` 檔中放入 OpenAI 金鑰
  （`OPENAI_API_KEY=...`）。`.env` **絕不**會被提交（見 `.gitignore`）。
- **標籤備註**：train/prompts 使用 `longer_than_5_years`；官方 GT 與 CSV 使用
  `more_than_5_years` — 在 `integration/eval.py` 中正規化，並在
  `make_submission.py` 中重新命名。
- 完整的逐步評分者檢查清單，請見 `REPRODUCIBILITY.md`。
