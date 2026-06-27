# Reproducibility checklist — #5o (public 0.6237)

This walks through reproducing the final submission `submission_v5o.csv`. Two routes:
**A** (assemble the CSV from shipped probabilities, ~5 min, no GPU) and **B** (retrain
the encoders, ~1 h, Colab GPU). Most graders only need Route A.

---

## 0. Prerequisites

- [ ] Python 3.10+ available.
- [ ] (Route A) `pip install -r requirements_encoder.txt` (numpy + scikit-learn for the assembler).
- [ ] (LLM pipeline only) `pip install -r requirements_agent.txt` and a `.env` file with
      `OPENAI_API_KEY=...`. Not needed for Route A — the LLM outputs are already baked into
      the shipped probs/caches.
- [ ] Download the official datasets and place them under `datasets/` (see `datasets/README.md`):
      `vpesg4ktrain1000v1.json`, `vpesg4k_val_1000.json`, `test/vpesg4k_test_2000.json`.

---

## 1. Verify the probability files (`release/probs/`)

The assembler reads probability JSONs from `probs/`. Confirm:

- [ ] `probs/oof/` — 10 files: `oof_chinese-{macbert,roberta-wwm-ext,lert}-large_{gate,es,eq3}_s42.json`
      plus `oof_chinese-macbert-large_timeline_s42.json`. **(shipped in repo)**
- [ ] `probs/test/` — 10 files: the `test_*` counterparts of the above. **(shipped in repo)**
- [x] `probs/joint_<model>-large_s42/test_chinese-<model>-large_jointeq_s42.json` — jointeq
      (es+eq 2-head) test probs. **Shipped** for macbert / roberta-wwm-ext / lert.
- [x] `probs/tl4_<model>-large_s42/test_chinese-<model>-large_timeline4_s42_ls00.json` — tl4
      (conditional 4-class timeline) test probs. **Shipped** for all three backbones.

> Every probability set ships with the repo, so `build_v5o.py` runs after a plain clone.

---

## 2. Route A — assemble the CSV without retraining (~5 min)

- [x] **Path check (already correct).** `integration/build_v5o.py` reads probs from the
      package-relative `probs/` folder (`ROOT / "probs"`) — no Google Drive path, nothing to repoint.
- [ ] **Assemble predictions:**
      ```bash
      python integration/build_v5o.py
      ```
      → produces `results/test_nano/merged_test_v5o_mean.json` (gate/es from the shipped #5k base
      `results/test_nano/merged_test_v5k.json`; timeline = tl4 argmax; eq = jointeq argmax).
- [ ] **Build the official CSV:**
      ```bash
      python integration/make_submission.py \
          --data datasets/test/vpesg4k_test_2000.json \
          --pred results/test_nano/merged_test_v5o_mean.json \
          --out  results/test_nano/submission_v5o.csv
      ```
- [ ] **Compare** the regenerated `submission_v5o.csv` against the shipped one — they must be
      **row-for-row identical**.

---

## 3. Route B — retrain the encoders (~1 h, Colab GPU)

Follow `encoder/COLAB_RUNBOOK.md` on an A100/H100. Fixed 5-fold split
`encoder/data/folds_2000.json` (stratified on promise|es|eq, seed 42) — do not change it.

- [ ] `python encoder/train_encoder.py --task gate` → oof_/test_ gate probs
- [ ] `python encoder/train_encoder.py --task es` → oof_/test_ es probs
- [ ] `python encoder/train_encoder.py --task eq3` → oof_/test_ eq3 probs
- [ ] `python encoder/train_encoder.py --task timeline` → oof_/test_ timeline probs
- [ ] `python encoder/train_joint_eseq.py` → jointeq probs
- [ ] run `encoder/notebooks/esg_cond_train.ipynb` → tl4 (conditional 4-class) probs
- [ ] download all probs into `release/probs/` → then run **Route A**.

---

## 4. Final submission checklist

- [x] `release/probs/` contains every probability JSON — `oof/`, `test/`, `joint_*/` (jointeq),
      `tl4_*/` — all shipped.
- [x] `build_v5o.py` reads probs from the relative `probs/` folder and runs locally (already so).
- [ ] The regenerated CSV is **row-for-row identical** to the originally submitted
      `submission_v5o.csv`.
- [ ] The package excludes `.env`, `results/`, `__pycache__/`, `tmp/`, and abandoned
      experiment/Qwen files.
- [ ] `README.md` states score 0.6237 and documents Routes A/B.
- [ ] The technical report (submitted separately), the code, and the CSV describe the same system.
- [ ] CSV passes the `make_submission.py` validators:
      promise=No ⇒ all N/A; es=Yes ⇒ eq≠N/A; es∈{No,N/A} ⇒ eq=N/A; official label vocab;
      complete id set 12001–14000; UTF-8 no-BOM / LF.

---

## 繁體中文

# 重現性檢查清單 — #5o（public 0.6237）

本文逐步說明如何重現最終提交檔 `submission_v5o.csv`。共有兩條路徑：
**A**（從隨附的機率值組裝出 CSV，約 5 分鐘，不需 GPU）與 **B**（重新訓練
編碼器，約 1 小時，Colab GPU）。多數評審只需要路徑 A。

---

## 0. 前置需求

- [ ] 具備 Python 3.10+。
- [ ] （路徑 A）`pip install -r requirements_encoder.txt`（組裝器所需的 numpy + scikit-learn）。
- [ ] （僅 LLM pipeline 需要）`pip install -r requirements_agent.txt`，並準備一個內含
      `OPENAI_API_KEY=...` 的 `.env` 檔。路徑 A 不需要——LLM 的輸出已經烘焙進
      隨附的機率值／快取中。
- [ ] 自競賽平台下載官方資料集並放入 `datasets/`（見 `datasets/README.md`）：
      `vpesg4ktrain1000v1.json`、`vpesg4k_val_1000.json`、`test/vpesg4k_test_2000.json`。

---

## 1. 驗證機率值檔案（`release/probs/`）

組裝器會從 `probs/` 讀取機率值 JSON。請確認：

- [ ] `probs/oof/` — 10 個檔案：`oof_chinese-{macbert,roberta-wwm-ext,lert}-large_{gate,es,eq3}_s42.json`
      外加 `oof_chinese-macbert-large_timeline_s42.json`。**（隨 repo 提供）**
- [ ] `probs/test/` — 10 個檔案：上述各檔的 `test_*` 對應版本。**（隨 repo 提供）**
- [x] `probs/joint_<model>-large_s42/test_chinese-<model>-large_jointeq_s42.json` — jointeq
      （es+eq 雙頭）test 機率值。**已隨附**（macbert／roberta-wwm-ext／lert 三者）。
- [x] `probs/tl4_<model>-large_s42/test_chinese-<model>-large_timeline4_s42_ls00.json` — tl4
      （條件式 4 類時程）test 機率值。**已隨附**（三個 backbone 皆有）。

> 所有機率值都隨 repo 提供，`build_v5o.py` 在 clone 後即可直接執行。

---

## 2. 路徑 A — 不重新訓練即組裝出 CSV（約 5 分鐘）

- [x] **路徑檢查（已正確）。** `integration/build_v5o.py` 從套件相對的 `probs/` 資料夾
      （`ROOT / "probs"`）讀取機率值——沒有 Google Drive 路徑，不需重新指向。
- [ ] **組裝預測：**
      ```bash
      python integration/build_v5o.py
      ```
      → 產生 `results/test_nano/merged_test_v5o_mean.json`（gate／es 沿用自隨附的 #5k base
      `results/test_nano/merged_test_v5k.json`；timeline = tl4 argmax；eq = jointeq argmax）。
- [ ] **建立官方 CSV：**
      ```bash
      python integration/make_submission.py \
          --data datasets/test/vpesg4k_test_2000.json \
          --pred results/test_nano/merged_test_v5o_mean.json \
          --out  results/test_nano/submission_v5o.csv
      ```
- [ ] **比對**重新產生的 `submission_v5o.csv` 與隨附版本——兩者必須
      **逐列完全相同**。

---

## 3. 路徑 B — 重新訓練編碼器（約 1 小時，Colab GPU）

在 A100/H100 上依循 `encoder/COLAB_RUNBOOK.md`。固定的 5-fold 切分
`encoder/data/folds_2000.json`（以 promise|es|eq 分層，seed 42）——請勿更動。

- [ ] `python encoder/train_encoder.py --task gate` → oof_/test_ gate 機率值
- [ ] `python encoder/train_encoder.py --task es` → oof_/test_ es 機率值
- [ ] `python encoder/train_encoder.py --task eq3` → oof_/test_ eq3 機率值
- [ ] `python encoder/train_encoder.py --task timeline` → oof_/test_ timeline 機率值
- [ ] `python encoder/train_joint_eseq.py` → jointeq 機率值
- [ ] 執行 `encoder/notebooks/esg_cond_train.ipynb` → tl4（條件式 4 類）機率值
- [ ] 將所有機率值下載至 `release/probs/` → 然後執行**路徑 A**。

---

## 4. 最終提交檢查清單

- [x] `release/probs/` 內含每一個機率值 JSON——`oof/`、`test/`、`joint_*/`（jointeq）、
      `tl4_*/`——全部隨附。
- [x] `build_v5o.py` 從相對的 `probs/` 資料夾讀取機率值，可於本機執行（已是如此）。
- [ ] 重新產生的 CSV 與最初提交的 `submission_v5o.csv` **逐列完全相同**。
- [ ] 套件已排除 `.env`、`results/`、`__pycache__/`、`tmp/`，以及廢棄的
      實驗／Qwen 檔案。
- [ ] `README.md` 載明分數 0.6237 並記錄路徑 A／B。
- [ ] 技術報告（另行繳交）、程式碼與 CSV 描述的是同一套系統。
- [ ] CSV 通過 `make_submission.py` 的驗證器：
      promise=No ⇒ 全部 N/A；es=Yes ⇒ eq≠N/A；es∈{No,N/A} ⇒ eq=N/A；官方標籤詞彙；
      完整的 id 集 12001–14000；UTF-8 no-BOM / LF。
