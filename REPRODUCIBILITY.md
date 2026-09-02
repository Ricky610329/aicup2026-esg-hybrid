**English** | [繁體中文](REPRODUCIBILITY.zh-TW.md)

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
- [ ] `README.md` / `README.zh-TW.md` state the scores (private 0.6465768, public 0.6237) and document Routes A/B.
- [ ] The technical report (submitted separately), the code, and the CSV describe the same system.
- [ ] CSV passes the `make_submission.py` validators:
      promise=No ⇒ all N/A; es=Yes ⇒ eq≠N/A; es∈{No,N/A} ⇒ eq=N/A; official label vocab;
      complete id set 12001–14000; UTF-8 no-BOM / LF.
