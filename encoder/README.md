**English** | [繁體中文](README.zh-TW.md)

# encoder/ — Fine-tuned Chinese-encoder discriminators (5-fold CV)

This is line ② of this AI CUP 2026 ESG submission package: the **parametric encoders**
that handle the *convention-bound* boundaries where prompting plateaus (the label is set
by annotation convention, not by text logic). They are trained on the combined 2000
records (official train 1000 + official val 1000) under one **fixed 5-fold split**, and
emit calibrated softmax probabilities that line ③ (`integration/`) merges into the final
submission CSV.

The encoders are trained on a Colab GPU (A100/H100). See `COLAB_RUNBOOK.md` for the exact
cell-by-cell procedure; this README explains *what* they do and *what they output*.

---

## Files

```
encoder/
├── train_encoder.py        single-head 5-fold trainer (gate / es / eq3 / timeline)
├── train_joint_eseq.py     2-head es+eq shared-backbone trainer (produces jointeq probs)
├── COLAB_RUNBOOK.md        step-by-step Colab training runbook (rounds 1–3)
├── README.md               this file (English; README.zh-TW.md = 繁體中文)
└── data/
    ├── combined_2000.jsonl     the training pool: train1000 + val1000 (id 10001–12000)
    ├── folds_2000.json         the fixed 5-fold split (stratified promise|es|eq, seed 42)
    ├── gate_discriminator.jsonl   gate labels   — promise_status Yes/No (n=2000)
    ├── es_discriminator.jsonl     es labels     — evidence_status Yes/No (n=1627, promise=Yes only)
    └── encoder_multitask.jsonl    eq3 + timeline labels (and per-record es/eq fields for the joint head)
```

---

## What gets trained

Each task is a sequence-classification head on a Chinese encoder backbone
(default `hfl/chinese-macbert-large`; also run with `hfl/chinese-roberta-wwm-ext-large`,
`hfl/chinese-lert-large`, `microsoft/mdeberta-v3-base`, and multiple seeds for ensembling).

### `train_encoder.py` — single-head tasks

| `--task`   | label source                | classes                                                        | n     |
|------------|-----------------------------|----------------------------------------------------------------|-------|
| `gate`     | `gate_discriminator.jsonl`  | Yes / No  (promise_status)                                     | 2000  |
| `es`       | `es_discriminator.jsonl`    | Yes / No  (evidence_status, conditioned on promise=Yes)       | 1627  |
| `eq3`      | `encoder_multitask.jsonl`   | Clear / Not Clear / N/A  (evidence_quality, 3-class)          | 1998  |
| `timeline` | `encoder_multitask.jsonl`   | already / within_2_years / between_2_and_5_years / more_than_5_years / N/A | 2000 |

Training mechanics (built into the script, do not change):
- **Fixed 5-fold CV** keyed by record id via `folds_2000.json` — the same split the
  integration step relies on, so OOF probabilities are leakage-free.
- **Class-weighted cross-entropy** (inverse frequency, normalized). The gate No-class is
  only ~18.7% of records; the optional `--weight-cap` (e.g. `3.0`) prevents collapse on the
  tiniest timeline class (`within_2_years`, ~34 records).
- **bf16 autocast**, cosine LR schedule with 10% warmup, AdamW (wd 0.01), GPU cache cleared
  between folds. mDeBERTa is force-loaded fp32 (its config claims fp16).
- Defaults: `--epochs 4 --bs 16 --lr 2e-5 --max-len 512 --seed 42`.

### `train_joint_eseq.py` — shared-backbone 2-head (es + eq)

One backbone with two linear heads: an **es head** (Yes/No, trained on promise=Yes records)
and an **eq head** (Clear / Not Clear, trained on es=Yes records), with per-record masked
losses (`ignore_index=-100`) so each record only supervises the heads it has labels for.
Motivation: es and eq both judge the *evidence*; a shared representation lets the
0.35-weight eq field borrow es's evidence-detection signal. Supports `--label-smoothing`.
This produces the **jointeq** probabilities that #5o adopts for evidence_quality.

---

## Outputs

Every run writes three files per `<tag>` into `--out-dir` (default `out/`), where
`<tag>` encodes model / task / seed so runs never overwrite each other:

| file                  | contents                                                                 |
|-----------------------|--------------------------------------------------------------------------|
| `oof_<tag>.json`      | `{id: {label: prob}}` — **out-of-fold** probs for all training records (the fold model never saw that record). Used to *fit and verify* the integration. |
| `test_<tag>.json`     | `{id: {label: prob}}` — **mean of the 5 fold models** on the official test set (id 12001–14000). Used to *produce* the submission. |
| `cv_<tag>.txt`        | per-fold and overall OOF macro-F1 log.                                   |

`train_joint_eseq.py` analogously writes `oof_/test_<model>_jointes_s<seed>.json` and
`oof_/test_<model>_jointeq_s<seed>.json` (the es and eq heads separately).

**Honesty protocol**: OOF probs are for fitting/verifying integration rules; the 5-fold-mean
test probs are for the submission. The two are never mixed — this is what keeps the held-out
val number an honest estimate.

---

## How to run

Single task (Colab):
```bash
python train_encoder.py --task gate \
    --data-dir data \
    --test-file vpesg4k_test_2000.json \
    --out-dir out
```
Repeat for `es`, `eq3`, `timeline`; for `timeline` add `--weight-cap 3.0 --lr 1e-5`.
Add `--model hfl/chinese-roberta-wwm-ext-large` (or lert / mdeberta) and `--seed 1/2/3`
to produce diverse ensemble members.

Joint es+eq head:
```bash
python train_joint_eseq.py \
    --data-dir data \
    --test-file vpesg4k_test_2000.json \
    --out-dir out
```

Collect the resulting `oof_*.json` / `test_*.json` into the package's `probs/` directory,
then run line ③ (`integration/`) to assemble the submission CSV. The full reproduction
checklist is in the package-root `REPRODUCIBILITY.md`.

> The official test JSON (`vpesg4k_test_2000.json`) is read from `datasets/test/` in the
> package; pass its path via `--test-file`. The encoders here only need the three data files
> in `data/` plus that test file.

---

## Reference OOF macro-F1 (combined 2000, single-model)

| task                          | MacBERT-large | RoBERTa-wwm-ext-large | LERT-large | 3-model mean |
|-------------------------------|---------------|-----------------------|------------|--------------|
| gate (promise Yes/No)         | 0.7992        | **0.8174**            | 0.7996     | 0.8134       |
| es (Yes/No)                   | 0.7335        | 0.7348                | 0.7297     | **0.7570**   |
| eq3 (Clear/Not Clear/N/A)     | 0.5643        | 0.6013                | 0.5729     | **0.6067**   |
| timeline (5-class, capped)    | 0.5413        | —                     | —          | —            |

LLM "lines to beat" (val macro): gate 0.737, es 0.646, timeline 0.537. The encoder
gate and es clear them decisively — this is the largest single lever in the system.
