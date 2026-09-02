**English** | [繁體中文](README.zh-TW.md)

# integration/ — version assembly & submission (③)

This line turns the trained-encoder / LLM probabilities into the final scored CSV.
It does **no training and no API calls** — it only assembles cached probabilities
into predictions and enforces the official submission format.

- `build_v5k.py` — assembles **#5k** (known-good fallback, public 0.6229).
- `build_v5o.py` — assembles **#5o** (final, public **0.6237**) on top of #5k's output.
- `make_submission.py` — builds the official CSV + enforces structural consistency.
- `eval.py` — weighted macro-F1 metric + label canonicalization (shared with `agent/`).

---

## #5k → #5o version diff

#5o keeps #5k's gate (promise) and evidence_status **exactly**, and swaps the two
fields where dropping the N/A class and using a dedicated encoder transfers:

| Field | #5k | #5o (final) |
|---|---|---|
| promise_status (gate) | RoBERTa + FGM gate **ensemble** (prob-avg argmax) | **unchanged** |
| evidence_status | **ens6** (6-model es ensemble) | **unchanged** |
| verification_timeline | o4 5-class anchor (+ TL3 more5 override) | **tl4 4-class encoder MEAN argmax** — drops N/A, beats o4 by +0.049 train / +0.082 val on gold-Yes rows → weighted +0.007–0.012 (reasoning-bound, transferred) |
| evidence_quality | single MacBERT eq3 argmax | **jointeq (es+eq 2-head) MEAN argmax** — val eq field +0.0218 → weighted +0.0076 |

Mechanics in `build_v5o.py`: it loads `merged_test_v5k.json` (produced by
`build_v5k.py`) as the base, then for every `promise_status == "Yes"` row it
(A) replaces `verification_timeline` with the tl4-MEAN 4-class argmax and
(B) replaces `evidence_quality` with the jointeq-MEAN argmax (Clear vs Not Clear)
when `evidence_status == "Yes"` (else N/A). Non-Yes rows pass through unchanged.

Optional hedge: `TL_LEAF=1` layers the #5d year-frame leaf
(`results/sync/sync_test_tl.json`) as a `more_than_5_years` override.
`EQ_MODE` selects the eq source: `mean` (default), `lert`, or `none` (keep #5k eq).

---

## Probability inputs (`release/probs/`)

`build_v5o.py` reads its probability JSONs from the repo-relative `release/probs/`
folder. The hardcoded Google Drive paths in the original repo have been replaced
with `ROOT / "probs"` (where `ROOT = release/`). Before running, place these files
under `release/probs/`:

```
release/probs/
├── oof/                                   # out-of-fold probs (fitting/verification)
├── test/                                  # 5-fold-mean test probs (#5k inputs)
├── joint_<model>-large_s42/
│   └── test_chinese-<model>-large_jointeq_s42.json        # jointeq (from Drive)
└── tl4_<model>-large_s42/
    └── test_chinese-<model>-large_timeline4_s42_ls00.json # tl4 (from Drive)
```

`<model>` ∈ {`macbert`, `roberta-wwm-ext`, `lert`}. The `jointeq` and `tl4` JSONs
were originally stored on Google Drive (`esg_joint_train/final`,
`esg_cond_train/final`); they **must** be copied into `release/probs/` or `build_v5o.py`
will exit with `MISSING jointeq or tl4 test probs`.

`build_v5k.py` additionally reads the #5k gate/es/timeline probs and the gate-FGM
probs; in the working repo these came from `finetune/results/out`, `finetune/results/r3`,
and the Drive `esg_fgm_gate/final` folder. (This README documents the #5o assembly;
see the package-level `REPRODUCIBILITY.md` for the full input manifest.)

---

## Build commands (Route A — reproduce the CSV without retraining)

Run from the `release/` directory:

```bash
# 1) Assemble #5k base (gate ensemble + ens6 es + macbert eq + o4/TL3 timeline)
python integration/build_v5k.py
#    → results/test_nano/merged_test_v5k.json

# 2) Assemble #5o (timeline=tl4-MEAN argmax; eq=jointeq-MEAN argmax)
python integration/build_v5o.py
#    → results/test_nano/merged_test_v5o_mean.json
#    (TL_LEAF=1 python integration/build_v5o.py  → ..._leaf.json, adds the more5 year leaf)

# 3) Produce the official-format CSV (structural consistency + label normalization)
python integration/make_submission.py \
    --data datasets/test/vpesg4k_test_2000.json \
    --pred results/test_nano/merged_test_v5o_mean.json \
    --out  submission_v5o.csv
#    → submission_v5o.csv  (= the scored file)
```

### Fallback (#5k)

If a challenger does not beat the known-good baseline, build and submit #5k instead:

```bash
python integration/build_v5k.py
python integration/make_submission.py \
    --data datasets/test/vpesg4k_test_2000.json \
    --pred results/test_nano/merged_test_v5k.json \
    --out  submission_v5k.csv
```

---

## make_submission.py — what it enforces (no manual correction)

- Label rename: internal `longer_than_5_years` → official `more_than_5_years`.
- Structural consistency (zero GT violations across all 2000 labeled records):
  - `promise=No` ⇒ timeline / evidence_status / evidence_quality all `N/A`
  - `promise=Yes` ⇒ timeline ≠ `N/A` (fill: `between_2_and_5_years`)
  - `promise=Yes` ⇒ evidence_status ≠ `N/A` (fill: `Yes`)
  - `evidence_status=Yes` ⇒ evidence_quality ≠ `N/A` (fill: `Clear`)
  - `evidence_status ∈ {No, N/A}` ⇒ evidence_quality = `N/A`
- Validation: exact id set (12001–14000), official vocabulary only, correct row count.
- Output: header `id,promise_status,verification_timeline,evidence_status,evidence_quality`,
  UTF-8 **no BOM**, LF line endings, no quoting, rows in test-file id order.
