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
├── README.md               this file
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

---

## 繁體中文

# encoder/ — 微調中文編碼器判別器（5 折交叉驗證）

這是本 ESG 提交套件的第 ② 條主線：負責處理*慣例約束*邊界的**參數化編碼器**，
這些邊界正是提示工程進入平台期之處（標籤由標註慣例決定，而非由文字邏輯決定）。它們在合併後的
2000 筆紀錄（官方訓練集 1000 + 官方驗證集 1000）上、以單一**固定的 5 折切分**訓練，並輸出
校準後的 softmax 機率，供第 ③ 條主線（`integration/`）合併成最終的提交 CSV。

這些編碼器在 Colab GPU（A100/H100）上訓練。確切的逐格操作流程請見 `COLAB_RUNBOOK.md`；本
README 說明它們*做什麼*以及*輸出什麼*。

---

## 檔案

```
encoder/
├── train_encoder.py        single-head 5-fold trainer (gate / es / eq3 / timeline)
├── train_joint_eseq.py     2-head es+eq shared-backbone trainer (produces jointeq probs)
├── COLAB_RUNBOOK.md        step-by-step Colab training runbook (rounds 1–3)
├── README.md               this file
└── data/
    ├── combined_2000.jsonl     the training pool: train1000 + val1000 (id 10001–12000)
    ├── folds_2000.json         the fixed 5-fold split (stratified promise|es|eq, seed 42)
    ├── gate_discriminator.jsonl   gate labels   — promise_status Yes/No (n=2000)
    ├── es_discriminator.jsonl     es labels     — evidence_status Yes/No (n=1627, promise=Yes only)
    └── encoder_multitask.jsonl    eq3 + timeline labels (and per-record es/eq fields for the joint head)
```

---

## 訓練的內容

每個任務都是建立在中文編碼器骨幹上的序列分類頭
（預設為 `hfl/chinese-macbert-large`；也會以 `hfl/chinese-roberta-wwm-ext-large`、
`hfl/chinese-lert-large`、`microsoft/mdeberta-v3-base` 以及多個隨機種子執行以進行集成）。

### `train_encoder.py` — 單頭任務

| `--task`   | 標籤來源                     | 類別                                                           | n     |
|------------|-----------------------------|----------------------------------------------------------------|-------|
| `gate`     | `gate_discriminator.jsonl`  | Yes / No  (promise_status)                                     | 2000  |
| `es`       | `es_discriminator.jsonl`    | Yes / No  (evidence_status, conditioned on promise=Yes)       | 1627  |
| `eq3`      | `encoder_multitask.jsonl`   | Clear / Not Clear / N/A  (evidence_quality, 3-class)          | 1998  |
| `timeline` | `encoder_multitask.jsonl`   | already / within_2_years / between_2_and_5_years / more_than_5_years / N/A | 2000 |

訓練機制（已內建於腳本中，請勿更改）：
- **固定的 5 折交叉驗證**透過 `folds_2000.json` 以紀錄 id 為鍵——與整合步驟所依賴的切分相同，
  因此 OOF 機率不會發生洩漏。
- **類別加權交叉熵**（逆頻率，已正規化）。gate 的 No 類別僅占約 ~18.7% 的紀錄；可選的
  `--weight-cap`（例如 `3.0`）可避免在最小的 timeline 類別
  （`within_2_years`，約 34 筆紀錄）上崩潰。
- **bf16 autocast**、餘弦學習率排程搭配 10% 暖身、AdamW（wd 0.01），並在各折之間清空 GPU 快取。
  mDeBERTa 被強制以 fp32 載入（其 config 聲稱是 fp16）。
- 預設值：`--epochs 4 --bs 16 --lr 2e-5 --max-len 512 --seed 42`。

### `train_joint_eseq.py` — 共享骨幹雙頭（es + eq）

單一骨幹搭配兩個線性頭：一個 **es 頭**（Yes/No，在 promise=Yes 的紀錄上訓練）以及一個
**eq 頭**（Clear / Not Clear，在 es=Yes 的紀錄上訓練），並使用逐紀錄的遮罩損失
（`ignore_index=-100`），讓每筆紀錄只監督它具有標籤的那些頭。
動機：es 與 eq 都在判斷*證據*；共享表徵讓權重 0.35 的 eq 欄位能借用 es 的證據偵測訊號。
支援 `--label-smoothing`。這會產生 #5o 為 evidence_quality 採用的 **jointeq** 機率。

---

## 輸出

每次執行都會為每個 `<tag>` 寫出三個檔案到 `--out-dir`（預設為 `out/`），其中
`<tag>` 編碼了 model / task / seed，因此各次執行絕不會互相覆蓋：

| 檔案                  | 內容                                                                       |
|-----------------------|--------------------------------------------------------------------------|
| `oof_<tag>.json`      | `{id: {label: prob}}` — 所有訓練紀錄的**折外（out-of-fold）**機率（該折模型從未看過該筆紀錄）。用於*擬合與驗證*整合。 |
| `test_<tag>.json`     | `{id: {label: prob}}` — **5 個折模型的平均**在官方測試集上的結果（id 12001–14000）。用於*產生*提交。 |
| `cv_<tag>.txt`        | 各折與整體的 OOF macro-F1 紀錄。                                            |

`train_joint_eseq.py` 也類似地寫出 `oof_/test_<model>_jointes_s<seed>.json` 與
`oof_/test_<model>_jointeq_s<seed>.json`（分別為 es 與 eq 兩個頭）。

**誠實協定**：OOF 機率用於擬合／驗證整合規則；5 折平均的測試機率用於提交。兩者絕不混用——這正是
讓保留的 val 數字維持為誠實估計的關鍵。

---

## 如何執行

單一任務（Colab）：
```bash
python train_encoder.py --task gate \
    --data-dir data \
    --test-file vpesg4k_test_2000.json \
    --out-dir out
```
對 `es`、`eq3`、`timeline` 重複執行；對 `timeline` 加上 `--weight-cap 3.0 --lr 1e-5`。
加上 `--model hfl/chinese-roberta-wwm-ext-large`（或 lert / mdeberta）以及 `--seed 1/2/3`
來產生多樣化的集成成員。

聯合 es+eq 頭：
```bash
python train_joint_eseq.py \
    --data-dir data \
    --test-file vpesg4k_test_2000.json \
    --out-dir out
```

將產生的 `oof_*.json` / `test_*.json` 收集到套件的 `probs/` 目錄中，然後執行第 ③ 條主線
（`integration/`）以組裝出提交 CSV。完整的重現檢查清單在套件根目錄的 `REPRODUCIBILITY.md`。

> 官方測試 JSON（`vpesg4k_test_2000.json`）是從套件中的 `datasets/test/` 讀取的；透過
> `--test-file` 傳入其路徑。此處的編碼器只需要 `data/` 中的三個資料檔案外加該測試檔案。

---

## 參考 OOF macro-F1（合併後 2000，單模型）

| task                          | MacBERT-large | RoBERTa-wwm-ext-large | LERT-large | 3-model mean |
|-------------------------------|---------------|-----------------------|------------|--------------|
| gate (promise Yes/No)         | 0.7992        | **0.8174**            | 0.7996     | 0.8134       |
| es (Yes/No)                   | 0.7335        | 0.7348                | 0.7297     | **0.7570**   |
| eq3 (Clear/Not Clear/N/A)     | 0.5643        | 0.6013                | 0.5729     | **0.6067**   |
| timeline (5-class, capped)    | 0.5413        | —                     | —          | —            |

LLM 的「待超越基準線」（val macro）：gate 0.737、es 0.646、timeline 0.537。編碼器的
gate 與 es 都決定性地超越了它們——這是系統中最大的單一槓桿。
