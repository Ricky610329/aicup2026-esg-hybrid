[English](README.md) | **繁體中文**

> [!IMPORTANT]
> **私榜（Private LB）第 5 名（0.6465768）— 最終成績未採計。**
> 因報告書文件上傳失誤，主辦單位未收到本隊報告書，最終成績未被採計、未列入最終排名與得獎名單。
> 報告書已補上傳至本 repo：[`docs/TEAM_10339_report.pdf`](docs/TEAM_10339_report.pdf)。

# AI CUP 2026 ESG 永續承諾驗證競賽 — #5o 繳交封裝包（private 0.6466 / public 0.6237）

AI CUP 2026 ESG 承諾驗證競賽，TEAM_10339。此封裝包可重現我們的最終繳交版本
**#5o**（private 加權 macro-F1 = **0.6465768**，rank 5；public = 0.6237，rank 20）。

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

完整技術報告書（15 頁，繁體中文）請見
[`docs/TEAM_10339_report.pdf`](docs/TEAM_10339_report.pdf)。

## 目錄結構

```
release/
├── README.md                  ← English 版
├── README.zh-TW.md            ← 本檔（繁體中文）
├── REPRODUCIBILITY.md         ← 重現 #5o 的逐步檢查清單（另有 REPRODUCIBILITY.zh-TW.md）
├── docs/TEAM_10339_report.pdf ← 技術報告書（15 頁，繁體中文）
├── requirements_agent.txt     ← ① LLM 流程套件（openai, python-dotenv）
├── requirements_encoder.txt   ← ② 編碼器訓練套件（torch/transformers/sklearn/numpy）
├── agent/                     ← ① LLM agent 流程 + 提示詞
├── encoder/                   ← ② 編碼器訓練（腳本、資料、Colab notebooks）
├── integration/              ← ③ 版本組裝 → 繳交 CSV
├── probs/                    ← 中介機率值（不重新訓練即可重現 CSV）
│   ├── oof/                       out-of-fold 機率（整合擬合 + evaluate_val.py）
│   ├── test/                      5-fold-mean test 機率（gate / es / eq3 / timeline）
│   ├── joint_<model>-large_s42/   jointeq（es+eq 雙頭）test 機率 — 已隨附
│   └── tl4_<model>-large_s42/     tl4（條件式 4 類時程）test 機率 — 已隨附
├── datasets/                 ← 官方資料 — 請自行下載（見 datasets/README.zh-TW.md）
└── results/test_nano/        ← #5k base（merged_test_v5k.json）+ 參考用 submission_v5o.csv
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
- 完整的逐步評分者檢查清單，請見 `REPRODUCIBILITY.zh-TW.md`。
