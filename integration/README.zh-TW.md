[English](README.md) | **繁體中文**

# integration/ — 版本組裝與提交（③）

這條流程線將訓練好的編碼器 / LLM 機率轉換為最終計分的 CSV。
它**不進行任何訓練、不呼叫任何 API**——它只把快取的機率組裝成預測，
並強制套用官方提交格式。

- `build_v5k.py` — 組裝 **#5k**（已知良好的備援版，public 0.6229）。
- `build_v5o.py` — 在 #5k 的輸出之上組裝 **#5o**（最終版，public **0.6237**）。
- `make_submission.py` — 建立官方 CSV 並強制結構一致性。
- `eval.py` — 加權 macro-F1 指標 + 標籤正規化（與 `agent/` 共用）。

---

## #5k → #5o 版本差異

#5o **完全**保留 #5k 的 gate（promise）與 evidence_status，並替換了那兩個
在捨棄 N/A 類別並改用專屬編碼器後能成功轉移的欄位：

| 欄位 | #5k | #5o（最終版） |
|---|---|---|
| promise_status (gate) | RoBERTa + FGM gate **集成**（機率平均後 argmax） | **不變** |
| evidence_status | **ens6**（6 模型 es 集成） | **不變** |
| verification_timeline | o4 5 類錨點（+ TL3 more5 覆寫） | **tl4 4 類編碼器 MEAN argmax** — 捨棄 N/A，在 gold-Yes 列上比 o4 高出 train +0.049 / val +0.082 → 加權 +0.007–0.012（推理綁定，可轉移） |
| evidence_quality | 單一 MacBERT eq3 argmax | **jointeq（es+eq 雙頭）MEAN argmax** — val eq 欄位 +0.0218 → 加權 +0.0076 |

`build_v5o.py` 中的運作機制：它載入 `merged_test_v5k.json`（由
`build_v5k.py` 產生）作為基底，然後對每一列 `promise_status == "Yes"` 的紀錄
(A) 以 tl4-MEAN 4 類 argmax 取代 `verification_timeline`，且
(B) 當 `evidence_status == "Yes"` 時以 jointeq-MEAN argmax（Clear vs Not Clear）
取代 `evidence_quality`（否則為 N/A）。非 Yes 的列原樣通過、不做更動。

可選的避險：`TL_LEAF=1` 會疊加 #5d 的 year-frame 葉節點
（`results/sync/sync_test_tl.json`）作為 `more_than_5_years` 覆寫。
`EQ_MODE` 選擇 eq 來源：`mean`（預設）、`lert` 或 `none`（保留 #5k 的 eq）。

---

## 機率輸入（`release/probs/`）

`build_v5o.py` 從相對於 repo 的 `release/probs/` 資料夾讀取它的機率 JSON 檔。
原始 repo 中寫死的 Google Drive 路徑已被替換為
`ROOT / "probs"`（其中 `ROOT = release/`）。執行前，請將下列檔案
放在 `release/probs/` 之下：

```
release/probs/
├── oof/                                   # out-of-fold probs (fitting/verification)
├── test/                                  # 5-fold-mean test probs (#5k inputs)
├── joint_<model>-large_s42/
│   └── test_chinese-<model>-large_jointeq_s42.json        # jointeq (from Drive)
└── tl4_<model>-large_s42/
    └── test_chinese-<model>-large_timeline4_s42_ls00.json # tl4 (from Drive)
```

`<model>` ∈ {`macbert`, `roberta-wwm-ext`, `lert`}。`jointeq` 與 `tl4` 的 JSON
原本儲存在 Google Drive 上（`esg_joint_train/final`、
`esg_cond_train/final`）；它們**必須**被複製到 `release/probs/`，否則 `build_v5o.py`
將以 `MISSING jointeq or tl4 test probs` 結束。

`build_v5k.py` 另外會讀取 #5k 的 gate/es/timeline 機率以及 gate-FGM
機率；在實際運作的 repo 中，這些來自 `finetune/results/out`、`finetune/results/r3`
以及 Drive 的 `esg_fgm_gate/final` 資料夾。（本 README 記錄 #5o 的組裝；
完整的輸入清單請見套件層級的 `REPRODUCIBILITY.zh-TW.md`。）

---

## 建置指令（路線 A — 不重新訓練即可重現 CSV）

從 `release/` 目錄執行：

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

### 備援（#5k）

若挑戰版未能勝過已知良好的基準，則改為建置並提交 #5k：

```bash
python integration/build_v5k.py
python integration/make_submission.py \
    --data datasets/test/vpesg4k_test_2000.json \
    --pred results/test_nano/merged_test_v5k.json \
    --out  submission_v5k.csv
```

---

## make_submission.py — 它強制執行的內容（無需人工修正）

- 標籤重新命名：內部的 `longer_than_5_years` → 官方的 `more_than_5_years`。
- 結構一致性（全部 2000 筆已標註紀錄中零 GT 違規）：
  - `promise=No` ⇒ timeline / evidence_status / evidence_quality 全部為 `N/A`
  - `promise=Yes` ⇒ timeline ≠ `N/A`（填補：`between_2_and_5_years`）
  - `promise=Yes` ⇒ evidence_status ≠ `N/A`（填補：`Yes`）
  - `evidence_status=Yes` ⇒ evidence_quality ≠ `N/A`（填補：`Clear`）
  - `evidence_status ∈ {No, N/A}` ⇒ evidence_quality = `N/A`
- 驗證：精確的 id 集合（12001–14000）、僅限官方詞彙、正確的列數。
- 輸出：標頭 `id,promise_status,verification_timeline,evidence_status,evidence_quality`、
  UTF-8 **無 BOM**、LF 換行、不加引號、列依測試檔的 id 順序排列。
