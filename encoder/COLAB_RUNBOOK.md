# Colab H100 訓練 Runbook（encoder 訊號模型）

一步一步照做。目標：訓出 gate/es/eq3/timeline 四個訊號模型，產出 OOF + test 機率，
回傳本地做 ensemble 軟票整合。協議與背景見 `COLAB_HANDOFF_0612.md`。

## Step 1 — 開機

Colab → Runtime → Change runtime type → **H100 GPU**（Pro/Pay-as-you-go）。

## Step 2 — 上傳一個檔案

把 repo 裡的 `finetune/colab_package.zip`（2.5 MB）拖進 Colab 左側檔案區（或放 Drive）。
裡面已含：訓練腳本、5 個資料檔、官方 test 集、交接說明——只需要這一個檔。

## Step 3 — 逐格執行

```python
# Cell 1: 解壓 + 裝依賴（Colab 已有 torch）
!unzip -o colab_package.zip -d work
!pip -q install transformers scikit-learn
```

```python
# Cell 2: 第一優先 —— gate 判別器
!cd work && python train_encoder.py --task gate \
    --data-dir . --test-file vpesg4k_test_2000.json --out-dir out
```

執行中會印每個 fold 的 macro-F1，最後印 **OOF overall macroF1**。
H100 預估 15–20 分鐘（macbert-large、5 folds、含 test 推論）。

```python
# Cell 3-5: 其餘任務（每個 ~15-20 分）
!cd work && python train_encoder.py --task es       --data-dir . --test-file vpesg4k_test_2000.json --out-dir out
!cd work && python train_encoder.py --task eq3      --data-dir . --test-file vpesg4k_test_2000.json --out-dir out
!cd work && python train_encoder.py --task timeline --data-dir . --test-file vpesg4k_test_2000.json --out-dir out
```

```python
# Cell 6: 打包下載（或存 Drive）
!cd work && zip -r results_encoder.zip out/
from google.colab import files; files.download('work/results_encoder.zip')
```

## 判讀：OOF macro-F1 要贏的線

| 任務 | 基準線 | 贏了代表什麼 |
|---|---|---|
| **gate** | **0.737**（o4 promise macro, val） | 參數化正交票成立 → 直接插 ensemble |
| es | 0.646 | 同上 |
| eq3 | ~0.55（三類 LLM 等效） | 能學到「標註統計規律」的直接證據 |
| timeline | 0.537 | 能力相依欄的參數化測試 |

## 進階（第一輪跑通後）

- 換模型再各跑一輪：`--model hfl/chinese-roberta-wwm-ext-large`
- 換種子：`--seed 1` / `--seed 2` / `--seed 3`
- 多模型 × 多種子的 OOF/test 機率全部回傳——本地軟票 ensemble 一起掃。

## 腳本內建保證

- 固定 fold 切分（`folds_2000.json`，strat: promise|es|eq, seed 42）——防止洩漏，
  本地整合依賴這個切分，**不要改**
- 類別加權 loss（gate 的 No 只佔 18.7%）
- bf16 autocast、fold 間清 GPU 記憶體
- 輸出 softmax 機率（OOF 全 2000 + test 為 5 個 fold 模型平均），不只 argmax

## 疑難排解

- OOM：`--bs 8`（H100 不太可能發生）
- 下載模型逾時：重跑該 cell（HF cache 會續傳）
- `ValueError: Attempting to unscale FP16 gradients`（mdeberta）：舊版 zip 的腳本
  會照 mdeberta config 的 fp16 載入。新版腳本已修（fp32 載入 + 移除 GradScaler）；
  舊 zip 已解壓的話重新上傳 zip 或手動 patch 後重跑該模型
- 載入時的 MISSING（classifier/pooler）與 UNEXPECTED（lm_head 等）警告是正常的——
  MLM checkpoint 換新分類頭本來就會這樣
- 報錯：把 traceback 原文貼回給 Claude

---

# 第二輪（6/12 之後）：多模型 + timeline 修復

第一輪結果：gate OOF 0.7992、es 0.7335、eq3 0.5643（全勝 LLM）、
timeline 0.4377（fold 2/4 崩潰——within_2_years 僅 34 筆 × 無上限類別權重 14.7 所致）。
整合後 val 0.6014 → submission #3 public **0.5986**。

第二輪目標：多模型機率平均（每處 +0.005~0.01）+ timeline 修復。

```python
# Cell A: timeline 修復（權重上限 + 降學習率）
!cd work && python train_encoder.py --task timeline --weight-cap 3.0 --lr 1e-5 \
    --data-dir . --test-file vpesg4k_test_2000.json --out-dir out
```

```python
# Cell B: 多模型 × 三個有效任務（L4 上每行 ~30-60 分；H100 ~10-20 分）
!cd work && for M in hfl/chinese-roberta-wwm-ext-large hfl/chinese-lert-large; do \
    for T in gate es eq3; do \
    python train_encoder.py --task $T --model $M --data-dir . \
        --test-file vpesg4k_test_2000.json --out-dir out; done; done
```

```python
# Cell C（可選,GPU 時間夠再跑）: mdeberta（繁中覆蓋較好）+ macbert 多種子
!cd work && for T in gate es; do \
    python train_encoder.py --task $T --model microsoft/mdeberta-v3-base \
        --data-dir . --test-file vpesg4k_test_2000.json --out-dir out; done
!cd work && for S in 1 2; do for T in gate es; do \
    python train_encoder.py --task $T --seed $S --data-dir . \
        --test-file vpesg4k_test_2000.json --out-dir out; done; done
```

```python
# Cell D: 打包回傳（檔名會自動含模型名/任務/種子,不會互相覆蓋）
!cd work && zip -r results_encoder_r2.zip out/
from google.colab import files; files.download('work/results_encoder_r2.zip')
```

判讀：timeline 修復後 OOF > 0.50 即可用（進機率平均）；> 0.56 可考慮替換 o4。
多模型各自的 OOF 不用贏 macbert——多樣性本身就有價值，回傳全部。

---

# 第三輪：span 監督多任務（promise_string/evidence_string——唯一沒用過的資料通道）

第二輪結果：多模型整合 val 0.6187,但 submission #4 public **0.5877**（過擬合,
詳 CLAUDE.md）。第三輪改打資料通道:標註員圈的承諾/證據原文 span 當輔助監督,
分類頭輸出格式不變,直接可插既有整合。

動機（殘餘錯誤分析,`scripts/residual_span_analysis.py`）:
- encoder 漏掉的承諾（FN）**埋在文中間**（中位相對位置 0.40 vs 抓到的 0.08）且更短
- FP 的信心高達 0.90——不是邊界案例,是自信誤判;span 監督給 No 記錄
  「全文無 span」的結構訊號
- es FP 的數字密度是 TN 的 2 倍——「有數字≠有證據」,evidence span 監督直接打這個

```python
# Cell R3-A: gate_span（roberta 是現任最強 gate,優先）
!cd work && for M in hfl/chinese-roberta-wwm-ext-large hfl/chinese-macbert-large; do \
    python train_encoder_span.py --task gate_span --model $M --data-dir . \
        --test-file vpesg4k_test_2000.json --out-dir out; done
```

```python
# Cell R3-B: es_span（es 用 3 模型平均,所以 3 個都跑）
!cd work && for M in hfl/chinese-macbert-large hfl/chinese-lert-large hfl/chinese-roberta-wwm-ext-large; do \
    python train_encoder_span.py --task es_span --model $M --data-dir . \
        --test-file vpesg4k_test_2000.json --out-dir out; done
```

```python
# Cell R3-C（可選）: lambda 掃描——0.5 不行就試 0.25 / 1.0（只用最強單模型）
!cd work && for L in 0.25 1.0; do \
    python train_encoder_span.py --task gate_span --model hfl/chinese-roberta-wwm-ext-large \
        --lambda-span $L --data-dir . --test-file vpesg4k_test_2000.json --out-dir out; done
```

```python
# Cell R3-D: 打包
!cd work && zip -r results_encoder_r3.zip out/
from google.colab import files; files.download('work/results_encoder_r3.zip')
```

判讀（要贏的線,純分類版 OOF）:**gate_span 要 > 0.8174**（roberta 純分類）、
**es_span 3 模型平均要 > 0.7570**。贏了=span 通道有真訊號;沒贏=該通道也記錄關閉。
注意:span 版的檔名含 `gate_span`/`es_span`,不會覆蓋舊檔,整合腳本按名載入。

## R3 疑難排解:Drive 沒出現檔案時（診斷 + 打包下載）

每個 run 要**全部跑完（5 folds + test 推論）才寫檔**——前 20-25 分鐘 Drive 空著是正常的。
超過 1 小時還是 0 檔案,貼這個 cell（佇列 cell 還在轉就先按它的停止鈕）:

```python
# 診斷 + 打包下載
import os, glob, subprocess, sys, zipfile
print('GPU:', subprocess.run(['nvidia-smi','--query-gpu=name,memory.used','--format=csv,noheader'],
      capture_output=True, text=True).stdout.strip())
for d in ['/content/drive/MyDrive/esg_r3_out', '/content/work/out']:
    fs = glob.glob(d+'/**/*', recursive=True)
    print(d, '->', [os.path.basename(f) for f in fs if os.path.isfile(f)][:30])

# 冒煙測試:1 epoch 小批量,10 分鐘內沒崩 = 腳本沒問題
os.chdir('/content/work')
try:
    r = subprocess.run([sys.executable, 'train_encoder_span.py', '--task', 'gate_span',
                        '--data-dir', '.', '--out-dir', '/tmp/smoke', '--epochs', '1', '--bs', '8'],
                       capture_output=True, text=True, timeout=600)
    print('--- stdout ---'); print(r.stdout[-1500:])
    print('--- stderr ---'); print(r.stderr[-2500:])
except subprocess.TimeoutExpired:
    print('>>> 腳本正常在訓練(10分鐘未崩) — 問題不在訓練腳本,可能只是跑得慢/還沒寫檔')

# 把目前所有成果打包下載(有什麼包什麼)
with zipfile.ZipFile('/content/r3_partial.zip', 'w') as z:
    for d in ['/content/drive/MyDrive/esg_r3_out', '/content/work/out']:
        for f in glob.glob(d+'/**/*', recursive=True):
            if os.path.isfile(f):
                z.write(f, os.path.relpath(f, d))
from google.colab import files; files.download('/content/r3_partial.zip')
```

判讀:
- `GPU:` 不是 A100 → 跑得慢是正常的,等它或換 runtime
- 冒煙測試印出 traceback → 原文貼回給 Claude
- `/content/work/out` 有檔但 Drive 沒有 → 舊 runbook cells(寫 VM 不寫 Drive),
  下載的 zip 已包含這些,回本地整合即可
- 兩邊都空 + 冒煙正常 → 佇列可能根本沒在跑,重新 Run all(已完成的會自動跳過)
