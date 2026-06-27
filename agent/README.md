# agent/ — LLM Cascade + 5-Signal Gate

This is the **reasoning-bound** half of our AI CUP 2026 ESG promise-verification system: an agentic LLM
pipeline that classifies ESG report text into the four scored fields. It is the early
primary engine and remains the source for the reasoning-bound judgments (notably the
timeline year-frame and the promise gate signals). The convention-bound boundaries
(final gate / es / eq probabilities) are produced by the fine-tuned encoders in
`../encoder/` and merged in `../integration/`.

```
text ──▶ step1 (promise_status Yes/No)         prompts/promise_status.txt
          │                                     + 5 commitment signals (gate)
   No ────┴──▶ all fields = N/A
   Yes ───▶ step2a (verification_timeline)      prompts/verification_timeline.txt
        └──▶ step2b (evidence_status,           prompts/evidence.txt
                     evidence_quality)
                          │
                          ▼
                merge → merged.json
```

## Files in this folder

| File | Role |
|---|---|
| `sync_pipeline.py` | Synchronous (non-Batch) full-cascade runner. One full 1000-record round finishes in minutes (~40 s + retries, ~$1/round). |
| `context_engine.py` | Prompt loader + chat-message assembly (`build_messages`). Reads the `.txt` files in `prompts/`. |
| `prompts/` | All system prompts (11 `.txt` files). |
| `README.md` | This file. |

### prompts/ contents

| File | Used by | Purpose |
|---|---|---|
| `promise_status.txt` | step1 | Gate: promise Yes/No (the highest-leverage stage). |
| `verification_timeline.txt` | step2a | 5-class timeline (already / within_2_years / between_2_and_5_years / longer_than_5_years / N/A). |
| `verification_timeline_4class.txt` | step2a (tl4 variant) | 4-class timeline (drops N/A), the #5o year-frame variant. |
| `evidence.txt` | step2b | Joint evidence_status + evidence_quality. |
| `evidence_eqv2.txt`, `evidence_eqv3.txt` | step2b override | Alternate evidence_quality prompt revisions. |
| `evidence_status_only.txt`, `evidence_status_deliberative.txt` | es leaf | Standalone evidence_status prompts. |
| `evidence_quality_only.txt` | eq leaf | Standalone evidence_quality prompt. |
| `promise_signal_s5.txt`, `promise_signal_s6.txt` | gate signals S5/S6 | The two file-based commitment signals (debate-method S5; quote-then-verify S6). |

> **Label note:** prompts use `longer_than_5_years`; the official ground truth / submission
> CSV use `more_than_5_years`. Same class — canonicalized in `../integration/eval.py`,
> renamed at submission time by `../integration/make_submission.py`.

## The 5-signal gate (A2 / A3 / A4 / S5 / S6)

The promise gate is the single highest-leverage stage: one promise false-positive makes
timeline / es / eq all wrong at once. Beyond `step1`'s direct call, the gate fuses **five
bidirectional commitment signals** — each independently asks "is this passage *purely
descriptive* (i.e. NOT a promise)?" and the gate aggregates how many say so:

- **S5** (`prompts/promise_signal_s5.txt`) — debate method: argue the case-for-promise and
  the case-for-descriptive, then return a verdict.
- **S6** (`prompts/promise_signal_s6.txt`) — quote-then-verify: cite the strongest commitment
  span verbatim, then verify it actually expresses intent (not a past record / objective
  description / third-party subject).
- **A2 / A3 / A4** — three further inline anchor prompts (auxiliary-typing / type-conditioned /
  reflective variants). These are defined inline in the integration-side orchestration scripts
  (e.g. `scripts/nano_test_submission.py` in the working repo), not as standalone `.txt` files.
  Only the two file-based signals (S5/S6) are shipped here, since A2/A3/A4 live with the
  integration glue.

This 5-signal gate harvests ~29 gate false-positives and is worth ~+0.010 weighted on val.
In the final #5o stack the *deployed* gate decision is the encoder gate ensemble (see
`../encoder/`); the LLM signals are the reasoning-bound complement that the encoder gate is
fused with.

## How to run the cascade

### 1. Environment

```bash
pip install openai python-dotenv      # see ../requirements_agent.txt when present
```

Python 3.10+ (uses `str | None` syntax in `context_engine.py`).

### 2. `.env` key requirement

The pipeline calls the OpenAI API. Create a `.env` file (in the directory you run from, or
the package root) containing your key — **never commit it**:

```dotenv
OPENAI_API_KEY=sk-...your-key-here...
```

`sync_pipeline.py` calls `load_dotenv()` at import, so the key is read automatically. No key
is bundled in this package.

### 3. Run

```bash
# full validation set, default model
python sync_pipeline.py --model gpt-5.4-mini --data vpesg4k_val_1000.json

# quick smoke test on 200 records, more workers
python sync_pipeline.py --model gpt-5.4-nano --sample 200 --workers 24

# reference o4-mini run, custom output tag
python sync_pipeline.py --model o4-mini --tag o4mini_ref

# iterate only step2b (reuse step1+step2a from a prior run dir)
python sync_pipeline.py --model gpt-5.4-mini \
    --baseline-from results/sync/prev_run \
    --prompt-step2b evidence_eqv3.txt
```

Key flags: `--model` (required), `--data`, `--sample` (0 = full), `--workers` (default 24),
`--temperature`, `--reasoning-effort {none,low,medium,high}`, `--tag` (output dir),
`--prompt-step2b` (override the step2b prompt), `--baseline-from` (reuse step1/step2a and
only re-run step2b).

Outputs go to `results/sync/<tag>/`: `step1.json`, `step2a.json`, `step2b.json`, and the
merged `merged.json`. If the input data carries ground-truth labels, a weighted macro-F1
report is printed at the end.

### Model note

`o4-mini` is deprecated by OpenAI; the official successor is `gpt-5.4-mini` (same cost,
stronger — recalibrate prompts when switching, since a prompt tuned for one model can
collapse on another). `gpt-5.4-nano` is the cheap dev/aux model (supports temperature,
logprobs, and `reasoning_effort`).

## Import-path note (this is a copy)

In the working repo, `sync_pipeline.py` imports `from src.context_engine import build_messages`
and `from src.eval import evaluate, print_results`, resolved via `ROOT = parent.parent` on
`sys.path`. In this release layout, `context_engine.py` sits beside `sync_pipeline.py` in
`agent/`, and `eval.py` lives in `../integration/`. To run from within this package, either:

- keep the original `src/` layout when reproducing, **or**
- adjust the two imports to `from context_engine import build_messages` and add
  `../integration` to `sys.path` for `eval` (only needed if you run scoring here; the merged
  JSON is produced regardless).

The shipped copy is byte-identical to the working-repo source so reproductions match exactly.

---

## 繁體中文

# agent/ — LLM 串接管線 + 5 訊號閘門

這是本 ESG 永續承諾驗證系統中**受推理約束（reasoning-bound）**的那一半：一條代理式（agentic）
LLM 管線，將 ESG 報告文字分類到四個計分欄位。它是早期的主要引擎，並且仍是受推理約束之判斷的
來源（尤其是時間軸的年份框架，以及承諾閘門訊號）。受慣例約束（convention-bound）的邊界
（最終的 gate / es / eq 機率）則由 `../encoder/` 中微調過的編碼器產生，並在 `../integration/`
中合併。

```
text ──▶ step1 (promise_status Yes/No)         prompts/promise_status.txt
          │                                     + 5 commitment signals (gate)
   No ────┴──▶ all fields = N/A
   Yes ───▶ step2a (verification_timeline)      prompts/verification_timeline.txt
        └──▶ step2b (evidence_status,           prompts/evidence.txt
                     evidence_quality)
                          │
                          ▼
                merge → merged.json
```

## 本資料夾中的檔案

| 檔案 | 角色 |
|---|---|
| `sync_pipeline.py` | 同步（非 Batch）的完整串接執行器。完整一輪 1000 筆紀錄可在數分鐘內完成（約 40 秒 + 重試，每輪約 $1）。 |
| `context_engine.py` | 提示載入器 + 聊天訊息組裝（`build_messages`）。讀取 `prompts/` 中的 `.txt` 檔案。 |
| `prompts/` | 所有系統提示（11 個 `.txt` 檔案）。 |
| `README.md` | 本檔案。 |

### prompts/ 內容

| 檔案 | 使用者 | 用途 |
|---|---|---|
| `promise_status.txt` | step1 | 閘門：承諾 Yes/No（槓桿最高的階段）。 |
| `verification_timeline.txt` | step2a | 5 類別時間軸（already / within_2_years / between_2_and_5_years / longer_than_5_years / N/A）。 |
| `verification_timeline_4class.txt` | step2a（tl4 變體） | 4 類別時間軸（捨去 N/A），即 #5o 年份框架變體。 |
| `evidence.txt` | step2b | 聯合的 evidence_status + evidence_quality。 |
| `evidence_eqv2.txt`、`evidence_eqv3.txt` | step2b 覆寫 | 替代的 evidence_quality 提示修訂版。 |
| `evidence_status_only.txt`、`evidence_status_deliberative.txt` | es 葉節點 | 獨立的 evidence_status 提示。 |
| `evidence_quality_only.txt` | eq 葉節點 | 獨立的 evidence_quality 提示。 |
| `promise_signal_s5.txt`、`promise_signal_s6.txt` | gate 訊號 S5/S6 | 兩個基於檔案的承諾訊號（辯論法 S5；引用後查證 S6）。 |

> **標籤注記：** 提示使用 `longer_than_5_years`；官方標準答案 / 提交用的 CSV 使用
> `more_than_5_years`。同一類別——在 `../integration/eval.py` 中正規化，並在提交時由
> `../integration/make_submission.py` 重新命名。

## 5 訊號閘門（A2 / A3 / A4 / S5 / S6）

承諾閘門是單一槓桿最高的階段：一個承諾偽陽性會讓時間軸 / es / eq 同時全部出錯。除了
`step1` 的直接呼叫之外，閘門融合**五個雙向承諾訊號**——每個訊號各自獨立地詢問「這段文字是否
*純屬描述*（亦即*不是*承諾）？」，閘門則彙整有多少個訊號這麼判定：

- **S5**（`prompts/promise_signal_s5.txt`）——辯論法：論證「是承諾」與「是描述」兩方立場，
  再回傳裁決。
- **S6**（`prompts/promise_signal_s6.txt`）——引用後查證：逐字引用最強的承諾片段，再查證它
  是否確實表達意圖（而非過往紀錄／客觀描述／第三方主體）。
- **A2 / A3 / A4**——另外三個內嵌的錨點提示（輔助分型 / 條件分型 / 反思變體）。這些在
  整合端的編排腳本中以內嵌方式定義（例如工作倉庫中的 `scripts/nano_test_submission.py`），
  而非作為獨立的 `.txt` 檔案。此處只隨附兩個基於檔案的訊號（S5/S6），因為 A2/A3/A4 與整合
  膠合層放在一起。

這個 5 訊號閘門收割了約 29 個閘門偽陽性，在 val 上約值 +0.010 加權分。在最終的 #5o 堆疊中，
*實際部署*的閘門決策是編碼器閘門集成（見 `../encoder/`）；LLM 訊號則是與編碼器閘門融合的、
受推理約束的互補成分。

## 如何執行串接管線

### 1. 環境

```bash
pip install openai python-dotenv      # see ../requirements_agent.txt when present
```

Python 3.10+（`context_engine.py` 中使用了 `str | None` 語法）。

### 2. `.env` 金鑰需求

此管線會呼叫 OpenAI API。請建立一個 `.env` 檔案（放在你執行所在的目錄，或套件根目錄），
內含你的金鑰——**切勿提交（commit）它**：

```dotenv
OPENAI_API_KEY=sk-...your-key-here...
```

`sync_pipeline.py` 在 import 時會呼叫 `load_dotenv()`，所以金鑰會自動被讀取。本套件中未
綁附任何金鑰。

### 3. 執行

```bash
# full validation set, default model
python sync_pipeline.py --model gpt-5.4-mini --data vpesg4k_val_1000.json

# quick smoke test on 200 records, more workers
python sync_pipeline.py --model gpt-5.4-nano --sample 200 --workers 24

# reference o4-mini run, custom output tag
python sync_pipeline.py --model o4-mini --tag o4mini_ref

# iterate only step2b (reuse step1+step2a from a prior run dir)
python sync_pipeline.py --model gpt-5.4-mini \
    --baseline-from results/sync/prev_run \
    --prompt-step2b evidence_eqv3.txt
```

主要旗標：`--model`（必填）、`--data`、`--sample`（0 = 全部）、`--workers`（預設 24）、
`--temperature`、`--reasoning-effort {none,low,medium,high}`、`--tag`（輸出目錄）、
`--prompt-step2b`（覆寫 step2b 提示）、`--baseline-from`（重用 step1/step2a，只重跑 step2b）。

輸出會放到 `results/sync/<tag>/`：`step1.json`、`step2a.json`、`step2b.json`，以及合併後的
`merged.json`。若輸入資料帶有標準答案標籤，最後會印出一份加權 macro-F1 報告。

### 模型注記

`o4-mini` 已被 OpenAI 棄用；官方後繼者是 `gpt-5.4-mini`（成本相同，更強——切換時請重新校準
提示，因為為某個模型調校的提示在另一個模型上可能崩潰）。`gpt-5.4-nano` 是便宜的開發／輔助
模型（支援 temperature、logprobs，以及 `reasoning_effort`）。

## 匯入路徑注記（這是一份複本）

在工作倉庫中，`sync_pipeline.py` 匯入 `from src.context_engine import build_messages` 與
`from src.eval import evaluate, print_results`，透過 `sys.path` 上的 `ROOT = parent.parent`
解析。在這份釋出版佈局中，`context_engine.py` 與 `sync_pipeline.py` 一起位於 `agent/`，而
`eval.py` 位於 `../integration/`。若要在本套件內執行，請擇一：

- 在重現時保留原始的 `src/` 佈局，**或**
- 將兩個匯入改為 `from context_engine import build_messages`，並將 `../integration` 加入
  `sys.path` 以供 `eval` 使用（僅在你要在此處執行計分時才需要；無論如何合併後的 JSON 都會
  被產生）。

隨附的複本與工作倉庫的原始碼逐位元組相同，因此重現結果會完全吻合。
