**English** | [繁體中文](README.zh-TW.md)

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
| `README.md` / `README.zh-TW.md` | This file (English / 繁體中文). |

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
