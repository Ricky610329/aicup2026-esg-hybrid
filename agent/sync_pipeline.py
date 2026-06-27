"""
Sync (non-batch) full-pipeline runner for fast iteration on labeled data.

Runs the same gated cascade as run.py (step1 -> step2a/2b on Yes -> merge)
but with synchronous parallel calls instead of the Batch API: a full val
round finishes in minutes, enabling many experiments per day.

Usage:
  python scripts/sync_pipeline.py --model gpt-5.4-nano
  python scripts/sync_pipeline.py --model gpt-5.4-nano --sample 200 --workers 24
  python scripts/sync_pipeline.py --model o4-mini --tag o4mini_ref
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
import os

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv()
from openai import OpenAI  # noqa: E402
from src.context_engine import build_messages  # noqa: E402
from src.eval import evaluate, print_results  # noqa: E402

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

STEPS = {
    "step1": {"prompt": "promise_status.txt", "fields": ["promise_status"]},
    "step2a": {"prompt": "verification_timeline.txt", "fields": ["verification_timeline"]},
    "step2b": {"prompt": "evidence.txt", "fields": ["evidence_status", "evidence_quality"]},
}


def call_step(model, step, data, temperature=None, reasoning_effort=None, max_retries=5,
              prompt_override=None):
    cfg = STEPS[step]
    msgs = build_messages(prompt_override or cfg["prompt"], data)
    kw = {}
    if temperature is not None:
        kw["temperature"] = temperature
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    for attempt in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=model, messages=msgs,
                response_format={"type": "json_object"}, **kw)
            d = json.loads(r.choices[0].message.content)
            return {f: d.get(f, "N/A") for f in cfg["fields"]} | {
                "confidence": d.get("confidence", "")}
        except Exception:
            if attempt == max_retries - 1:
                return None
            time.sleep(min(2 ** attempt, 30))
    return None


def run_step(model, step, records, workers, temperature=None, reasoning_effort=None,
             prompt_override=None):
    """Returns {id(str): result dict or None}."""
    out = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut = {ex.submit(call_step, model, step, r["data"], temperature,
                         reasoning_effort, 5, prompt_override): str(r["id"])
               for r in records}
        for f in as_completed(fut):
            out[fut[f]] = f.result()
    fails = sum(1 for v in out.values() if v is None)
    print(f"  {step}: {len(records)} calls, {fails} fails, {time.time()-t0:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="vpesg4k_val_1000.json")
    ap.add_argument("--sample", type=int, default=0, help="0 = full set")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["none", "low", "medium", "high"])
    ap.add_argument("--tag", default=None, help="output dir tag (default: model name)")
    ap.add_argument("--prompt-step2b", default=None,
                    help="override prompt file for step2b (e.g. evidence_eqv2.txt)")
    ap.add_argument("--baseline-from", default=None,
                    help="reuse step1+step2a from this results dir; only re-run step2b "
                         "(fast single-field iteration)")
    args = ap.parse_args()

    records = json.load(open(args.data, encoding="utf-8-sig"))
    if args.sample:
        records = records[:args.sample]
    tag = args.tag or args.model.replace(".", "_")
    out_dir = ROOT / "results" / "sync" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"model={args.model} n={len(records)} temp={args.temperature} "
          f"effort={args.reasoning_effort} workers={args.workers} "
          f"p2b={args.prompt_step2b} base={args.baseline_from} -> {out_dir}")

    t0 = time.time()
    if args.baseline_from:
        # --- reuse step1 + step2a from a previous run; only step2b is live ---
        base = ROOT / args.baseline_from
        s1 = json.load(open(base / "step1.json", encoding="utf-8"))
        s2a = json.load(open(base / "step2a.json", encoding="utf-8"))
        yes_records = [r for r in records
                       if (s1.get(str(r["id"])) or {}).get("promise_status") == "Yes"]
        print(f"  gate (from baseline): {len(yes_records)} Yes")
        s2b = run_step(args.model, "step2b", yes_records, args.workers,
                       args.temperature, args.reasoning_effort,
                       prompt_override=args.prompt_step2b)
    else:
        # --- step1 on all ---
        s1 = run_step(args.model, "step1", records, args.workers,
                      args.temperature, args.reasoning_effort)
        yes_records = [r for r in records
                       if (s1.get(str(r["id"])) or {}).get("promise_status") == "Yes"]
        n_yes = len(yes_records)
        print(f"  gate: {n_yes} Yes / {len(records) - n_yes} No-or-fail")

        # --- step2a/2b on Yes only, both in parallel pools sequentially ---
        s2a = run_step(args.model, "step2a", yes_records, args.workers,
                       args.temperature, args.reasoning_effort)
        s2b = run_step(args.model, "step2b", yes_records, args.workers,
                       args.temperature, args.reasoning_effort,
                       prompt_override=args.prompt_step2b)

    # --- merge (same semantics as pipeline.merge_results) ---
    merged = []
    for r in records:
        rid = str(r["id"])
        status = (s1.get(rid) or {}).get("promise_status", "No")
        if status == "Yes":
            a = s2a.get(rid) or {}
            b = s2b.get(rid) or {}
            merged.append({
                "id": r["id"],
                "promise_status": "Yes",
                "verification_timeline": a.get("verification_timeline", "N/A"),
                "evidence_status": b.get("evidence_status", "N/A"),
                "evidence_quality": b.get("evidence_quality", "N/A"),
            })
        else:
            merged.append({"id": r["id"], "promise_status": status,
                           "verification_timeline": "N/A",
                           "evidence_status": "N/A",
                           "evidence_quality": "N/A"})

    json.dump(merged, open(out_dir / "merged.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    for name, d in [("step1", s1), ("step2a", s2a), ("step2b", s2b)]:
        json.dump(d, open(out_dir / f"{name}.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print(f"  total {time.time()-t0:.0f}s | saved -> {out_dir}")

    # --- evaluate (skips gracefully if data has no GT) ---
    results = evaluate(records, merged)
    print_results(results, step_name=f"sync_{tag}")


if __name__ == "__main__":
    main()
