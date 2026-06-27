# -*- coding: utf-8 -*-
"""Reproduce the Route-2 (Classifier) ablation on the official validation set
(report Table 3), straight from the shipped out-of-fold (OOF) probabilities.

Deterministic, no GPU, no API. For each cumulative configuration it builds the
4-field predictions from OOF probs (gate / es / eq / timeline discriminators),
applies the structural N/A rules, and scores weighted macro-F1 against the val GT.

Usage:  python integration/evaluate_val.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OOF = ROOT / "probs" / "oof"
MODS = ["macbert-large", "roberta-wwm-ext-large", "lert-large"]
TL4 = ["already", "within_2_years", "between_2_and_5_years", "more_than_5_years"]

VAL = json.load(open(ROOT / "datasets" / "vpesg4k_val_1000.json", encoding="utf-8-sig"))
VAL_REC = [(r["id"], str(r["id"])) for r in VAL]   # (original id, str key for OOF lookup)


def load(name):
    d = json.load(open(OOF / name, encoding="utf-8"))
    return {str(k): v for k, v in d.items()}


def mean_probs(files):
    ds = [load(f) for f in files]
    ids = set.intersection(*[set(d) for d in ds])
    out = {}
    for i in ids:
        labels = list(ds[0][i])
        out[i] = {k: float(np.mean([d[i][k] for d in ds])) for k in labels}
    return out


def amax(d):
    return max(d, key=d.get)


# --- discriminator probabilities (3-backbone means unless noted) ---
gate_base = mean_probs([f"oof_chinese-{m}_gate_s42.json" for m in MODS])
gate_ens = mean_probs(["oof_chinese-roberta-wwm-ext-large_gate_s42.json",
                       "oof_chinese-roberta-wwm-ext-large_gate_s42_ls01_fgm10.json",
                       "oof_chinese-roberta-wwm-ext-large_gate_s1_ls01_fgm10.json"])
es_p = mean_probs([f"oof_chinese-{m}_es_s42.json" for m in MODS])
eq3_p = mean_probs([f"oof_chinese-{m}_eq3_s42.json" for m in MODS])
tl5_p = load("oof_chinese-macbert-large_timeline_s42.json")           # 5-class
tl4_p = mean_probs([f"oof_chinese-{m}_timeline4_s42_ls00.json" for m in MODS])
jeq_p = mean_probs([f"oof_chinese-{m}_jointeq_s42.json" for m in MODS])


def clear_or_not(q):
    return "Clear" if q.get("Clear", 0) >= q.get("Not Clear", 0) else "Not Clear"


def build(gate, tl_mode, eq_mode):
    preds = []
    for orig_id, rid in VAL_REC:
        gp = gate.get(rid)
        promise = amax(gp) if gp else "No"
        rec = {"id": orig_id}
        if promise != "Yes":
            rec.update(promise_status="No", verification_timeline="N/A",
                       evidence_status="N/A", evidence_quality="N/A")
            preds.append(rec)
            continue
        # timeline (promise=Yes only)
        if tl_mode == "tl4":
            p = tl4_p.get(rid)
            tl = max(TL4, key=lambda k: p.get(k, 0)) if p else "between_2_and_5_years"
        else:
            p = tl5_p.get(rid)
            tl = amax(p) if p else "between_2_and_5_years"
        # evidence_status
        ep = es_p.get(rid)
        es = amax(ep) if ep else "No"
        # evidence_quality (only meaningful when es=Yes; structural N/A otherwise)
        if es == "Yes":
            if eq_mode == "jointeq":
                q = jeq_p.get(rid)
                eq = clear_or_not(q) if q else "Clear"
            else:
                q = eq3_p.get(rid)
                eq = clear_or_not(q) if q else "Clear"
        else:
            eq = "N/A"
        rec.update(promise_status="Yes", verification_timeline=tl,
                   evidence_status=es, evidence_quality=eq)
        preds.append(rec)
    return preds


CONFIGS = [
    ("base  (3-backbone gate/es/eq3, 5-class tl)", gate_base, "tl5", "eq3"),
    ("+ gate ensemble (3xRoBERTa: plain + 2 FGM)", gate_ens, "tl5", "eq3"),
    ("+ conditional tl4 (4-class, promise=Yes)", gate_ens, "tl4", "eq3"),
    ("+ jointeq  >>> CLASSIFIER BEST",            gate_ens, "tl4", "jointeq"),
]

print(f"\nRoute-2 Classifier ablation on the official validation set "
      f"({len(VAL_REC)} records), from OOF probabilities\n")
hdr = f"{'config':<46} {'prom':>6} {'tl':>6} {'es':>6} {'eq':>6} {'WEIGHTED':>9}"
print(hdr)
print("-" * len(hdr))
for name, gate, tl_mode, eq_mode in CONFIGS:
    preds = build(gate, tl_mode, eq_mode)
    r = evaluate(VAL, preds)
    f = lambda k: r[k]["macro_f1"]
    print(f"{name:<46} {f('promise_status'):>6.4f} {f('verification_timeline'):>6.4f} "
          f"{f('evidence_status'):>6.4f} {f('evidence_quality'):>6.4f} "
          f"{r['final_weighted_score']:>9.4f}")
print("\nReport Table 3 (reference): base 0.6140 -> +gate 0.6162 -> +tl4 0.6309 -> best 0.6302.")
print("This script reconstructs deterministically from the shipped OOF and lands within ~0.002;")
print("evidence_status uses the 3-backbone mean (the es6 second-seed OOF is not archived; its")
print("validation effect is ~0). The dominant lever is the conditional tl4 timeline, as reported.\n")
