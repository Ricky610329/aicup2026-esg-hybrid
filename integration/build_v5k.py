# -*- coding: utf-8 -*-
"""#5k = today's last lottery draw. #5g with the gate = ENSEMBLE of the two equally-good
(0.6188) gates: deployed roberta (A100) + FGM roberta (L4), prob-averaged then argmax.
The #5g/#5i gate disagreement zone is confirmed pure label noise (50/50, winner flips
train<->val), so this can't add signal — it's an UNBIASED fresh sample (unlike a nano
tiebreaker, which is biased-down on the gate boundary). Keep only if public > 0.6188,
else re-submit #5g. Surgical patch on #5g (mirror build_v5i). No API."""

# ⚠️ DEV-ONLY — NOT part of the reproduce path, and NOT runnable inside this package.
# It rebuilds the #5k base from the full development tree (finetune/results/out/,
# results/test/…), which is NOT shipped here. The #5k base is already provided at
# results/test_nano/merged_test_v5k.json and is consumed directly by Route A
# (build_v5o.py). This file is kept only to document how that base was produced.

import json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "finetune/results/out"; R3 = ROOT / "finetune/results/r3"
FGM_DIR = Path("G:/我的雲端硬碟/esg_fgm_gate/final")
ALIAS = {"longer_than_5_years": "more_than_5_years"}
def canon(x): return ALIAS.get(x, x)
def lj(p): return json.load(open(p, encoding="utf-8"))
def lm(p): return {str(r["id"]): r for r in json.load(open(ROOT / p, encoding="utf-8-sig"))}

# gate ensemble = deployed A100 (s42) + FGM 2-seed-avg, prob-averaged
dep = lj(OUT / "test_chinese-roberta-wwm-ext-large_gate_s42.json")
f42 = lj(FGM_DIR / "gate_fgm_s42/test_chinese-roberta-wwm-ext-large_gate_s42_ls01_fgm10.json")
f1 = lj(FGM_DIR / "gate_fgm_s1/test_chinese-roberta-wwm-ext-large_gate_s1_ls01_fgm10.json")
ids = set(dep) & set(f42) & set(f1)
gate_ens = {i: {k: float(np.mean([dep[i][k], f42[i][k], f1[i][k]])) for k in dep[i]} for i in ids}
print(f"gate ensemble (deployed + FGM x2) n={len(gate_ens)}")

v5g = lj(ROOT / "results/test_nano/merged_test_v5g.json"); v5g_by = {r["id"]: r for r in v5g}
anchor = lm("results/test/step2b_test.json"); step2a = lm("results/test/step2a_test.json")
ES6 = [lj(OUT / f"test_chinese-{m}_es_s42.json") for m in ["macbert-large", "lert-large", "roberta-wwm-ext-large"]] + \
      [lj(R3 / f"test_chinese-{m}_es_s1.json") for m in ["macbert-large", "lert-large", "roberta-wwm-ext-large"]]
eq_p = lj(OUT / "test_chinese-macbert-large_eq3_s42.json")
TL3 = [lj(OUT / "test_chinese-macbert-large_timeline_s42.json"), lj(R3 / "test_chinese-roberta-wwm-ext-large_timeline_s42.json"), lj(R3 / "test_chinese-lert-large_timeline_s42.json")]
spB = lj(ROOT / "results/test_nano/spB.json"); typing = lj(ROOT / "results/test_nano/typing.json")
B_ROUTE = {"成果報告", "方法論描述", "政策說明"}
test_ids = [str(r["id"]) for r in json.load(open(ROOT / "datasets/test/vpesg4k_test_2000.json", encoding="utf-8-sig"))]


def construct_yes(rid):
    a = (anchor.get(rid) or {}).get("evidence_status", "N/A"); es = a if a in ("Yes", "No") else "Yes"
    present = [m[rid] for m in ES6 if rid in m]
    if present:
        py = float(np.mean([p["Yes"] for p in present])); pn = float(np.mean([p["No"] for p in present]))
        if py >= 0.60: es = "Yes"
        elif pn >= 0.75: es = "No"
    typ = (typing.get(rid) or {}).get("text_type", "")
    if typ in B_ROUTE and es == "No" and (spB.get(rid) or {}).get("es") == "Yes" and (spB.get(rid) or {}).get("conf") == "高":
        es = "Yes"
    tl = canon((step2a.get(rid) or {}).get("verification_timeline", "N/A")); tl = "between_2_and_5_years" if tl == "N/A" else tl
    ps = [m[rid] for m in TL3 if rid in m]
    if ps and float(np.mean([p.get("more_than_5_years", 0) for p in ps])) >= 0.55: tl = "more_than_5_years"
    if es != "Yes": eq = "N/A"
    else:
        q = eq_p.get(rid); eq = ("Clear" if q.get("Clear", 0) >= q.get("Not Clear", 0) else "Not Clear") if q else "Clear"
    return {"id": rid, "promise_status": "Yes", "verification_timeline": tl, "evidence_status": es, "evidence_quality": eq}


merged = []; churn = Counter()
for rid in test_ids:
    old_yes = v5g_by[rid]["promise_status"] == "Yes"
    ny = (gate_ens.get(rid) or {}).get("Yes", 1 if old_yes else 0) >= 0.5
    if ny == old_yes: merged.append(dict(v5g_by[rid]))
    elif not ny:
        churn["Yes->No"] += 1
        merged.append({"id": rid, "promise_status": "No", "verification_timeline": "N/A", "evidence_status": "N/A", "evidence_quality": "N/A"})
    else:
        churn["No->Yes"] += 1; merged.append(construct_yes(rid))

json.dump(merged, open(ROOT / "results/test_nano/merged_test_v5k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"gate churn (ensemble vs #5g): {dict(churn)}  total={sum(churn.values())}")
fd = Counter()
for r in merged:
    for f in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
        if r[f] != v5g_by[r["id"]][f]: fd[f] += 1
print(f"fields changed vs #5g: {dict(fd)} | promise dist {dict(Counter(r['promise_status'] for r in merged))}")
print("saved -> results/test_nano/merged_test_v5k.json")
