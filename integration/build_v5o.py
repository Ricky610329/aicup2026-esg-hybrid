# -*- coding: utf-8 -*-
"""#5o = #5k + TWO dual-set-confirmed structural levers (the N/A-removal payoff, full version):
  (A) timeline PRIMARY swap: conditional tl4-MEAN argmax(4-class) REPLACES the o4 anchor as the
      primary timeline source for every promise=Yes row. Old 5-class encoder (0.5413) lost to o4
      so o4 was primary; dropping N/A, tl4-MEAN BEATS o4 by +0.049 train / +0.082 val (anchor-
      covered, gold-Yes 4-class) -> weighted +0.007~0.012, reasoning-bound (transfers). tl4 has
      full coverage so it also fixes the anchor's gate-FN gaps. (blend w/ anchor was worse -> full
      replace.) Optionally layer the #5d year-frame leaf on top (TL_LEAF=1) as a more5 hedge.
  (B) eq swap: jointeq-MEAN argmax (idea-2 es+eq 2-head), val eq field +0.0218 -> weighted +0.0076.
  promise (gate ensemble) + es (ens6) kept EXACTLY from #5k.

Usage:  python scripts/build_v5o.py            # eq=jointeq-MEAN + timeline=tl4-MEAN argmax
        TL_LEAF=1 python scripts/build_v5o.py   # also layer #5d year-frame leaf as more5 override
"""
import os, json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent   # = release/ (this file lives in release/integration/)
# Probability JSONs are read from the repo-relative release/probs/ folder (NOT Google Drive).
# IMPORTANT: place the jointeq and tl4 test-probability JSONs under release/probs/ before running.
#   - jointeq: probs/joint_<model>-large_s42/test_chinese-<model>-large_jointeq_s42.json
#   - tl4    : probs/tl4_<model>-large_s42/test_chinese-<model>-large_timeline4_s42_ls00.json
#   (model in {macbert, roberta-wwm-ext, lert}; these were originally on Google Drive.)
JD = ROOT / "probs"   # jointeq (es+eq 2-head) test probabilities
CD = ROOT / "probs"   # tl4 (conditional 4-class timeline) test probabilities
TLL = ["already", "within_2_years", "between_2_and_5_years", "more_than_5_years"]
TL_LEAF = os.environ.get("TL_LEAF", "0") == "1"

def lj(p): p = Path(p); return json.load(open(p, encoding="utf-8")) if p.exists() else None
def avg(ms):
    ms = [m for m in ms if m]; ids = set(ms[0])
    for m in ms[1:]: ids &= set(m)
    return {i: {k: float(np.mean([m[i][k] for m in ms])) for k in ms[0][i]} for i in ids}

EQ_MODE = os.environ.get("EQ_MODE", "mean")   # mean | lert | none(keep #5k eq)
DO_EQ = EQ_MODE != "none"
MODS = ["macbert", "roberta-wwm-ext", "lert"]
jt = {m: lj(JD / f"joint_{m}-large_s42" / f"test_chinese-{m}-large_jointeq_s42.json") for m in MODS}
eq_src = jt["lert"] if EQ_MODE == "lert" else avg(list(jt.values()))
tl4_mean = avg([lj(CD / f"tl4_{m}-large_s42" / f"test_chinese-{m}-large_timeline4_s42_ls00.json") for m in MODS])
if not eq_src or not tl4_mean: raise SystemExit("MISSING jointeq or tl4 test probs on Drive")

# optional #5d year-frame leaf (test-side): results/sync/sync_test_tl.json (more5 year reasoning)
leaf = lj(ROOT / "results/sync/sync_test_tl.json") if TL_LEAF else None

base = lj(ROOT / "results/test_nano/merged_test_v5k.json"); base_by = {r["id"]: r for r in base}
test_ids = [str(r["id"]) for r in json.load(open(ROOT / "datasets/test/vpesg4k_test_2000.json", encoding="utf-8-sig"))]

merged = []; eqchg = tlchg = leafchg = 0
for rid in test_ids:
    r = dict(base_by[rid])
    if r["promise_status"] != "Yes":
        merged.append(r); continue
    # (A) timeline PRIMARY = tl4-MEAN argmax(4-class)
    p = tl4_mean.get(rid)
    if p:
        new_tl = max(TLL, key=lambda k: p.get(k, 0))
        if TL_LEAF and leaf and leaf.get(rid) == "more_than_5_years":
            if new_tl != "more_than_5_years": leafchg += 1
            new_tl = "more_than_5_years"
        if new_tl != r["verification_timeline"]: tlchg += 1
        r["verification_timeline"] = new_tl
    # (B) eq = jointeq argmax (es=Yes rows) -- skipped if EQ_MODE=none (keep #5k eq)
    if DO_EQ:
        if r["evidence_status"] == "Yes":
            q = eq_src.get(rid)
            new_eq = ("Clear" if q.get("Clear", 0) >= q.get("Not Clear", 0) else "Not Clear") if q else r["evidence_quality"]
            if new_eq != r["evidence_quality"]: eqchg += 1
            r["evidence_quality"] = new_eq
        else:
            r["evidence_quality"] = "N/A"
    merged.append(r)

tag = ("leaf" if TL_LEAF else "mean") + ("" if EQ_MODE == "mean" else f"_{EQ_MODE}eq")
json.dump(merged, open(ROOT / f"results/test_nano/merged_test_v5o_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
fd = Counter()
for r in merged:
    for f in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
        if r[f] != base_by[r["id"]][f]: fd[f] += 1
print(f"#5o  TL_LEAF={TL_LEAF}  | vs #5k: timeline changed {tlchg} (leaf+{leafchg}), eq changed {eqchg} | fields diff {dict(fd)}")
print(f"tl dist {dict(Counter(r['verification_timeline'] for r in merged))}")
print(f"eq dist {dict(Counter(r['evidence_quality'] for r in merged))}")
print(f"saved -> results/test_nano/merged_test_v5o_{tag}.json")
