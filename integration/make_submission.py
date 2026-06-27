"""
Build the official submission CSV from merged pipeline output.

What it does (all automatic — complies with the no-manual-correction rule):
  1. Label rename: internal `longer_than_5_years` -> official `more_than_5_years`
     (the sample_submission_format.csv and the official val GT use the new name).
  2. Structural consistency enforcement. These hold with ZERO violations across
     all 2000 labeled GT records (train + val), so a prediction violating them
     is guaranteed wrong:
       promise=No            -> timeline / ev_status / ev_quality all N/A
       promise=Yes           -> timeline != N/A   (fill: between_2_and_5_years,
                                                   the official no-explicit-year default)
       promise=Yes           -> ev_status != N/A  (fill: Yes, the majority class)
       ev_status=Yes         -> ev_quality != N/A (fill: Clear, the majority class)
       ev_status in {No,N/A} -> ev_quality = N/A  (forced)
  3. Validation: id set must exactly match the test data; every label must be in
     the official vocabulary; row count must be len(data) + 1 header.
  4. Output format matches sample_submission_format.csv exactly: header
     `id,promise_status,verification_timeline,evidence_status,evidence_quality`,
     UTF-8 without BOM, LF line endings, no quoting, rows in test-file id order.

Usage:
  python scripts/make_submission.py \
      --data datasets/test/vpesg4k_test_2000.json \
      --pred results/test/merged_test.json \
      --out  results/test/submission.csv
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

OFFICIAL_HEADER = "id,promise_status,verification_timeline,evidence_status,evidence_quality"

# Internal -> official label names.
LABEL_RENAME = {"longer_than_5_years": "more_than_5_years"}

VOCAB = {
    "promise_status": {"Yes", "No"},
    "verification_timeline": {"already", "within_2_years", "between_2_and_5_years",
                              "more_than_5_years", "N/A"},
    "evidence_status": {"Yes", "No", "N/A"},
    "evidence_quality": {"Clear", "Not Clear", "Misleading", "N/A"},
}
FIELDS = list(VOCAB.keys())

# Consistency-fill defaults (validated on val: net-positive, see commit history).
FILL_TIMELINE = "between_2_and_5_years"
FILL_EV_STATUS = "Yes"
FILL_EV_QUALITY = "Clear"


def enforce_consistency(row: dict, touched: Counter) -> dict:
    r = dict(row)
    if r["promise_status"] == "No":
        for f in ("verification_timeline", "evidence_status", "evidence_quality"):
            if r[f] != "N/A":
                r[f] = "N/A"
                touched[f"No->{f}=N/A"] += 1
    else:
        if r["verification_timeline"] == "N/A":
            r["verification_timeline"] = FILL_TIMELINE
            touched["Yes: timeline N/A->fill"] += 1
        if r["evidence_status"] == "N/A":
            r["evidence_status"] = FILL_EV_STATUS
            touched["Yes: ev_status N/A->fill"] += 1
        if r["evidence_status"] == "Yes" and r["evidence_quality"] == "N/A":
            r["evidence_quality"] = FILL_EV_QUALITY
            touched["esYes: quality N/A->fill"] += 1
        if r["evidence_status"] == "No" and r["evidence_quality"] != "N/A":
            r["evidence_quality"] = "N/A"
            touched["esNo: quality->N/A"] += 1
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="test data JSON (defines the id set/order)")
    ap.add_argument("--pred", required=True, help="merged predictions JSON")
    ap.add_argument("--out", required=True, help="submission CSV path")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    with open(args.pred, "r", encoding="utf-8-sig") as f:
        preds = json.load(f)

    data_ids = [str(d["id"]) for d in data]
    pred_by_id = {str(p["id"]): p for p in preds}

    # --- id completeness: fail loudly, never silently fill -------------------
    missing = [i for i in data_ids if i not in pred_by_id]
    extra = sorted(set(pred_by_id) - set(data_ids))
    if missing:
        print(f"FATAL: {len(missing)} test ids have no prediction: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
        print("Re-run the failed ids (--only-ids + --prev-output), then retry.")
        sys.exit(1)
    if extra:
        print(f"NOTE: {len(extra)} prediction ids not in test data (ignored): {extra[:10]}")

    # --- rename + consistency + vocabulary -----------------------------------
    touched = Counter()
    bad_labels = []
    rows = []
    for rid in data_ids:
        p = pred_by_id[rid]
        row = {"id": rid}
        for f in FIELDS:
            v = p.get(f, "N/A")
            row[f] = LABEL_RENAME.get(v, v)
        row = enforce_consistency(row, touched)
        for f in FIELDS:
            if row[f] not in VOCAB[f]:
                bad_labels.append((rid, f, row[f]))
        rows.append(row)

    if bad_labels:
        print(f"FATAL: {len(bad_labels)} out-of-vocabulary labels: {bad_labels[:10]}")
        sys.exit(1)

    # --- write: UTF-8 no BOM, LF, no quoting (matches the official sample) ---
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [OFFICIAL_HEADER]
    lines += [",".join([r["id"]] + [r[f] for f in FIELDS]) for r in rows]
    out_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    # --- self-check on the written file --------------------------------------
    raw = out_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "BOM leaked into output"
    assert b"\r" not in raw, "CRLF leaked into output"
    written = raw.decode("utf-8").rstrip("\n").split("\n")
    assert written[0] == OFFICIAL_HEADER, "header mismatch"
    assert len(written) == len(data_ids) + 1, f"row count {len(written)-1} != {len(data_ids)}"
    assert all("," not in v for r in rows for v in r.values()), "comma inside a value"

    # --- report ----------------------------------------------------------------
    print(f"OK: {out_path}  ({len(rows)} rows + header, UTF-8 no BOM, LF)")
    if touched:
        print("Consistency fixes applied:")
        for k, v in touched.most_common():
            print(f"  {k}: {v}")
    else:
        print("Consistency fixes applied: none needed")
    print("\nLabel distributions:")
    for f in FIELDS:
        c = Counter(r[f] for r in rows)
        dist = ", ".join(f"{k}: {v}" for k, v in c.most_common())
        print(f"  {f}: {dist}")


if __name__ == "__main__":
    main()
