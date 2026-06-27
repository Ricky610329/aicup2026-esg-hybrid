import json
from datetime import datetime
from pathlib import Path

from sklearn.metrics import f1_score, classification_report

EVAL_FIELDS = {
    "promise_status": ["Yes", "No"],
    "verification_timeline": ["already", "within_2_years", "between_2_and_5_years",
                              "longer_than_5_years", "N/A"],
    "evidence_status": ["Yes", "No", "N/A"],
    "evidence_quality": ["Clear", "Not Clear", "Misleading", "N/A"],
}

FIELD_WEIGHTS = {
    "promise_status": 0.2,
    "verification_timeline": 0.15,
    "evidence_status": 0.3,
    "evidence_quality": 0.35,
}

# Label aliases — the official validation set (id 11001+) renamed one timeline class.
# Train (id 10001-11000), the prompts, and the KB all use "longer_than_5_years";
# the official val GT uses "more_than_5_years". They are the same class, so we
# canonicalize before scoring — otherwise the >5yr bucket is silently zeroed and
# pollutes the adjacent classes, badly under-reporting verification_timeline.
LABEL_ALIASES = {
    "more_than_5_years": "longer_than_5_years",
}


def _canon(label):
    return LABEL_ALIASES.get(label, label)

LOGS_DIR = Path(__file__).resolve().parent.parent / "results" / "logs"


def evaluate(gt_data: list[dict], pred_data: list[dict],
             fields: list[str] | None = None) -> dict:
    """Evaluate predictions against ground truth.
    Args:
        fields: which fields to evaluate. None = all 4 fields.
    """
    pred_by_id = {p["id"]: p for p in pred_data}
    eval_fields = {k: v for k, v in EVAL_FIELDS.items() if k in (fields or EVAL_FIELDS)}

    # Unlabeled data (the official test set) carries no GT fields — skip scoring
    # so the pipeline steps still run end-to-end on it.
    gt_data = [item for item in gt_data if all(f in item for f in eval_fields)]
    if not gt_data:
        return {"skipped": True, "final_weighted_score": 0.0,
                "error_records": [], "total": 0, "error_count": 0}

    results = {}
    weighted_score = 0.0
    error_records = []

    for item in gt_data:
        pred = pred_by_id.get(item["id"])
        if not pred:
            continue
        wrong_fields = {}
        for field in eval_fields:
            if _canon(item[field]) != _canon(pred.get(field)):
                wrong_fields[field] = {"expected": item[field], "got": pred.get(field)}
        if wrong_fields:
            error_records.append({
                "id": item["id"],
                "data": item["data"][:150],
                "errors": wrong_fields,
            })

    for field, labels in eval_fields.items():
        gt_filtered = [item for item in gt_data if item["id"] in pred_by_id]
        y_true = [_canon(item[field]) for item in gt_filtered]
        y_pred = [_canon(pred_by_id[item["id"]][field]) for item in gt_filtered]

        macro_f1 = f1_score(y_true, y_pred, labels=labels,
                            average="macro", zero_division=0)
        micro_f1 = f1_score(y_true, y_pred, labels=labels,
                            average="micro", zero_division=0)

        weight = FIELD_WEIGHTS[field]
        weighted_score += macro_f1 * weight

        report = classification_report(y_true, y_pred, labels=labels,
                                       zero_division=0)

        results[field] = {
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "weight": weight,
            "report": report,
        }

    results["final_weighted_score"] = weighted_score
    results["error_records"] = error_records
    results["total"] = len([i for i in gt_data if i["id"] in pred_by_id])
    results["error_count"] = len(error_records)
    return results


def save_log(results: dict, step_name: str) -> str:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{step_name}_{timestamp}.json"

    eval_fields = {k: v for k, v in results.items()
                   if k in EVAL_FIELDS and isinstance(v, dict)}

    log_data = {
        "step": step_name,
        "timestamp": timestamp,
        "final_weighted_score": results.get("final_weighted_score"),
        "total": results.get("total"),
        "error_count": results.get("error_count"),
        "per_field_summary": {
            field: {
                "macro_f1": results[field]["macro_f1"],
                "weight": results[field]["weight"],
            }
            for field in eval_fields
        },
        "errors": results.get("error_records", []),
    }

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    return str(log_path)


def print_results(results: dict, step_name: str = "eval"):
    if results.get("skipped"):
        print(f"[{step_name}] No ground-truth labels in data — evaluation skipped.")
        return

    eval_fields = [k for k in EVAL_FIELDS if k in results and isinstance(results[k], dict)]

    print("=" * 60)
    print(f"Evaluation Results [{step_name}]")
    print("=" * 60)

    for field in eval_fields:
        r = results[field]
        print(f"\n--- {field} (weight: {r['weight']}) ---")
        print(r["report"])
        print(f"  Macro F1: {r['macro_f1']:.4f}")
        print(f"  Micro F1: {r['micro_f1']:.4f}")

    print(f"\n{'=' * 60}")
    print(f"Weighted Score: {results['final_weighted_score']:.5f}")
    print(f"Errors: {results['error_count']} / {results['total']}")
    print(f"{'=' * 60}")

    log_path = save_log(results, step_name)
    print(f"Log saved to: {log_path}")


def evaluate_from_files(gt_path: str, pred_path: str,
                        fields: list[str] | None = None,
                        step_name: str = "eval") -> dict:
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        pred_data = json.load(f)

    results = evaluate(gt_data, pred_data, fields=fields)
    print_results(results, step_name=step_name)
    return results
