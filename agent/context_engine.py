from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(template_name: str) -> str:
    path = PROMPTS_DIR / template_name
    return path.read_text(encoding="utf-8").strip()


NEUTRAL_OPENING = "以下文字可能包含、也可能不包含企業承諾。"
NEUTRAL_NA_NOTE = {
    "step2a": "\n\n注意：若文字未表達任何承諾，verification_timeline 請輸出 \"N/A\"。",
    "step2b": "\n\n注意：若文字未表達任何承諾，evidence_status 與 evidence_quality 請皆輸出 \"N/A\"。",
}


def build_messages(template_name: str, data: str,
                   neutral: bool = False, step: str | None = None) -> list[dict]:
    system_prompt = load_prompt(template_name)
    if neutral:
        # Diagnostic mode: do NOT assert a promise exists, so step2 can act as an
        # independent second opinion on step1=No records. Swap the asserting opening
        # line for a neutral one and add an N/A escape hatch.
        system_prompt = system_prompt.replace(
            "以下文字已確認包含企業承諾，", NEUTRAL_OPENING)
        if step in NEUTRAL_NA_NOTE:
            system_prompt = system_prompt + NEUTRAL_NA_NOTE[step]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": data},
    ]


# Step name → which GT/error fields to show
STEP_FIELDS = {
    "step1": {
        "gt_fields": ["promise_status"],
        "error_keys": ["promise_status"],
    },
    "step2a": {
        "gt_fields": ["verification_timeline"],
        "error_keys": ["verification_timeline"],
    },
    "step2b": {
        "gt_fields": ["evidence_status", "evidence_quality"],
        "error_keys": ["evidence_status", "evidence_quality"],
    },
}


def _format_fewshot_example(record: dict, step: str) -> str:
    """Format one DB record as a few-shot example for a specific step."""
    config = STEP_FIELDS[step]
    text = record["text"]  # 前 300 字
    gt = record["gt_labels"]
    fields = record["fields"]

    # GT labels for this step
    gt_parts = [f"{f}: {gt[f]}" for f in config["gt_fields"]]
    gt_str = ", ".join(gt_parts)

    # Collect error explanations for all relevant fields
    error_lines = []
    for error_key in config["error_keys"]:
        field_info = fields.get(error_key, {})
        if not field_info.get("was_correct", True) and field_info.get("error_explanation"):
            v8_pred = field_info["v8_prediction"]
            error = field_info["error_explanation"]
            error_lines.append(f"模型可能將 {error_key} 判為 {v8_pred}。{error}")

    if error_lines:
        error_block = "\n".join(f"常見誤判：{line}" for line in error_lines)
        return (
            f"文字：「{text}」\n"
            f"正確答案：{gt_str}\n"
            f"{error_block}"
        )
    else:
        return (
            f"文字：「{text}」\n"
            f"正確答案：{gt_str}"
        )


def build_messages_with_fewshot(template_name: str, data: str, step: str,
                                 fewshot_records: list[dict]) -> list[dict]:
    """Build messages with dynamic few-shot examples.

    Args:
        template_name: prompt template file
        data: the ESG text to classify
        step: "step1", "step2a", or "step2b"
        fewshot_records: list of DB records from knowledge_base retrieval
    """
    system_prompt = load_prompt(template_name)

    if not fewshot_records:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": data},
        ]

    # Format few-shot examples
    examples = [_format_fewshot_example(r, step) for r in fewshot_records]
    fewshot_block = "\n\n---\n\n".join(examples)

    user_content = (
        f"以下是類似案例的判斷參考：\n\n"
        f"{fewshot_block}\n\n"
        f"---\n\n"
        f"請判斷以下文字：\n\n{data}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
