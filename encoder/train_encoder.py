"""
Encoder fine-tune for the ESG promise-verification signals (Colab H100, self-contained).

Trains a Chinese encoder (default hfl/chinese-macbert-large) with a
classification head, 5-fold CV per the fixed folds_2000.json, and writes:
  out/oof_<tag>.json    {id: {label: prob}}  out-of-fold probs, all 2000
  out/test_<tag>.json   {id: {label: prob}}  mean of the 5 fold models on test
  out/cv_<tag>.txt      per-fold macro-F1 log

Tasks (label sources):
  gate      gate_discriminator.jsonl   Yes/No   (promise)   n=2000
  es        es_discriminator.jsonl     Yes/No   (evidence)  n=1627
  eq3       encoder_multitask.jsonl    Clear / Not Clear / NA  (eq_3class) n=1998
  timeline  encoder_multitask.jsonl    4 classes + N/A      n=2000

Usage (Colab):
  python train_encoder.py --task gate --data-dir DATA --test-file TEST.json --out-dir OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_cosine_schedule_with_warmup)
from sklearn.metrics import f1_score

TASKS = {
    "gate":     {"file": "gate_discriminator.jsonl", "field": "label",
                 "labels": ["Yes", "No"]},
    "es":       {"file": "es_discriminator.jsonl", "field": "label",
                 "labels": ["Yes", "No"]},
    "eq3":      {"file": "encoder_multitask.jsonl", "field": "eq_3class",
                 "labels": ["Clear", "Not Clear", "N/A"]},
    "timeline": {"file": "encoder_multitask.jsonl", "field": "verification_timeline",
                 "labels": ["already", "within_2_years", "between_2_and_5_years",
                            "more_than_5_years", "N/A"]},
}


class DS(Dataset):
    def __init__(self, recs, tok, label2id, max_len):
        self.recs, self.tok, self.l2i, self.max_len = recs, tok, label2id, max_len

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if r.get("_label") is not None:
            item["labels"] = torch.tensor(self.l2i[r["_label"]])
        return item


def train_fold(model_name, train_recs, labels, args, class_weights):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels),
        torch_dtype=torch.float32).cuda()  # mdeberta config says fp16; force fp32
    l2i = {l: i for i, l in enumerate(labels)}
    dl = DataLoader(DS(train_recs, tok, l2i, args.max_len), batch_size=args.bs,
                    shuffle=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(steps * 0.1), steps)
    w = torch.tensor(class_weights, dtype=torch.float32).cuda()
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    model.train()
    for ep in range(args.epochs):
        for batch in dl:
            batch = {k: v.cuda() for k, v in batch.items()}
            labels_t = batch.pop("labels")
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = loss_fn(out.logits, labels_t)
            loss.backward()
            opt.step()
            sched.step()
    return model, tok


@torch.no_grad()
def predict(model, tok, recs, labels, args):
    model.eval()
    l2i = {l: i for i, l in enumerate(labels)}
    dl = DataLoader(DS(recs, tok, l2i, args.max_len), batch_size=64, num_workers=2)
    probs = []
    for batch in dl:
        batch.pop("labels", None)
        batch = {k: v.cuda() for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**batch).logits
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--model", default="hfl/chinese-macbert-large")
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--test-file", default=None, help="official test JSON (optional)")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weight-cap", type=float, default=None,
                    help="cap class weights (e.g. 3.0) — fixes collapse on tiny "
                         "classes like within_2_years (timeline folds 2/4)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = TASKS[args.task]
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model.split('/')[-1]}_{args.task}_s{args.seed}"

    recs = [json.loads(l) for l in open(data_dir / cfg["file"], encoding="utf-8")]
    for r in recs:
        r["_label"] = r.get(cfg["field"])
    recs = [r for r in recs if r["_label"]]  # drop None (Misleading in eq3)
    labels = cfg["labels"]
    print(f"task={args.task} n={len(recs)} labels={labels}")

    # fold lookup by id (folds indexed over combined_2000 order)
    combined = [json.loads(l) for l in open(data_dir / "combined_2000.jsonl", encoding="utf-8")]
    folds = json.load(open(data_dir / "folds_2000.json"))["folds"]
    id2fold = {}
    for fi, idxs in enumerate(folds):
        for idx in idxs:
            id2fold[combined[idx]["id"]] = fi

    # class weights (inverse frequency, normalized)
    from collections import Counter
    cnt = Counter(r["_label"] for r in recs)
    weights = [len(recs) / (len(labels) * cnt[l]) for l in labels]
    if args.weight_cap:
        weights = [min(w, args.weight_cap) for w in weights]
    print("class counts:", dict(cnt), "| weights:", [round(w, 2) for w in weights])

    test_recs = None
    if args.test_file:
        test_recs = [{"id": str(r["id"]), "text": r["data"], "_label": None}
                     for r in json.load(open(args.test_file, encoding="utf-8-sig"))]

    oof = {}
    test_probs_acc = None
    log_lines = []
    for fi in range(5):
        tr = [r for r in recs if id2fold[r["id"]] != fi]
        ho = [r for r in recs if id2fold[r["id"]] == fi]
        model, tok = train_fold(args.model, tr, labels, args, weights)
        p = predict(model, tok, ho, labels, args)
        for r, pr in zip(ho, p):
            oof[r["id"]] = {l: float(x) for l, x in zip(labels, pr)}
        y_t = [r["_label"] for r in ho]
        y_p = [labels[i] for i in p.argmax(1)]
        f1 = f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0)
        line = f"fold {fi}: n_train={len(tr)} n_holdout={len(ho)} macroF1={f1:.4f}"
        print(line)
        log_lines.append(line)
        if test_recs:
            tp = predict(model, tok, test_recs, labels, args)
            test_probs_acc = tp if test_probs_acc is None else test_probs_acc + tp
        del model
        torch.cuda.empty_cache()

    # overall OOF score
    y_t = [r["_label"] for r in recs]
    y_p = [max(oof[r["id"]], key=oof[r["id"]].get) for r in recs]
    f1 = f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0)
    line = f"OOF overall macroF1={f1:.4f}"
    print(line)
    log_lines.append(line)

    json.dump(oof, open(out_dir / f"oof_{tag}.json", "w", encoding="utf-8"), indent=1)
    if test_recs:
        test_probs_acc /= 5
        test_out = {r["id"]: {l: float(x) for l, x in zip(labels, pr)}
                    for r, pr in zip(test_recs, test_probs_acc)}
        json.dump(test_out, open(out_dir / f"test_{tag}.json", "w", encoding="utf-8"), indent=1)
    open(out_dir / f"cv_{tag}.txt", "w").write("\n".join(log_lines))
    print(f"saved -> {out_dir}/oof_{tag}.json"
          + (f", test_{tag}.json" if test_recs else ""))


if __name__ == "__main__":
    main()
