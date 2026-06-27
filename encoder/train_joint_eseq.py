# -*- coding: utf-8 -*-
"""Joint es+eq 2-head encoder (idea 2): shared backbone, es head (Yes/No on promise=Yes)
+ eq head (Clear/Not Clear on es=Yes), per-record masked losses, 5-fold OOF for both.
Motivation: es and eq both judge the EVIDENCE — a shared representation may help eq (the
0.35-weight, harder field) via es's evidence-detection signal (CLaC found promise+evidence
MTL helps). Same CLI/folds/output convention as train_encoder_v2; writes:
  out/oof_<model>_jointes_<tag>.json , oof_<model>_jointeq_<tag>.json   (+ test_ if --test-file)
es trained on promise=Yes & es in {Yes,No}; eq on es=Yes & eq in {Clear,Not Clear}."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from sklearn.metrics import f1_score

ES = ["Yes", "No"]; EQ = ["Clear", "Not Clear"]


class DS(Dataset):
    def __init__(s, recs, tok, ml): s.r, s.tok, s.ml = recs, tok, ml
    def __len__(s): return len(s.r)
    def __getitem__(s, i):
        r = s.r[i]
        enc = s.tok(r["text"], truncation=True, max_length=s.ml, padding="max_length", return_tensors="pt")
        it = {k: v.squeeze(0) for k, v in enc.items()}
        it["es"] = torch.tensor(r["_es"]); it["eq"] = torch.tensor(r["_eq"])   # -100 = masked
        return it


class Joint(nn.Module):
    def __init__(s, model_name):
        super().__init__()
        s.bb = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
        h = s.bb.config.hidden_size
        s.drop = nn.Dropout(0.1); s.es = nn.Linear(h, 2); s.eq = nn.Linear(h, 2)
    def forward(s, input_ids=None, attention_mask=None, **kw):
        cls = s.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        cls = s.drop(cls)
        return s.es(cls), s.eq(cls)


def train_fold(model_name, tr, args, w_es, w_eq):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = Joint(model_name).cuda()
    dl = DataLoader(DS(tr, tok, args.max_len), batch_size=args.bs, shuffle=True, num_workers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(steps * 0.1), steps)
    ce_es = nn.CrossEntropyLoss(weight=torch.tensor(w_es).float().cuda(), ignore_index=-100, label_smoothing=args.label_smoothing)
    ce_eq = nn.CrossEntropyLoss(weight=torch.tensor(w_eq).float().cuda(), ignore_index=-100, label_smoothing=args.label_smoothing)
    model.train()
    for ep in range(args.epochs):
        for b in dl:
            b = {k: v.cuda() for k, v in b.items()}
            es_y = b.pop("es"); eq_y = b.pop("eq")
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lo_es, lo_eq = model(**b)
                loss = ce_es(lo_es, es_y) + ce_eq(lo_eq, eq_y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model, tok


@torch.no_grad()
def predict(model, tok, recs, args):
    model.eval()
    dl = DataLoader(DS(recs, tok, args.max_len), batch_size=64, num_workers=2)
    pes, peq = [], []
    for b in dl:
        b.pop("es", None); b.pop("eq", None)
        b = {k: v.cuda() for k, v in b.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lo_es, lo_eq = model(**b)
        pes.append(torch.softmax(lo_es.float(), -1).cpu().numpy())
        peq.append(torch.softmax(lo_eq.float(), -1).cpu().numpy())
    return np.concatenate(pes), np.concatenate(peq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hfl/chinese-macbert-large")
    ap.add_argument("--data-dir", default="."); ap.add_argument("--test-file", default=None)
    ap.add_argument("--out-dir", default="out"); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=512); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    args = ap.parse_args(); torch.manual_seed(args.seed); np.random.seed(args.seed)
    dd = Path(args.data_dir); od = Path(args.out_dir); od.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model.split('/')[-1]}_s{args.seed}_ls{args.label_smoothing}".replace(".", "")

    recs = [json.loads(l) for l in open(dd / "encoder_multitask.jsonl", encoding="utf-8")]
    for r in recs:
        es = r.get("evidence_status") if r.get("promise_status") == "Yes" else None
        r["_es"] = ES.index(es) if es in ES else -100
        eq = r.get("eq_3class") if r.get("evidence_status") == "Yes" else None
        r["_eq"] = EQ.index(eq) if eq in EQ else -100
    n_es = sum(r["_es"] != -100 for r in recs); n_eq = sum(r["_eq"] != -100 for r in recs)
    print(f"joint es+eq | n_es={n_es} n_eq={n_eq}")
    from collections import Counter
    ces = Counter(r["_es"] for r in recs if r["_es"] != -100); ceq = Counter(r["_eq"] for r in recs if r["_eq"] != -100)
    w_es = [n_es / (2 * ces[i]) for i in range(2)]; w_eq = [n_eq / (2 * ceq[i]) for i in range(2)]

    combined = [json.loads(l) for l in open(dd / "combined_2000.jsonl", encoding="utf-8")]
    folds = json.load(open(dd / "folds_2000.json"))["folds"]
    id2fold = {}
    for fi, idxs in enumerate(folds):
        for idx in idxs: id2fold[combined[idx]["id"]] = fi

    test = None
    if args.test_file:
        test = [{"id": str(r["id"]), "text": r["data"], "_es": -100, "_eq": -100}
                for r in json.load(open(args.test_file, encoding="utf-8-sig"))]

    oof_es, oof_eq = {}, {}; tacc_es = tacc_eq = None
    for fi in range(5):
        tr = [r for r in recs if id2fold[r["id"]] != fi]
        ho = [r for r in recs if id2fold[r["id"]] == fi]
        model, tok = train_fold(args.model, tr, args, w_es, w_eq)
        pe, pq = predict(model, tok, ho, args)
        for r, a, b in zip(ho, pe, pq):
            if r["_es"] != -100: oof_es[r["id"]] = {l: float(x) for l, x in zip(ES, a)}
            if r["_eq"] != -100: oof_eq[r["id"]] = {l: float(x) for l, x in zip(EQ, b)}
        if test:
            te, tq = predict(model, tok, test, args)
            tacc_es = te if tacc_es is None else tacc_es + te
            tacc_eq = tq if tacc_eq is None else tacc_eq + tq
        del model; torch.cuda.empty_cache()
        print(f"  fold {fi} done")

    def macro(oof, recs, labs, key):
        yt = [labs[r[key]] for r in recs if r[key] != -100 and r["id"] in oof]
        yp = [max(oof[r["id"]], key=oof[r["id"]].get) for r in recs if r[key] != -100 and r["id"] in oof]
        return f1_score(yt, yp, labels=labs, average="macro", zero_division=0)
    print(f"OOF es macro={macro(oof_es, recs, ES, '_es'):.4f}  eq macro={macro(oof_eq, recs, EQ, '_eq'):.4f}")

    json.dump(oof_es, open(od / f"oof_{args.model.split('/')[-1]}_jointes_s{args.seed}.json", "w"), indent=1)
    json.dump(oof_eq, open(od / f"oof_{args.model.split('/')[-1]}_jointeq_s{args.seed}.json", "w"), indent=1)
    if test:
        tacc_es /= 5; tacc_eq /= 5
        json.dump({r["id"]: {l: float(x) for l, x in zip(ES, a)} for r, a in zip(test, tacc_es)},
                  open(od / f"test_{args.model.split('/')[-1]}_jointes_s{args.seed}.json", "w"), indent=1)
        json.dump({r["id"]: {l: float(x) for l, x in zip(EQ, b)} for r, b in zip(test, tacc_eq)},
                  open(od / f"test_{args.model.split('/')[-1]}_jointeq_s{args.seed}.json", "w"), indent=1)
    print(f"OOF overall macroF1={macro(oof_eq, recs, EQ, '_eq'):.4f}  saved -> {od}")   # progress-parse hook


if __name__ == "__main__":
    main()
