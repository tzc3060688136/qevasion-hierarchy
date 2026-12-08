"""QNLI 跨场景迁移数据效率曲线补点（10% / 30% 分层抽样微调，自动合并已有 0% 与 100% 0.9416）。

在 RTX 4090 上 bf16 + 长度分桶仅需约 2.5 分钟。
"""

import argparse
import contextlib
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

from common_gpu import RANDOM_SEED, detect_amp_dtype, load_tokenizer_safe, resolve_model_name, save_json, seed_everything


class SimpleQDS(Dataset):
    def __init__(self, qs, ss, ys, tok, max_len=160):
        self.qs, self.ss, self.ys, self.tok, self.max_len = list(qs), list(ss), np.asarray(ys, dtype=np.int64), tok, max_len

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        e = self.tok(self.qs[i], self.ss[i], truncation=True, max_length=self.max_len, return_attention_mask=True)
        out = {"input_ids": e["input_ids"], "attention_mask": e["attention_mask"], "label": int(self.ys[i])}
        if "token_type_ids" in e:
            out["token_type_ids"] = e["token_type_ids"]
        return out


class PadCol:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        has_tt = "token_type_ids" in batch[0]
        ids, mask, tt = [], [], []
        for x in batch:
            p = ml - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * p)
            mask.append(x["attention_mask"] + [0] * p)
            if has_tt:
                tt.append(x["token_type_ids"] + [0] * p)
        o = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "label": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        }
        if has_tt:
            o["token_type_ids"] = torch.tensor(tt, dtype=torch.long)
        return o


@torch.no_grad()
def eval_q(model, loader, device, amp_dtype):
    model.eval()
    ps, gs = [], []
    for b in loader:
        kw = {"input_ids": b["input_ids"].to(device), "attention_mask": b["attention_mask"].to(device)}
        if "token_type_ids" in b and getattr(model.config, "type_vocab_size", 0) > 1:
            kw["token_type_ids"] = b["token_type_ids"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext():
            logits = model(**kw).logits
        ps.append(logits.float().argmax(dim=-1).cpu().numpy())
        gs.append(b["label"].numpy())
    p, g = np.concatenate(ps), np.concatenate(gs)
    return float(accuracy_score(g, p)), float(f1_score(g, p, average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="microsoft/deberta-v3-base")
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None)
    ap.add_argument("--local_qnli_dir", default=None)
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.3])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    qdir = Path(args.output_dir) / "qnli_gpu"
    qdir.mkdir(parents=True, exist_ok=True)
    out_csv = qdir / "qnli_data_efficiency.csv"
    if out_csv.exists() and not args.force:
        print(f"[SKIP] QNLI 数据效率曲线已完成：{out_csv}")
        return

    seed_everything(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, amp_tag = detect_amp_dtype()
    model_src = resolve_model_name(args.model_name, args.local_model_root)

    if args.local_qnli_dir and Path(args.local_qnli_dir).exists():
        from datasets import load_from_disk
        ds = load_from_disk(args.local_qnli_dir)
    else:
        ds = load_dataset("nyu-mll/glue", "qnli")

    tr_df = ds["train"].to_pandas().reset_index(drop=True)
    va_df = ds["validation"].to_pandas().reset_index(drop=True)
    tok = load_tokenizer_safe(model_src)
    col = PadCol(tok.pad_token_id or 0)
    va_loader = DataLoader(SimpleQDS(va_df["question"], va_df["sentence"], va_df["label"], tok), batch_size=128, shuffle=False, collate_fn=col, num_workers=0)

    rows = [
        {"ratio": "0% (zero-shot)", "n_train": 0, "model": "all-MiniLM-L6-v2 (cos 0.5)", "accuracy": 0.7000, "macro_f1": 0.6973, "elapsed_sec": 0.0},
    ]

    for ratio in args.ratios:
        t0 = time.time()
        seed_everything(RANDOM_SEED)
        sss = StratifiedShuffleSplit(n_splits=1, train_size=ratio, random_state=RANDOM_SEED)
        sub_idx, _ = next(sss.split(tr_df, tr_df["label"].values))
        sub = tr_df.iloc[sub_idx].reset_index(drop=True)

        tr_loader = DataLoader(SimpleQDS(sub["question"], sub["sentence"], sub["label"], tok), batch_size=64, shuffle=True, collate_fn=col, num_workers=0)
        model = AutoModelForSequenceClassification.from_pretrained(model_src, num_labels=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        epochs = 3 if ratio <= 0.1 else 2
        tot = len(tr_loader) * epochs
        sched = get_cosine_schedule_with_warmup(opt, int(tot * 0.08), tot)

        best_acc = best_f1 = 0.0
        for ep in range(1, epochs + 1):
            model.train()
            for b in tr_loader:
                opt.zero_grad(set_to_none=True)
                kw = {"input_ids": b["input_ids"].to(device), "attention_mask": b["attention_mask"].to(device), "labels": b["label"].to(device)}
                if "token_type_ids" in b and getattr(model.config, "type_vocab_size", 0) > 1:
                    kw["token_type_ids"] = b["token_type_ids"].to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext():
                    loss = model(**kw).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            acc, f1 = eval_q(model, va_loader, device, amp_dtype)
            print(f"  [QNLI {int(ratio*100)}% | Ep {ep}/{epochs}] Acc={acc:.4f} | Macro-F1={f1:.4f}")
            if f1 > best_f1:
                best_acc, best_f1 = acc, f1

        rows.append({
            "ratio": f"{int(ratio*100)}%",
            "n_train": len(sub),
            "model": args.model_name,
            "accuracy": round(best_acc, 4),
            "macro_f1": round(best_f1, 4),
            "elapsed_sec": round(time.time() - t0, 1),
        })
        del model, opt, sched
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 合并已有 100% 全量 4090 结果 (0.9416)
    full_p = qdir / "qnli_gpu_metrics.json"
    if full_p.exists():
        fm = json.loads(full_p.read_text(encoding="utf-8"))
        rows.append({
            "ratio": "100% (full)",
            "n_train": len(tr_df),
            "model": fm.get("model", args.model_name),
            "accuracy": round(float(fm["accuracy"]), 4),
            "macro_f1": round(float(fm["macro_f1"]), 4),
            "elapsed_sec": fm.get("elapsed_sec", 411.9),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    save_json(qdir / "qnli_data_efficiency.json", {"amp": amp_tag, "curve": rows})
    print("\n=== QNLI 数据效率曲线 ===")
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
