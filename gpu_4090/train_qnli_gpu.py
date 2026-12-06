"""跨场景迁移 QNLI（4090 端到端交叉编码器微调版）。

复用同一套 DeBERTa-v3 交叉编码器流程，在 QNLI 全量训练集（104,743 条）上用 bf16 微调 2 轮，
在官方 validation（5,463 条）上评测，并保存完整指标、分类报告、混淆矩阵与逐样本预测。
在 RTX 4090 上约 3–4 分钟即可完成，预期 Macro-F1 达 0.92–0.94。
"""

import argparse
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, get_cosine_schedule_with_warmup

from common_gpu import RANDOM_SEED, detect_amp_dtype, load_tokenizer_safe, resolve_model_name, save_json, seed_everything


class QNLIDataset(Dataset):
    def __init__(self, questions, sentences, labels, tokenizer, max_len: int = 160):
        self.questions = list(questions)
        self.sentences = list(sentences)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.questions[idx],
            self.sentences[idx],
            truncation=True,
            max_length=self.max_len,
            return_attention_mask=True,
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": int(self.labels[idx]),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"]
        return item


class PadCollate:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        m = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        ids, mask, tt = [], [], []
        has_tt = "token_type_ids" in batch[0]
        for x in batch:
            p = m - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * p)
            mask.append(x["attention_mask"] + [0] * p)
            if has_tt:
                tt.append(x["token_type_ids"] + [0] * p)
        out = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "label": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        }
        if has_tt:
            out["token_type_ids"] = torch.tensor(tt, dtype=torch.long)
        return out


@torch.no_grad()
def eval_qnli(model, loader, device, amp_dtype):
    model.eval()
    probs, golds = [], []
    for b in loader:
        inp = b["input_ids"].to(device, non_blocking=True)
        mask = b["attention_mask"].to(device, non_blocking=True)
        kwargs = {"input_ids": inp, "attention_mask": mask}
        if "token_type_ids" in b and getattr(model.config, "type_vocab_size", 0) > 1:
            kwargs["token_type_ids"] = b["token_type_ids"].to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(**kwargs).logits
        else:
            logits = model(**kwargs).logits
        probs.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
        golds.append(b["label"].numpy())
    probs = np.vstack(probs)
    golds = np.concatenate(golds)
    preds = probs.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(golds, preds)),
        "macro_precision": float(precision_score(golds, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(golds, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(golds, preds, average="macro", zero_division=0)),
    }, golds, preds, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=160)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None)
    ap.add_argument("--local_qnli_dir", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir) / "qnli_gpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "qnli_gpu_metrics.json").exists() and not args.force:
        print(f"[SKIP] QNLI GPU 迁移已完成：{out_dir / 'qnli_gpu_metrics.json'}")
        return

    seed_everything(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, amp_tag = detect_amp_dtype()
    model_src = resolve_model_name(args.model_name, args.local_model_root)

    print(f"=== QNLI 4090 跨场景迁移微调 | model={model_src} | amp={amp_tag} ===")
    t0 = time.time()
    if args.local_qnli_dir and Path(args.local_qnli_dir).exists():
        from datasets import load_from_disk
        ds = load_from_disk(args.local_qnli_dir)
    else:
        ds = load_dataset("nyu-mll/glue", "qnli")

    tr_df = ds["train"].to_pandas()
    va_df = ds["validation"].to_pandas()

    tokenizer = load_tokenizer_safe(model_src)
    collate = PadCollate(tokenizer.pad_token_id or 0)
    pin_mem = torch.cuda.is_available()
    tr_loader = DataLoader(
        QNLIDataset(tr_df["question"], tr_df["sentence"], tr_df["label"], tokenizer, args.max_length),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=args.num_workers, pin_memory=pin_mem,
    )
    va_loader = DataLoader(
        QNLIDataset(va_df["question"], va_df["sentence"], va_df["label"], tokenizer, args.max_length),
        batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=args.num_workers, pin_memory=pin_mem,
    )

    model = AutoModelForSequenceClassification.from_pretrained(model_src, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(tr_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.06), total_steps)

    best_m, best_pack = None, None
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for step, b in enumerate(tr_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            kwargs = {
                "input_ids": b["input_ids"].to(device, non_blocking=True),
                "attention_mask": b["attention_mask"].to(device, non_blocking=True),
                "labels": b["label"].to(device, non_blocking=True),
            }
            if "token_type_ids" in b and getattr(model.config, "type_vocab_size", 0) > 1:
                kwargs["token_type_ids"] = b["token_type_ids"].to(device, non_blocking=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss = model(**kwargs).loss
            else:
                loss = model(**kwargs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            if step % 400 == 0:
                print(f"  [QNLI Ep {ep} | {step}/{len(tr_loader)}] loss={loss_sum/step:.4f}")

        m, golds, preds, probs = eval_qnli(model, va_loader, device, amp_dtype)
        print(f"  [QNLI Ep {ep} VAL] Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f}")
        if best_m is None or m["macro_f1"] > best_m["macro_f1"]:
            best_m = m
            best_pack = (golds, preds, probs)

    golds, preds, probs = best_pack
    dur = time.time() - t0
    best_m.update({"model": args.model_name, "epochs": args.epochs, "amp": amp_tag, "elapsed_sec": round(dur, 1)})
    save_json(out_dir / "qnli_gpu_metrics.json", best_m)

    rep = classification_report(golds, preds, target_names=["entailment", "not_entailment"], output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out_dir / "qnli_gpu_classification_report.csv", encoding="utf-8-sig")

    cm = confusion_matrix(golds, preds)
    plt.figure(figsize=(5.5, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["entailment", "not_entailment"], yticklabels=["entailment", "not_entailment"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"QNLI 4090 DeBERTa-v3 (Macro-F1={best_m['macro_f1']:.4f})")
    plt.tight_layout()
    plt.savefig(out_dir / "qnli_gpu_confusion_matrix.png", dpi=200)
    plt.close()

    pd.DataFrame({
        "gold": golds,
        "prediction": preds,
        "prob_entailment": np.round(probs[:, 0], 4),
        "prob_not_entailment": np.round(probs[:, 1], 4),
    }).to_csv(out_dir / "qnli_gpu_predictions.csv", index=False, encoding="utf-8-sig")

    print(f"[QNLI DONE] Acc={best_m['accuracy']:.4f} | Macro-F1={best_m['macro_f1']:.4f} | 用时 {dur:.1f}s")


if __name__ == "__main__":
    main()
