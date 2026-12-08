"""高速 SDPA + 长度分桶 5 折 HiMTL 编码器训练脚本（支持 BGE-large-en-v1.5 与 ModernBERT-large 1024 长窗口）。

支持 --save_embeddings：自动导出严格折外（OOF）与 5 折平均测试集 L2 归一化池化向量，
用于后续嵌套 5 折 CV 下的原型/嵌入纠偏（零泄漏）。
"""

import argparse
import contextlib
import gc
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, get_cosine_schedule_with_warmup

from common_gpu import (
    COARSE_LABELS,
    FINE_LABELS,
    RANDOM_SEED,
    TREE_M,
    LengthBucketBatchSampler,
    apply_bias_predict,
    build_text_pair,
    detect_amp_dtype,
    encode_head_tail_pair,
    evaluate_predictions,
    load_qevasion_splits,
    load_tokenizer_safe,
    resolve_model_name,
    save_json,
    search_oof_bias,
    seed_everything,
    softmax_np,
)


class PairDS(Dataset):
    def __init__(self, encs: List[Dict], y3=None, y9=None):
        self.encs, self.y3, self.y9 = encs, y3, y9

    def __len__(self):
        return len(self.encs)

    def __getitem__(self, i):
        d = {"input_ids": self.encs[i]["input_ids"], "attention_mask": self.encs[i]["attention_mask"]}
        if "token_type_ids" in self.encs[i]:
            d["token_type_ids"] = self.encs[i]["token_type_ids"]
        if self.y3 is not None:
            d["y3"] = int(self.y3[i])
        if self.y9 is not None:
            d["y9"] = int(self.y9[i])
        return d


class PadCollator:
    def __init__(self, pad_id: int, use_tt: bool):
        self.pad_id = pad_id
        self.use_tt = use_tt

    def __call__(self, batch: List[Dict]):
        ml = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        ids, mask, tt = [], [], []
        for x in batch:
            p = ml - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * p)
            mask.append(x["attention_mask"] + [0] * p)
            if self.use_tt and "token_type_ids" in x:
                tt.append(x["token_type_ids"] + [0] * p)
        out = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }
        if self.use_tt and len(tt) == len(batch):
            out["token_type_ids"] = torch.tensor(tt, dtype=torch.long)
        if "y3" in batch[0]:
            out["y3"] = torch.tensor([x["y3"] for x in batch], dtype=torch.long)
        if "y9" in batch[0]:
            out["y9"] = torch.tensor([x["y9"] for x in batch], dtype=torch.long)
        return out


class AttnPool(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(h, h // 2), nn.Tanh(), nn.Linear(h // 2, 1))

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sc = self.proj(hidden).squeeze(-1).masked_fill(mask == 0, -1e4)
        w = torch.softmax(sc.float(), dim=-1).to(hidden.dtype).unsqueeze(-1)
        return torch.sum(hidden * w, dim=1)


class FastHiMTLEncoder(nn.Module):
    def __init__(self, model_src: str, grad_ckpt: bool = False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_src)
        try:
            self.encoder = AutoModel.from_pretrained(model_src, config=self.config, attn_implementation="sdpa")
        except Exception:
            self.encoder = AutoModel.from_pretrained(model_src, config=self.config)
        if grad_ckpt and hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.encoder.gradient_checkpointing_enable()
        h = self.config.hidden_size
        self.attn_pool = AttnPool(h)
        self.norm = nn.LayerNorm(h * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.15, 0.2, 0.25, 0.3)])
        self.head3 = nn.Linear(h * 2, len(COARSE_LABELS))
        self.head9 = nn.Linear(h * 2, len(FINE_LABELS))

    def forward(self, input_ids, attention_mask, token_type_ids=None, return_emb: bool = False):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and getattr(self.config, "type_vocab_size", 0) > 1:
            kw["token_type_ids"] = token_type_ids
        hidden = self.encoder(**kw).last_hidden_state
        mf = attention_mask.unsqueeze(-1).float()
        mean_v = torch.sum(hidden.float() * mf, dim=1) / torch.clamp(mf.sum(dim=1), min=1e-6)
        attn_v = self.attn_pool(hidden, attention_mask).float()
        feat = self.norm(torch.cat([attn_v, mean_v], dim=-1))
        l3 = torch.stack([self.head3(d(feat)) for d in self.dropouts], dim=0).mean(dim=0)
        l9 = torch.stack([self.head9(d(feat)) for d in self.dropouts], dim=0).mean(dim=0)
        if return_emb:
            return l3, l9, F.normalize(mean_v, p=2, dim=-1)
        return l3, l9


def build_llrd(model: FastHiMTLEncoder, lr: float, llrd: float = 0.92, wd: float = 0.01):
    no_decay = ("bias", "LayerNorm", "layer_norm", "norm")
    nl = getattr(model.config, "num_hidden_layers", 24)
    groups, seen = [], set()

    def add(ps, glr, gwd):
        pl = [p for p in ps if p.requires_grad and id(p) not in seen]
        if pl:
            seen.update(id(p) for p in pl)
            groups.append({"params": pl, "lr": glr, "weight_decay": gwd})

    hd, hnd = [], []
    for mod in (model.attn_pool, model.norm, model.head3, model.head9):
        for n, p in mod.named_parameters():
            (hnd if any(k in n for k in no_decay) else hd).append(p)
    add(hd, lr * 5.0, wd)
    add(hnd, lr * 5.0, 0.0)

    for n, p in model.encoder.named_parameters():
        if not p.requires_grad:
            continue
        gwd = 0.0 if any(k in n for k in no_decay) else wd
        if "embeddings" in n:
            glr = lr * (llrd ** (nl + 1))
        else:
            m = re.search(r"\.layers?\.(\d+)\.", n)
            glr = lr * (llrd ** (nl - int(m.group(1)))) if m else lr
        add([p], glr, gwd)
    return torch.optim.AdamW(groups, eps=1e-6)


@torch.no_grad()
def predict_enc(model, loader, device, amp_dtype, need_emb=False):
    model.eval()
    l3s, l9s, embs = [], [], []
    for b in loader:
        inp = b["input_ids"].to(device, non_blocking=True)
        mask = b["attention_mask"].to(device, non_blocking=True)
        tt = b.get("token_type_ids")
        tt = tt.to(device, non_blocking=True) if tt is not None else None
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                res = model(inp, mask, tt, return_emb=need_emb)
        else:
            res = model(inp, mask, tt, return_emb=need_emb)
        l3s.append(res[0].float().cpu().numpy())
        l9s.append(res[1].float().cpu().numpy())
        if need_emb:
            embs.append(res[2].float().cpu().numpy())
    if need_emb:
        return np.vstack(l3s), np.vstack(l9s), np.vstack(embs).astype(np.float16)
    return np.vstack(l3s), np.vstack(l9s), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--llrd", type=float, default=0.92)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None)
    ap.add_argument("--local_dataset_dir", default=None)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--save_embeddings", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, amp_tag = detect_amp_dtype()
    out_dir = Path(args.output_dir)
    exp_dir = out_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    sf = exp_dir / "summary.json"
    if sf.exists() and not args.force:
        print(f"[SKIP] {args.exp_name} 已完成：{sf}")
        return

    model_src = resolve_model_name(args.model_name, args.local_model_root)
    train_df, test_df, folds = load_qevasion_splits(args.local_dataset_dir, ref_output_dir=str(out_dir))
    tok = load_tokenizer_safe(model_src)
    cfg = AutoConfig.from_pretrained(model_src)

    eff_len = args.max_length
    mtype = getattr(cfg, "model_type", "").lower()
    if mtype not in ("deberta-v2", "deberta", "modernbert"):
        max_pos = getattr(cfg, "max_position_embeddings", 512)
        cap = 512 if max_pos <= 514 else max_pos
        eff_len = min(eff_len, cap)
    print(f"=== [FAST ENCODER] {args.exp_name} | {model_src} | len={eff_len} | amp={amp_tag} ===")

    tr_encs = [encode_head_tail_pair(tok, *build_text_pair(r, True), max_length=eff_len) for _, r in train_df.iterrows()]
    te_encs = [encode_head_tail_pair(tok, *build_text_pair(r, True), max_length=eff_len) for _, r in test_df.iterrows()]
    use_tt = getattr(cfg, "type_vocab_size", 0) > 1 and mtype != "modernbert"
    coll = PadCollator(tok.pad_token_id or 0, use_tt)
    pin_mem = torch.cuda.is_available()
    te_loader = DataLoader(PairDS(te_encs), batch_size=args.eval_batch_size, shuffle=False, collate_fn=coll, num_workers=0, pin_memory=pin_mem)

    y3_all, y9_all = train_df["y3"].values, train_df["y9"].values
    y3_test, y9_maj = test_df["y3"].values, test_df["y9_majority"].values
    h_dim = cfg.hidden_size

    oof_l3 = np.zeros((len(train_df), 3), dtype=np.float32)
    oof_l9 = np.zeros((len(train_df), 9), dtype=np.float32)
    te_l3_f = np.zeros((5, len(test_df), 3), dtype=np.float32)
    te_l9_f = np.zeros((5, len(test_df), 9), dtype=np.float32)
    oof_emb = np.zeros((len(train_df), h_dim), dtype=np.float16) if args.save_embeddings else None
    te_emb_sum = np.zeros((len(test_df), h_dim), dtype=np.float32) if args.save_embeddings else None
    tree_m_t = torch.tensor(TREE_M, dtype=torch.float32, device=device)
    fold_logs = []

    for fold in range(5):
        fc = exp_dir / f"fold{fold}_preds.npz"
        va_i, tr_i = np.where(folds == fold)[0], np.where(folds != fold)[0]
        if fc.exists() and not args.force:
            d = np.load(fc)
            oof_l3[va_i], oof_l9[va_i] = d["val_l3"], d["val_l9"]
            te_l3_f[fold], te_l9_f[fold] = d["test_l3"], d["test_l9"]
            if args.save_embeddings and "val_emb" in d:
                oof_emb[va_i] = d["val_emb"]
                te_emb_sum += d["test_emb"].astype(np.float32)
            fold_logs.append({"fold": fold, "best_val_f1": round(float(d["best_val_f1"]), 4), "resumed": True})
            print(f"  [FOLD {fold}] 复用断点")
            continue

        t0 = time.time()
        seed_everything(args.seed + fold)
        sub_encs = [tr_encs[i] for i in tr_i]
        sampler = LengthBucketBatchSampler([len(e["input_ids"]) for e in sub_encs], args.batch_size, seed=args.seed + fold)
        tr_loader = DataLoader(PairDS(sub_encs, y3_all[tr_i], y9_all[tr_i]), batch_sampler=sampler, collate_fn=coll, num_workers=0, pin_memory=pin_mem)
        va_loader = DataLoader(PairDS([tr_encs[i] for i in va_i], y3_all[va_i], y9_all[va_i]), batch_size=args.eval_batch_size, shuffle=False, collate_fn=coll, num_workers=0, pin_memory=pin_mem)

        model = FastHiMTLEncoder(model_src, grad_ckpt=args.grad_ckpt).to(device)
        w3 = torch.tensor(((len(tr_i) / (3 * np.maximum(np.bincount(y3_all[tr_i], minlength=3), 1))) ** 0.5), dtype=torch.float32, device=device)
        w3 = w3 / w3.mean()
        w9 = torch.tensor(((len(tr_i) / (9 * np.maximum(np.bincount(y9_all[tr_i], minlength=9), 1))) ** 0.5), dtype=torch.float32, device=device)
        w9 = w9 / w9.mean()

        opt = build_llrd(model, args.lr, args.llrd)
        tot_steps = math.ceil(len(tr_loader) / args.grad_accum) * args.epochs
        sched = get_cosine_schedule_with_warmup(opt, int(tot_steps * 0.1), tot_steps)

        best_f1, best_ep, best_st = -1.0, 0, None
        best_vl3 = best_vl9 = best_vemb = None

        for ep in range(1, args.epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            ls, ns = 0.0, 0
            for step, b in enumerate(tr_loader, 1):
                inp = b["input_ids"].to(device, non_blocking=True)
                mask = b["attention_mask"].to(device, non_blocking=True)
                tt = b.get("token_type_ids")
                tt = tt.to(device, non_blocking=True) if tt is not None else None
                yb3, yb9 = b["y3"].to(device, non_blocking=True), b["y9"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext():
                    l3, l9 = model(inp, mask, tt)
                loss3 = F.cross_entropy(l3.float(), yb3, weight=w3, label_smoothing=0.05)
                loss9 = F.cross_entropy(l9.float(), yb9, weight=w9, label_smoothing=0.05)
                p3 = F.softmax(l3.float(), dim=-1).clamp(1e-6, 1.0)
                p9_3 = torch.matmul(F.softmax(l9.float(), dim=-1), tree_m_t).clamp(1e-6, 1.0)
                cons = 0.5 * (F.kl_div(p3.log(), p9_3.detach(), reduction="batchmean") + F.kl_div(p9_3.log(), p3.detach(), reduction="batchmean"))
                loss = loss3 + 0.5 * loss9 + 0.25 * cons
                if torch.isfinite(loss):
                    (loss / args.grad_accum).backward()
                    ls += float(loss.item())
                    ns += 1
                if step % args.grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            vl3, vl9, vemb = predict_enc(model, va_loader, device, amp_dtype, need_emb=args.save_embeddings)
            pc = 0.7 * softmax_np(vl3) + 0.3 * (softmax_np(vl9) @ TREE_M)
            vm = evaluate_predictions(y3_all[va_i], pc.argmax(axis=1))
            print(f"  [Fold {fold} | Ep {ep}/{args.epochs}] loss={ls/max(ns,1):.4f} | val Macro-F1={vm['macro_f1']:.4f} (CR={vm['Clear Reply_F1']:.4f}, CNR={vm['Clear Non-Reply_F1']:.4f})")
            if vm["macro_f1"] > best_f1:
                best_f1, best_ep = vm["macro_f1"], ep
                best_vl3, best_vl9, best_vemb = vl3.copy(), vl9.copy(), (vemb.copy() if vemb is not None else None)
                best_st = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        tl3, tl9, temb = predict_enc(model, te_loader, device, amp_dtype, need_emb=args.save_embeddings)
        oof_l3[va_i], oof_l9[va_i] = best_vl3, best_vl9
        te_l3_f[fold], te_l9_f[fold] = tl3, tl9
        save_kw = dict(val_idx=va_i, val_l3=best_vl3, val_l9=best_vl9, test_l3=tl3, test_l9=tl9, best_val_f1=best_f1, best_epoch=best_ep)
        if args.save_embeddings:
            oof_emb[va_i] = best_vemb
            te_emb_sum += temb.astype(np.float32)
            save_kw["val_emb"] = best_vemb
            save_kw["test_emb"] = temb
        np.savez_compressed(fc, **save_kw)
        dur = time.time() - t0
        fold_logs.append({"fold": fold, "best_epoch": best_ep, "best_val_f1": round(best_f1, 4), "sec": round(dur, 1)})
        print(f"  [FOLD {fold} DONE] best_ep={best_ep}, val_F1={best_f1:.4f}, {dur:.1f}s")
        del model, best_st, opt, sched
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_p3, oof_p9 = softmax_np(oof_l3), softmax_np(oof_l9)
    te_p3 = np.mean([softmax_np(te_l3_f[f]) for f in range(5)], axis=0)
    te_p9 = np.mean([softmax_np(te_l9_f[f]) for f in range(5)], axis=0)
    np.savez_compressed(exp_dir / "oof_and_test_probs.npz", oof_l3=oof_l3, oof_l9=oof_l9, oof_p3=oof_p3, oof_p9=oof_p9, test_p3=te_p3, test_p9=te_p9, folds=folds)
    if args.save_embeddings:
        te_emb = te_emb_sum / 5.0
        te_emb = te_emb / np.maximum(np.linalg.norm(te_emb, axis=1, keepdims=True), 1e-6)
        np.savez_compressed(exp_dir / "oof_and_test_embs.npz", oof_emb=oof_emb, test_emb=te_emb.astype(np.float16))

    b3, f3_oof = search_oof_bias(oof_p3, y3_all)
    oof_93, te_93 = oof_p9 @ TREE_M, te_p9 @ TREE_M
    ba, bcf = 0.7, -1.0
    for a in np.linspace(0.4, 1.0, 13):
        f = evaluate_predictions(y3_all, (a * oof_p3 + (1 - a) * oof_93).argmax(axis=1))["macro_f1"]
        if f > bcf:
            bcf, ba = f, float(a)
    oc, tc = ba * oof_p3 + (1 - ba) * oof_93, ba * te_p3 + (1 - ba) * te_93
    bc, fco = search_oof_bias(oc, y3_all)
    vmask = y9_maj >= 0
    summary = {
        "exp_name": args.exp_name, "model_name": args.model_name, "mode": "himtl", "family": "encoder",
        "max_length": eff_len, "amp": amp_tag, "folds": fold_logs,
        "fine9_oof_macro_f1": float(evaluate_predictions(y9_all, oof_p9.argmax(axis=1), labels=list(range(9)))["macro_f1"]),
        "fine9_test_majority_macro_f1": float(evaluate_predictions(y9_maj[vmask], te_p9[vmask].argmax(axis=1), labels=list(range(9)))["macro_f1"]),
        "results": {
            "head3_raw": {"oof_macro_f1": evaluate_predictions(y3_all, oof_p3.argmax(axis=1))["macro_f1"], "test": evaluate_predictions(y3_test, te_p3.argmax(axis=1))},
            "head3_oof_bias": {"oof_macro_f1": f3_oof, "bias": b3.tolist(), "test": evaluate_predictions(y3_test, apply_bias_predict(te_p3, b3))},
            "himtl_tree_fused_raw": {"alpha": round(ba, 3), "oof_macro_f1": bcf, "test": evaluate_predictions(y3_test, tc.argmax(axis=1))},
            "himtl_tree_fused_oof_bias": {"alpha": round(ba, 3), "oof_macro_f1": fco, "bias": bc.tolist(), "test": evaluate_predictions(y3_test, apply_bias_predict(tc, bc))},
        },
    }
    save_json(sf, summary)
    for k, v in summary["results"].items():
        t = v["test"]
        print(f"  {k:<28} | OOF={v['oof_macro_f1']:.4f} | TEST Macro-F1={t['macro_f1']:.4f} (CR={t['Clear Reply_F1']:.4f}, CNR={t['Clear Non-Reply_F1']:.4f})")


if __name__ == "__main__":
    main()
