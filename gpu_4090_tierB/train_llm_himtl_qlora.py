"""Tier B 核武器：开源大语言模型（Qwen2.5-7B / 14B-Instruct）4-bit QLoRA + HiMTL 双头树一致性微调。

核心亮点：
1. 1024 token 长上下文 Head+Tail（完整覆盖 700 词以上多子问题记者会回答，消除截断丢线索）；
2. 4-bit NF4 双量化 + LoRA (r=16, alpha=32, 全线性层) + bf16 + SDPA + 长度分桶采样（提速 2x+）；
3. 保留与前 8 组小模型完全一致的 HiMTL 分层多任务结构：
   - 末位非 pad token 隐藏态 -> LayerNorm -> 5 路 Multi-Sample Dropout -> 粗 3 类头 + 细 9 类头；
   - 损失 = CE_3 + 0.5 * CE_9 + 0.25 * 双向树一致性 KL(p3, p9 @ M)；
4. 从第 1 轮起每 0.5 轮验证一次，精准截获小样本 QLoRA 最佳拐点，防过拟合；
5. 支持 --run_zeroshot 顺手跑出 7B 零样本单提示与 HiEPS 风格 3 提示集成基线对照；
6. 每折自动保存 fold{k}_preds.npz 断点，支持中断无损续跑与 OOM 自动微批拆半保护。
"""

import argparse
import contextlib
import gc
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from common_gpu import (
    COARSE_LABELS,
    FINE_LABELS,
    RANDOM_SEED,
    TREE_M,
    LengthBucketBatchSampler,
    apply_bias_predict,
    detect_amp_dtype,
    encode_llm_head_tail,
    evaluate_predictions,
    load_qevasion_splits,
    load_tokenizer_safe,
    resolve_model_name,
    save_json,
    search_oof_bias,
    seed_everything,
    softmax_np,
)


class LLMSeqDataset(Dataset):
    def __init__(self, seqs: List[List[int]], y3: Optional[np.ndarray] = None, y9: Optional[np.ndarray] = None):
        self.seqs = seqs
        self.y3 = y3
        self.y9 = y9

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> Dict:
        out = {"input_ids": self.seqs[idx]}
        if self.y3 is not None:
            out["y3"] = int(self.y3[idx])
        if self.y9 is not None:
            out["y9"] = int(self.y9[idx])
        return out


class RightPadCollator:
    """右填充 + 对齐到 8 倍数，同时记录每条样本真实末位 token 索引（用于 Causal LM 末位池化）。"""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        lens = [len(x["input_ids"]) for x in batch]
        max_len = ((max(lens) + 7) // 8) * 8
        ids, mask = [], []
        for x, ln in zip(batch, lens):
            p = max_len - ln
            ids.append(x["input_ids"] + [self.pad_token_id] * p)
            mask.append([1] * ln + [0] * p)
        out = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "last_pos": torch.tensor([ln - 1 for ln in lens], dtype=torch.long),
        }
        if "y3" in batch[0]:
            out["y3"] = torch.tensor([x["y3"] for x in batch], dtype=torch.long)
        if "y9" in batch[0]:
            out["y9"] = torch.tensor([x["y9"] for x in batch], dtype=torch.long)
        return out


class DualHiMTLHead(nn.Module):
    """在 float32 下执行的双头 HiMTL 分类器（LayerNorm + 5 路 Multi-Sample Dropout）。"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.15, 0.2, 0.25, 0.3)])
        self.head3 = nn.Linear(hidden_size, len(COARSE_LABELS))
        self.head9 = nn.Linear(hidden_size, len(FINE_LABELS))

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.norm(pooled.float())
        l3 = torch.stack([self.head3(d(feat)) for d in self.dropouts], dim=0).mean(dim=0)
        l9 = torch.stack([self.head9(d(feat)) for d in self.dropouts], dim=0).mean(dim=0)
        return l3, l9


def load_4bit_causal_lm(model_src: str, use_4bit: bool = True, grad_ckpt: bool = True):
    """加载 4-bit NF4（或 bf16）CausalLM，自动优先使用 PyTorch 原生 SDPA 加速。"""
    # 单卡固定映射到 cuda:0，防止多卡节点下 device_map='auto' 把骨干切分到不同卡导致与 head 跨卡报错
    kwargs = {"device_map": {"": 0} if torch.cuda.is_available() else None, "low_cpu_mem_usage": True}
    if kwargs["device_map"] is None:
        kwargs.pop("device_map")
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    try:
        lm = AutoModelForCausalLM.from_pretrained(model_src, attn_implementation="sdpa", **kwargs)
    except Exception as exc:
        print(f"[INFO] attn_implementation='sdpa' 不可用 ({exc})，回退默认注意力")
        lm = AutoModelForCausalLM.from_pretrained(model_src, **kwargs)

    if hasattr(lm.config, "use_cache"):
        lm.config.use_cache = False
    if grad_ckpt and hasattr(lm, "gradient_checkpointing_enable"):
        try:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            lm.gradient_checkpointing_enable()
    return lm


def extract_backbone(peft_or_lm):
    """安全取出 CausalLM 的基础 Transformer 骨干（跳过巨大的 152k 词表 lm_head，大幅省显存！）。"""
    m = peft_or_lm
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model"):
        return m.model
    if hasattr(m, "transformer"):
        return m.transformer
    return m


def compute_smooth_weights(y: np.ndarray, num_classes: int, power: float = 0.5) -> torch.Tensor:
    counts = np.maximum(np.bincount(y, minlength=num_classes).astype(np.float64), 1.0)
    w = (len(y) / (num_classes * counts)) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def compute_himtl_loss(
    l3: torch.Tensor,
    l9: torch.Tensor,
    y3: torch.Tensor,
    y9: torch.Tensor,
    w3: torch.Tensor,
    w9: torch.Tensor,
    tree_m: torch.Tensor,
    fine_weight: float = 0.5,
    cons_weight: float = 0.25,
) -> torch.Tensor:
    loss3 = F.cross_entropy(l3.float(), y3, weight=w3, label_smoothing=0.05)
    loss9 = F.cross_entropy(l9.float(), y9, weight=w9, label_smoothing=0.05)
    p3 = F.softmax(l3.float(), dim=-1).clamp(1e-6, 1.0)
    p9 = F.softmax(l9.float(), dim=-1)
    p9_3 = torch.matmul(p9, tree_m).clamp(1e-6, 1.0)
    loss_cons = 0.5 * (
        F.kl_div(p3.log(), p9_3.detach(), reduction="batchmean")
        + F.kl_div(p9_3.log(), p3.detach(), reduction="batchmean")
    )
    return loss3 + fine_weight * loss9 + cons_weight * loss_cons


@torch.no_grad()
def run_zeroshot_benchmark(
    model_src: str,
    tokenizer,
    test_df,
    out_dir: Path,
    max_length: int = 1024,
    eval_bs: int = 4,
    exp_tag: str = "qwen7b_zeroshot",
):
    """零样本单提示 + HiEPS 风格 3 提示集成对照（约 1–2 分钟，直接量化微调前后净增益）。"""
    zs_dir = out_dir / exp_tag
    if (zs_dir / "summary.json").exists():
        print(f"[SKIP] 零样本基线已完成：{zs_dir / 'summary.json'}")
        return
    zs_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    lm = load_4bit_causal_lm(model_src, use_4bit=True, grad_ckpt=False)
    lm.eval()
    device = next(lm.parameters()).device
    amp_dtype, amp_tag = detect_amp_dtype()

    # 获取 A / B / C 对应的 token id（兼顾带空格与不带空格）
    def cand_ids(letter: str) -> List[int]:
        out = []
        for s in (f" {letter}", letter):
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in out:
                out.append(ids[0])
        if not out:
            out.append(tokenizer.encode(letter, add_special_tokens=False)[-1])
        return out

    abc_ids = [cand_ids("A"), cand_ids("B"), cand_ids("C")]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    collate = RightPadCollator(pad_id)

    y3_test = test_df["y3"].values
    style_probs = {}
    results = {}
    for style in ("standard", "taxonomy", "pragmatic"):
        seqs = [encode_llm_head_tail(tokenizer, r, max_length=max_length, style=style) for _, r in test_df.iterrows()]
        loader = DataLoader(LLMSeqDataset(seqs), batch_size=eval_bs, shuffle=False, collate_fn=collate, num_workers=0)
        all_logits = []
        for b in loader:
            inp = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            lp = b["last_pos"].to(device)
            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()
            with amp_ctx:
                if hasattr(lm, "lm_head"):
                    # 仅对末位非 pad token 做 lm_head 投影，避免分配 [B, L, 152k] 巨大张量
                    h_last = extract_backbone(lm)(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state[
                        torch.arange(inp.size(0), device=device), lp
                    ]
                    last_logits = lm.lm_head(h_last).float()
                else:
                    logits = lm(input_ids=inp, attention_mask=mask).logits
                    last_logits = logits[torch.arange(inp.size(0), device=device), lp].float()
            cls_sc = torch.stack([torch.logsumexp(last_logits[:, cids], dim=-1) for cids in abc_ids], dim=-1)
            all_logits.append(cls_sc.cpu().numpy())
        l_arr = np.vstack(all_logits)
        p_arr = softmax_np(l_arr)
        style_probs[style] = p_arr
        m = evaluate_predictions(y3_test, p_arr.argmax(axis=1))
        results[f"zeroshot_{style}"] = m
        print(f"  [ZS {style:<10}] Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} (CR={m['Clear Reply_F1']:.4f}, CNR={m['Clear Non-Reply_F1']:.4f})")

    # 3 提示概率平均集成（呼应 HiEPS 多提示互补思想）
    p_ens = (style_probs["standard"] + style_probs["taxonomy"] + style_probs["pragmatic"]) / 3.0
    m_ens = evaluate_predictions(y3_test, p_ens.argmax(axis=1))
    results["zeroshot_3prompt_ensemble"] = m_ens
    print(f"  [ZS 3-prompt ] Acc={m_ens['accuracy']:.4f} | Macro-F1={m_ens['macro_f1']:.4f} (CR={m_ens['Clear Reply_F1']:.4f}, CNR={m_ens['Clear Non-Reply_F1']:.4f})")

    np.savez_compressed(zs_dir / "zeroshot_test_probs.npz", **style_probs, ens=p_ens)
    save_json(zs_dir / "summary.json", {
        "exp_name": exp_tag,
        "model_name": model_src,
        "mode": "zeroshot",
        "elapsed_sec": round(time.time() - t0, 1),
        "amp": amp_tag,
        "results": results,
    })
    del lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def predict_llm_loader(backbone, head: DualHiMTLHead, loader: DataLoader, device: torch.device, amp_dtype):
    backbone.eval()
    head.eval()
    all_l3, all_l9 = [], []
    for b in loader:
        inp = b["input_ids"].to(device, non_blocking=True)
        mask = b["attention_mask"].to(device, non_blocking=True)
        lp = b["last_pos"].to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = backbone(input_ids=inp, attention_mask=mask, use_cache=False)
                h = out.last_hidden_state[torch.arange(inp.size(0), device=device), lp]
        else:
            out = backbone(input_ids=inp, attention_mask=mask, use_cache=False)
            h = out.last_hidden_state[torch.arange(inp.size(0), device=device), lp]
        l3, l9 = head(h)
        all_l3.append(l3.cpu().numpy())
        all_l9.append(l9.cpu().numpy())
    return np.vstack(all_l3), np.vstack(all_l9)


def train_llm_5fold(args):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, amp_tag = detect_amp_dtype()
    out_dir = Path(args.output_dir)
    exp_dir = out_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_src = resolve_model_name(args.model_name, args.local_model_root)
    train_df, test_df, folds = load_qevasion_splits(args.local_dataset_dir, ref_output_dir=str(out_dir))
    tokenizer = load_tokenizer_safe(model_src)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if args.run_zeroshot:
        run_zeroshot_benchmark(
            model_src, tokenizer, test_df, out_dir,
            max_length=args.max_length, eval_bs=args.eval_batch_size,
            exp_tag=args.zeroshot_name,
        )
        if args.zeroshot_only:
            return

    summary_file = exp_dir / "summary.json"
    if summary_file.exists() and not args.force:
        print(f"[SKIP] {args.exp_name} 已完成：{summary_file}")
        return

    print("=" * 80)
    print(f"[LLM QLoRA HiMTL] {args.exp_name} | model={model_src} | max_len={args.max_length}")
    print(f"  amp={amp_tag} | bs={args.batch_size}x{args.grad_accum} | epochs={args.epochs} | lr={args.lr} | r={args.lora_r}")
    print("=" * 80)

    tr_seqs = [encode_llm_head_tail(tokenizer, r, max_length=args.max_length, style="standard") for _, r in train_df.iterrows()]
    te_seqs = [encode_llm_head_tail(tokenizer, r, max_length=args.max_length, style="standard") for _, r in test_df.iterrows()]
    tr_lens = [len(s) for s in tr_seqs]
    print(f"Token 长度分布: median={int(np.median(tr_lens))}, p90={int(np.percentile(tr_lens, 90))}, max={max(tr_lens)}")

    collate = RightPadCollator(tokenizer.pad_token_id)
    pin_mem = torch.cuda.is_available()
    test_loader = DataLoader(LLMSeqDataset(te_seqs), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=pin_mem)

    y3_all = train_df["y3"].values
    y9_all = train_df["y9"].values
    y3_test = test_df["y3"].values
    y9_test_maj = test_df["y9_majority"].values

    oof_l3 = np.zeros((len(train_df), 3), dtype=np.float32)
    oof_l9 = np.zeros((len(train_df), 9), dtype=np.float32)
    test_l3_folds = np.zeros((5, len(test_df), 3), dtype=np.float32)
    test_l9_folds = np.zeros((5, len(test_df), 9), dtype=np.float32)
    fold_logs = []
    tree_m_t = torch.tensor(TREE_M, dtype=torch.float32, device=device)

    for fold in range(5):
        fold_cache = exp_dir / f"fold{fold}_preds.npz"
        val_idx = np.where(folds == fold)[0]
        tr_idx = np.where(folds != fold)[0]

        if fold_cache.exists() and not args.force:
            d = np.load(fold_cache)
            oof_l3[val_idx] = d["val_l3"]
            oof_l9[val_idx] = d["val_l9"]
            test_l3_folds[fold] = d["test_l3"]
            test_l9_folds[fold] = d["test_l9"]
            fold_logs.append({
                "fold": fold,
                "best_val_f1": round(float(d["best_val_f1"]), 4) if "best_val_f1" in d else -1.0,
                "best_step": int(d["best_step"]) if "best_step" in d else -1,
                "resumed": True,
            })
            print(f"  [FOLD {fold}] 复用断点 {fold_cache.name}")
            continue

        t0 = time.time()
        seed_everything(args.seed + fold)

        tr_sub_seqs = [tr_seqs[i] for i in tr_idx]
        tr_sub_lens = [len(s) for s in tr_sub_seqs]
        tr_ds = LLMSeqDataset(tr_sub_seqs, y3_all[tr_idx], y9_all[tr_idx])
        va_ds = LLMSeqDataset([tr_seqs[i] for i in val_idx], y3_all[val_idx], y9_all[val_idx])
        sampler = LengthBucketBatchSampler(tr_sub_lens, batch_size=args.batch_size, seed=args.seed + fold)
        tr_loader = DataLoader(tr_ds, batch_sampler=sampler, collate_fn=collate, num_workers=0, pin_memory=pin_mem)
        va_loader = DataLoader(va_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=pin_mem)

        # 每折全新加载 4-bit 底座 + LoRA，100% 杜绝跨折参数泄漏
        base_lm = load_4bit_causal_lm(model_src, use_4bit=True, grad_ckpt=True)
        try:
            base_lm = prepare_model_for_kbit_training(
                base_lm,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            base_lm = prepare_model_for_kbit_training(base_lm, use_gradient_checkpointing=True)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_lm = get_peft_model(base_lm, lora_cfg)
        backbone = extract_backbone(peft_lm)
        head = DualHiMTLHead(base_lm.config.hidden_size).to(device)

        lora_params = [p for p in peft_lm.parameters() if p.requires_grad]
        head_params = list(head.parameters())
        param_groups = [
            {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay},
        ]
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.PagedAdamW8bit(param_groups)
        except Exception:
            optimizer = torch.optim.AdamW(param_groups)

        steps_per_ep = math.ceil(len(tr_loader) / args.grad_accum)
        total_opt_steps = steps_per_ep * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_opt_steps * 0.08), total_opt_steps)

        w3 = compute_smooth_weights(y3_all[tr_idx], 3, power=0.5).to(device)
        w9 = compute_smooth_weights(y9_all[tr_idx], 9, power=0.5).to(device)

        best_val_f1 = -1.0
        best_val_l3 = best_val_l9 = None
        best_test_l3 = best_test_l9 = None
        best_opt_step = 0
        opt_step = 0
        half_mark = max(1, len(tr_loader) // 2)

        def do_eval(tag: str):
            nonlocal best_val_f1, best_val_l3, best_val_l9, best_test_l3, best_test_l9, best_opt_step
            vl3, vl9 = predict_llm_loader(backbone, head, va_loader, device, amp_dtype)
            p_comb = 0.7 * softmax_np(vl3) + 0.3 * (softmax_np(vl9) @ TREE_M)
            vm = evaluate_predictions(y3_all[val_idx], p_comb.argmax(axis=1))
            vf1 = vm["macro_f1"]
            print(f"  [Fold {fold} | {tag}] val Macro-F1={vf1:.4f} (CR={vm['Clear Reply_F1']:.4f}, CNR={vm['Clear Non-Reply_F1']:.4f})")
            if vf1 > best_val_f1:
                best_val_f1 = vf1
                best_val_l3, best_val_l9 = vl3.copy(), vl9.copy()
                best_opt_step = opt_step
                # 仅在刷新最佳验证分时立即推理 308 条测试集（省去 LoRA 权重拷贝与磁盘占用！）
                tl3, tl9 = predict_llm_loader(backbone, head, test_loader, device, amp_dtype)
                best_test_l3, best_test_l9 = tl3.copy(), tl9.copy()
            backbone.train()
            head.train()

        for ep in range(1, args.epochs + 1):
            backbone.train()
            head.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, n_ok = 0.0, 0

            for step, b in enumerate(tr_loader, 1):
                inp = b["input_ids"].to(device, non_blocking=True)
                mask = b["attention_mask"].to(device, non_blocking=True)
                lp = b["last_pos"].to(device, non_blocking=True)
                yb3 = b["y3"].to(device, non_blocking=True)
                yb9 = b["y9"].to(device, non_blocking=True)

                # OOM 自动微批拆半保护
                sub_chunks = [(inp, mask, lp, yb3, yb9)]
                try:
                    for ci, cm, clp, cy3, cy9 in sub_chunks:
                        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()
                        with amp_ctx:
                            h = backbone(input_ids=ci, attention_mask=cm, use_cache=False).last_hidden_state[
                                torch.arange(ci.size(0), device=device), clp
                            ]
                        l3, l9 = head(h.to(device))
                        loss = compute_himtl_loss(l3, l9, cy3, cy9, w3, w9, tree_m_t)
                        if torch.isfinite(loss):
                            (loss / args.grad_accum).backward()
                            loss_sum += float(loss.item())
                            n_ok += 1
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if inp.size(0) >= 2:
                        print(f"  [OOM GUARD] Fold {fold} Ep {ep} step {step} (len={inp.size(1)}), 自动拆半微批重试")
                        half = inp.size(0) // 2
                        for sl in (slice(0, half), slice(half, inp.size(0))):
                            ci, cm, clp, cy3, cy9 = inp[sl], mask[sl], lp[sl], yb3[sl], yb9[sl]
                            w_frac = ci.size(0) / inp.size(0)
                            amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()
                            with amp_ctx:
                                h = backbone(input_ids=ci, attention_mask=cm, use_cache=False).last_hidden_state[
                                    torch.arange(ci.size(0), device=device), clp
                                ]
                            l3, l9 = head(h.to(device))
                            loss = compute_himtl_loss(l3, l9, cy3, cy9, w3, w9, tree_m_t)
                            if torch.isfinite(loss):
                                (loss * w_frac / args.grad_accum).backward()
                                loss_sum += float(loss.item()) * w_frac
                        n_ok += 1
                    else:
                        print(f"  [OOM SKIP] 单样本 len={inp.size(1)} 仍超显存，跳过该步")
                        optimizer.zero_grad(set_to_none=True)
                        continue

                if step % args.grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                # 第 2 轮起每半轮验证一次，精准截获最佳拐点
                if ep >= 2 and step == half_mark:
                    do_eval(f"Ep {ep - 0.5:.1f}/{args.epochs} loss={loss_sum/max(n_ok,1):.4f}")

            do_eval(f"Ep {ep}.0/{args.epochs} loss={loss_sum/max(n_ok,1):.4f}")

        oof_l3[val_idx] = best_val_l3
        oof_l9[val_idx] = best_val_l9
        test_l3_folds[fold] = best_test_l3
        test_l9_folds[fold] = best_test_l9

        np.savez_compressed(
            fold_cache,
            val_idx=val_idx,
            val_l3=best_val_l3,
            val_l9=best_val_l9,
            test_l3=best_test_l3,
            test_l9=best_test_l9,
            best_val_f1=best_val_f1,
            best_step=best_opt_step,
        )
        dur = time.time() - t0
        fold_logs.append({"fold": fold, "best_val_f1": round(best_val_f1, 4), "best_step": best_opt_step, "sec": round(dur, 1)})
        print(f"  [FOLD {fold} DONE] best_val_F1={best_val_f1:.4f} | 耗时 {dur/60:.1f} min")

        del peft_lm, base_lm, backbone, head, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_p3 = softmax_np(oof_l3)
    oof_p9 = softmax_np(oof_l9)
    test_p3 = np.mean([softmax_np(test_l3_folds[f]) for f in range(5)], axis=0)
    test_p9 = np.mean([softmax_np(test_l9_folds[f]) for f in range(5)], axis=0)

    np.savez_compressed(
        exp_dir / "oof_and_test_probs.npz",
        oof_l3=oof_l3, oof_l9=oof_l9, oof_p3=oof_p3, oof_p9=oof_p9,
        test_p3=test_p3, test_p9=test_p9,
        test_l3_folds=test_l3_folds, test_l9_folds=test_l9_folds,
        folds=folds,
    )

    b3, f3_oof = search_oof_bias(oof_p3, y3_all, use_log_probs=True)
    oof_p9_3, te_p9_3 = oof_p9 @ TREE_M, test_p9 @ TREE_M
    best_alpha, best_comb_oof = 0.7, -1.0
    for alpha in np.linspace(0.4, 1.0, 13):
        f = evaluate_predictions(y3_all, (alpha * oof_p3 + (1 - alpha) * oof_p9_3).argmax(axis=1))["macro_f1"]
        if f > best_comb_oof:
            best_comb_oof, best_alpha = f, float(alpha)
    oof_comb = best_alpha * oof_p3 + (1 - best_alpha) * oof_p9_3
    te_comb = best_alpha * test_p3 + (1 - best_alpha) * te_p9_3
    bc, fc_oof = search_oof_bias(oof_comb, y3_all, use_log_probs=True)

    valid_m = y9_test_maj >= 0
    summary = {
        "exp_name": args.exp_name,
        "model_name": args.model_name,
        "mode": "himtl",
        "family": "llm_qlora",
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "amp": amp_tag,
        "folds": fold_logs,
        "fine9_oof_macro_f1": float(evaluate_predictions(y9_all, oof_p9.argmax(axis=1), labels=list(range(9)))["macro_f1"]),
        "fine9_test_majority_macro_f1": float(evaluate_predictions(y9_test_maj[valid_m], test_p9[valid_m].argmax(axis=1), labels=list(range(9)))["macro_f1"]),
        "results": {
            "head3_raw": {"oof_macro_f1": evaluate_predictions(y3_all, oof_p3.argmax(axis=1))["macro_f1"], "test": evaluate_predictions(y3_test, test_p3.argmax(axis=1))},
            "head3_oof_bias": {"oof_macro_f1": f3_oof, "bias": b3.tolist(), "test": evaluate_predictions(y3_test, apply_bias_predict(test_p3, b3, use_log_probs=True))},
            "himtl_tree_fused_raw": {"alpha": round(best_alpha, 3), "oof_macro_f1": best_comb_oof, "test": evaluate_predictions(y3_test, te_comb.argmax(axis=1))},
            "himtl_tree_fused_oof_bias": {"alpha": round(best_alpha, 3), "oof_macro_f1": fc_oof, "bias": bc.tolist(), "test": evaluate_predictions(y3_test, apply_bias_predict(te_comb, bc, use_log_probs=True))},
        },
    }
    save_json(summary_file, summary)
    print(f"\n[SUMMARY] {args.exp_name}")
    for k, v in summary["results"].items():
        t = v["test"]
        print(f"  {k:<28} | OOF={v['oof_macro_f1']:.4f} | TEST Macro-F1={t['macro_f1']:.4f} (CR={t['Clear Reply_F1']:.4f}, Amb={t['Ambivalent_F1']:.4f}, CNR={t['Clear Non-Reply_F1']:.4f}) | Acc={t['accuracy']:.4f}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--eval_batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head_lr", type=float, default=3.0e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None)
    ap.add_argument("--local_dataset_dir", default=None)
    ap.add_argument("--run_zeroshot", action="store_true")
    ap.add_argument("--zeroshot_only", action="store_true")
    ap.add_argument("--zeroshot_name", default="qwen7b_zeroshot")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    train_llm_5fold(parse_args())
