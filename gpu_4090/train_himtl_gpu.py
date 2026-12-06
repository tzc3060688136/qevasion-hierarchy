"""4090 核心训练引擎：HiMTL（分层多任务 + Attention Pooling + 树合法一致性约束）。

支持五种严格同划分（5 折 GroupKFold）模式，自动断点续跑：
  - himtl       : 旗舰模型（粗 3 类 + 细 9 类双头 + Attention/Mean 双池化 + 5路 Multi-Sample Dropout + 树一致性 KL 约束）
  - himtl_focal : 难样本聚焦旗舰（在 HiMTL 基础上叠加 gamma=1.5 Focal 调制，重点拉升 Clear Reply 与 Clear Non-Reply 边界 F1）
  - flat3       : 扁平 3 分类对照组（相同骨干/池化/LLRD，不含 9 类细粒度分支）
  - fine9       : 纯 9 类细粒度微调对照组（自动评估 9->3 硬聚合与概率软聚合，直接检验强交叉编码器下层级聚合是否反转）
  - himtl_plain : 消融对照组（不使用 interview_question 与提问标志，仅用 question + interview_answer）

关键防坍缩与冲高分机制：
  1. RTX 4090 原生 bfloat16，规避 DeBERTa-v3 在 fp16 下的 NaN 梯度溢出；
  2. 分层学习率衰减（LLRD=0.92）+ 分类头 5x 学习率 + 10% Cosine Warmup + 梯度裁剪 1.0；
  3. 开方平滑类别权重（(N/(K*n_c))^0.5）+ Label Smoothing 0.05，避免极端加权损伤精确率；
  4. 640 token（RoBERTa 为 512 token）Head+Tail 首尾截断 + Attention Pooling 捕捉长回答尾部拒答句。
"""

import argparse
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


class PairDataset(Dataset):
    def __init__(self, encodings: List[Dict], y3: Optional[np.ndarray] = None, y9: Optional[np.ndarray] = None):
        self.encodings = encodings
        self.y3 = y3
        self.y9 = y9

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.encodings[idx]["input_ids"],
            "attention_mask": self.encodings[idx]["attention_mask"],
        }
        if "token_type_ids" in self.encodings[idx] and self.encodings[idx]["token_type_ids"] is not None:
            item["token_type_ids"] = self.encodings[idx]["token_type_ids"]
        if self.y3 is not None:
            item["y3"] = int(self.y3[idx])
        if self.y9 is not None:
            item["y9"] = int(self.y9[idx])
        return item


class DynamicPadCollator:
    def __init__(self, pad_token_id: int, use_token_type_ids: bool):
        self.pad_token_id = pad_token_id
        self.use_token_type_ids = use_token_type_ids

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # 对齐到 8 的倍数以最大化 4090 Tensor Core 利用率
        max_len = ((max_len + 7) // 8) * 8

        input_ids, attn_mask, tt_ids = [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_token_id] * pad_n)
            attn_mask.append(x["attention_mask"] + [0] * pad_n)
            if self.use_token_type_ids and "token_type_ids" in x:
                tt_ids.append(x["token_type_ids"] + [0] * pad_n)

        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }
        if self.use_token_type_ids and len(tt_ids) == len(batch):
            out["token_type_ids"] = torch.tensor(tt_ids, dtype=torch.long)
        if "y3" in batch[0]:
            out["y3"] = torch.tensor([x["y3"] for x in batch], dtype=torch.long)
        if "y9" in batch[0]:
            out["y9"] = torch.tensor([x["y9"] for x in batch], dtype=torch.long)
        return out


class BucketBatchSampler(torch.utils.data.Sampler):
    """按序列长度分桶的批次采样器（长度对齐 + 批间 shuffle）。

    QEvasion 的回答长度方差极大（多数样本远短于 640），随机取样会让每个 batch 都被
    最长样本顶到 640，动态 padding 的优势被完全浪费。这里每轮按长度加噪排序后切批，
    使同批样本长度接近，再把批次顺序整体打乱 —— 既保住 batch 之间的随机性，
    又把平均序列长度压下来，直接换到 1.3~1.8 倍吞吐。
    """

    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        shuffle: bool = True,
        noise: float = 0.02,
        seed: int = RANDOM_SEED,
        drop_last: bool = False,
    ):
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.noise = noise
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self._batches: List[List[int]] = []
        self._build()

    def set_epoch(self, epoch: int) -> None:
        """每个 epoch 重新分桶：长度噪声与批间顺序都会变，避免固定的批组合。"""
        self.epoch = int(epoch)
        self._build()

    def _build(self) -> None:
        n = len(self.lengths)
        if n == 0:
            self._batches = []
            return
        rng = np.random.RandomState(self.seed + 101 * self.epoch)
        if self.shuffle:
            # 长度上叠加 ±2% 相对噪声，让相邻桶之间也有少量混杂，缓解长度与标签的伪相关
            key = self.lengths * (1.0 + self.noise * rng.randn(n))
        else:
            key = self.lengths
        order = np.argsort(key, kind="stable")

        batches = [order[i:i + self.batch_size].tolist() for i in range(0, n, self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        if self.shuffle:
            rng.shuffle(batches)
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


class AttentionPool(nn.Module):
    """可学习注意力池化：对长回答中关键表态/拒答片段赋予高权重。"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.proj(hidden).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return torch.sum(hidden * weights, dim=1)


class HiMTLClassifier(nn.Module):
    """分层多任务交叉编码器（Attention+Mean 拼接池化 + 5路 Multi-Sample Dropout + 粗/细双头）。"""

    def __init__(self, model_name: str, grad_ckpt: bool = True):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.config.update({"output_hidden_states": False})
        # 对 DeBERTa-v3 开启合适 dropout 防小样本过拟合
        if hasattr(self.config, "attention_probs_dropout_prob"):
            self.config.attention_probs_dropout_prob = 0.1
        if hasattr(self.config, "hidden_dropout_prob"):
            self.config.hidden_dropout_prob = 0.1

        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        if grad_ckpt and hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.encoder.gradient_checkpointing_enable()

        h = self.config.hidden_size
        self.attn_pool = AttentionPool(h)
        self.norm = nn.LayerNorm(h * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.15, 0.2, 0.25, 0.3)])
        self.head3 = nn.Linear(h * 2, len(COARSE_LABELS))
        self.head9 = nn.Linear(h * 2, len(FINE_LABELS))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and getattr(self.config, "type_vocab_size", 0) > 1:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        hidden = outputs.last_hidden_state

        # Mean pooling + Attention pooling 拼接
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = torch.sum(hidden * mask_f, dim=1) / torch.clamp(mask_f.sum(dim=1), min=1e-6)
        attn_vec = self.attn_pool(hidden, attention_mask)
        feat = self.norm(torch.cat([attn_vec, mean_vec], dim=-1))

        # 5 路 Multi-Sample Dropout 平均输出，降低小样本方差
        logits3 = torch.stack([self.head3(d(feat)) for d in self.dropouts], dim=0).mean(dim=0)
        logits9 = torch.stack([self.head9(d(feat)) for d in self.dropouts], dim=0).mean(dim=0)
        return logits3, logits9


def build_llrd_optimizer(model: HiMTLClassifier, lr: float, weight_decay: float = 0.01, llrd: float = 0.92):
    """分层学习率衰减（LLRD）：顶层/分类头高学习率，底层稳步衰减，防止大模型微调坍缩。"""
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight")
    num_layers = getattr(model.config, "num_hidden_layers", 24)

    param_groups = []
    seen = set()

    def add_group(params, group_lr, wd):
        plist = [p for p in params if p.requires_grad and id(p) not in seen]
        if plist:
            for p in plist:
                seen.add(id(p))
            param_groups.append({"params": plist, "lr": group_lr, "weight_decay": wd})

    # 1. 自定义池化层与双分类头使用 5x 学习率
    head_modules = [model.attn_pool, model.norm, model.head3, model.head9]
    head_decay, head_nodecay = [], []
    for mod in head_modules:
        for n, p in mod.named_parameters():
            (head_nodecay if any(nd in n for nd in no_decay) else head_decay).append(p)
    add_group(head_decay, lr * 5.0, weight_decay)
    add_group(head_nodecay, lr * 5.0, 0.0)

    # 2. Transformer 各层按深度衰减
    for n, p in model.encoder.named_parameters():
        if not p.requires_grad:
            continue
        wd = 0.0 if any(nd in n for nd in no_decay) else weight_decay
        if "embeddings" in n:
            layer_lr = lr * (llrd ** (num_layers + 1))
        else:
            m = re.search(r"\.layer\.(\d+)\.", n)
            if m:
                layer_idx = int(m.group(1))
                layer_lr = lr * (llrd ** (num_layers - layer_idx))
            else:
                layer_lr = lr
        add_group([p], layer_lr, wd)

    return torch.optim.AdamW(param_groups, eps=1e-6)


def compute_smooth_weights(y: np.ndarray, num_classes: int, power: float = 0.5) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw = len(y) / (num_classes * counts)
    w = raw ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def _focal_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    gamma: float = 1.5,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """在 float32 下计算带类别权重与平滑的 Focal Loss，聚焦难分少数类边界。"""
    logits_f = logits.float()
    ce = F.cross_entropy(logits_f, target, weight=weight, reduction="none", label_smoothing=label_smoothing)
    pt = torch.exp(-F.cross_entropy(logits_f, target, reduction="none")).clamp(1e-6, 1.0)
    return (((1.0 - pt) ** gamma) * ce).mean()


def compute_loss(
    logits3: torch.Tensor,
    logits9: torch.Tensor,
    y3: torch.Tensor,
    y9: torch.Tensor,
    mode: str,
    w3: torch.Tensor,
    w9: torch.Tensor,
    tree_m: torch.Tensor,
    fine_weight: float = 0.5,
    cons_weight: float = 0.25,
    focal_gamma: float = 1.5,
) -> torch.Tensor:
    if mode == "flat3":
        return F.cross_entropy(logits3.float(), y3, weight=w3, label_smoothing=0.05)
    if mode == "fine9":
        return F.cross_entropy(logits9.float(), y9, weight=w9, label_smoothing=0.05)

    if mode == "himtl_focal":
        loss3 = _focal_ce_loss(logits3, y3, weight=w3, gamma=focal_gamma, label_smoothing=0.05)
        loss9 = _focal_ce_loss(logits9, y9, weight=w9, gamma=focal_gamma, label_smoothing=0.05)
    else:
        loss3 = F.cross_entropy(logits3.float(), y3, weight=w3, label_smoothing=0.05)
        loss9 = F.cross_entropy(logits9.float(), y9, weight=w9, label_smoothing=0.05)

    # 双向树合法一致性 KL 约束（确保 9 类细粒度概率经树聚合后与 3 类粗粒度分布对齐）
    p3 = F.softmax(logits3.float(), dim=-1).clamp(1e-6, 1.0)
    p9 = F.softmax(logits9.float(), dim=-1)
    p9_to_3 = torch.matmul(p9, tree_m).clamp(1e-6, 1.0)

    kl_1 = F.kl_div(p3.log(), p9_to_3.detach(), reduction="batchmean")
    kl_2 = F.kl_div(p9_to_3.log(), p3.detach(), reduction="batchmean")
    loss_cons = 0.5 * (kl_1 + kl_2)

    return loss3 + fine_weight * loss9 + cons_weight * loss_cons


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: Optional[torch.dtype]):
    model.eval()
    all_l3, all_l9 = [], []
    for batch in loader:
        inp = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        tt = batch.get("token_type_ids")
        tt = tt.to(device, non_blocking=True) if tt is not None else None
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                l3, l9 = model(inp, mask, tt)
        else:
            l3, l9 = model(inp, mask, tt)
        all_l3.append(l3.float().cpu().numpy())
        all_l9.append(l9.float().cpu().numpy())
    return np.vstack(all_l3), np.vstack(all_l9)


def train_one_experiment(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, amp_tag = detect_amp_dtype()

    out_dir = Path(args.output_dir)
    exp_dir = out_dir / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_file = exp_dir / "summary.json"
    if summary_file.exists() and not args.force:
        print(f"[SKIP] {args.exp_name} 已存在完成结果：{summary_file}")
        return

    model_src = resolve_model_name(args.model_name, args.local_model_root)
    use_rich = args.mode != "himtl_plain"
    loss_mode = "himtl" if args.mode == "himtl_plain" else args.mode

    print("=" * 74)
    print(f"[EXP] {args.exp_name} | model={model_src} | mode={args.mode} | max_len={args.max_length}")
    print(f"      device={device} ({amp_tag}) | lr={args.lr} | bs={args.batch_size}x{args.grad_accum} | epochs={args.epochs}")
    print("=" * 74)

    train_df, test_df, folds = load_qevasion_splits(args.local_dataset_dir)
    tokenizer = load_tokenizer_safe(model_src)
    base_cfg = AutoConfig.from_pretrained(model_src)

    # 非 DeBERTa 架构（如 RoBERTa / ELECTRA / BERT）受绝对位置表 512 限制，自动安全夹紧
    effective_max_len = args.max_length
    is_deberta = "deberta" in args.model_name.lower() or getattr(base_cfg, "model_type", "").startswith("deberta")
    if not is_deberta:
        max_pos = getattr(base_cfg, "max_position_embeddings", 512)
        hard_cap = 512 if max_pos <= 514 else max_pos
        if effective_max_len > hard_cap:
            effective_max_len = hard_cap
            print(f"[INFO] 检测到绝对位置编码上限，自动将 max_length 调整为 {effective_max_len}")

    print(f"正在编码 train({len(train_df)}) / test({len(test_df)})，use_rich_context={use_rich}，max_len={effective_max_len}...")
    tr_encs = [
        encode_head_tail_pair(tokenizer, *build_text_pair(r, use_rich_context=use_rich), max_length=effective_max_len)
        for _, r in train_df.iterrows()
    ]
    te_encs = [
        encode_head_tail_pair(tokenizer, *build_text_pair(r, use_rich_context=use_rich), max_length=effective_max_len)
        for _, r in test_df.iterrows()
    ]

    use_tt = getattr(base_cfg, "type_vocab_size", 0) > 1
    pin_mem = torch.cuda.is_available()
    collator = DynamicPadCollator(tokenizer.pad_token_id or 0, use_token_type_ids=use_tt)
    test_loader = DataLoader(
        PairDataset(te_encs),
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    y3_all = train_df["y3"].values
    y9_all = train_df["y9"].values
    y3_test = test_df["y3"].values
    y9_test_maj = test_df["y9_majority"].values

    n_train, n_test = len(train_df), len(test_df)
    oof_l3 = np.zeros((n_train, 3), dtype=np.float32)
    oof_l9 = np.zeros((n_train, 9), dtype=np.float32)
    test_l3_folds = np.zeros((5, n_test, 3), dtype=np.float32)
    test_l9_folds = np.zeros((5, n_test, 9), dtype=np.float32)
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
                "best_epoch": int(d["best_epoch"]) if "best_epoch" in d else -1,
                "best_val_f1": round(float(d["best_val_f1"]), 4) if "best_val_f1" in d else -1.0,
                "sec": 0.0,
                "resumed": True,
            })
            print(f"  [FOLD {fold}] 复用已保存断点 {fold_cache.name}")
            continue

        t0 = time.time()
        seed_everything(args.seed + fold)

        tr_ds = PairDataset([tr_encs[i] for i in tr_idx], y3_all[tr_idx], y9_all[tr_idx])
        va_ds = PairDataset([tr_encs[i] for i in val_idx], y3_all[val_idx], y9_all[val_idx])

        tr_lens = [len(tr_encs[i]["input_ids"]) for i in tr_idx]
        if args.length_bucket:
            tr_sampler = BucketBatchSampler(
                tr_lens, args.batch_size, shuffle=True, noise=args.bucket_noise, seed=args.seed + fold
            )
            tr_loader = DataLoader(
                tr_ds,
                batch_sampler=tr_sampler,
                collate_fn=collator,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
            )
            if fold == 0:
                eff = sum(tr_lens) / max(len(tr_lens), 1)
                padded = sum(
                    ((max(tr_lens[i] for i in b) + 7) // 8) * 8 * len(b)
                    for b in tr_sampler
                ) / max(len(tr_lens), 1)
                print(f"  [BUCKET] 平均真实长度 {eff:.0f} token，分桶后平均 padded 长度 {padded:.0f} token "
                      f"(省 {(1 - padded / 640) * 100:.1f}% 计算)")
        else:
            tr_sampler = None
            tr_loader = DataLoader(
                tr_ds,
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collator,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
                drop_last=False,
            )
        va_loader = DataLoader(
            va_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )

        model = HiMTLClassifier(model_src, grad_ckpt=not args.no_grad_ckpt).to(device)
        w3 = compute_smooth_weights(y3_all[tr_idx], 3, power=args.weight_power).to(device)
        w9 = compute_smooth_weights(y9_all[tr_idx], 9, power=args.weight_power).to(device)

        optimizer = build_llrd_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, llrd=args.llrd)
        steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

        best_val_f1 = -1.0
        best_val_l3, best_val_l9 = None, None
        best_state = None
        best_epoch = 0

        for ep in range(1, args.epochs + 1):
            model.train()
            if tr_sampler is not None:
                tr_sampler.set_epoch(ep - 1)  # 每轮重新分桶并打乱批序
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_steps = 0

            for step, batch in enumerate(tr_loader, 1):
                inp = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                tt = batch.get("token_type_ids")
                tt = tt.to(device, non_blocking=True) if tt is not None else None
                yb3 = batch["y3"].to(device, non_blocking=True)
                yb9 = batch["y9"].to(device, non_blocking=True)

                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        l3, l9 = model(inp, mask, tt)
                        loss = compute_loss(l3, l9, yb3, yb9, loss_mode, w3, w9, tree_m_t)
                else:
                    l3, l9 = model(inp, mask, tt)
                    loss = compute_loss(l3, l9, yb3, yb9, loss_mode, w3, w9, tree_m_t)

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"  [WARN] Fold {fold} Ep {ep} step {step} loss NaN/Inf, skipping step")
                    optimizer.zero_grad(set_to_none=True)
                    continue

                (loss / args.grad_accum).backward()
                running_loss += float(loss.item())
                n_steps += 1

                if step % args.grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            val_l3, val_l9 = predict_loader(model, va_loader, device, amp_dtype)
            if loss_mode == "fine9":
                p9 = softmax_np(val_l9)
                hard_map = TREE_M.argmax(axis=1)
                pred_hard = hard_map[p9.argmax(axis=1)]
                pred_soft = (p9 @ TREE_M).argmax(axis=1)
                m_hard = evaluate_predictions(y3_all[val_idx], pred_hard)
                m_soft = evaluate_predictions(y3_all[val_idx], pred_soft)
                val_m = m_soft if m_soft["macro_f1"] >= m_hard["macro_f1"] else m_hard
            elif loss_mode in ("himtl", "himtl_focal"):
                p3 = softmax_np(val_l3)
                p9_3 = softmax_np(val_l9) @ TREE_M
                p_comb = 0.7 * p3 + 0.3 * p9_3
                val_m = evaluate_predictions(y3_all[val_idx], p_comb.argmax(axis=1))
            else:
                val_m = evaluate_predictions(y3_all[val_idx], val_l3.argmax(axis=1))
            val_f1 = val_m["macro_f1"]

            avg_loss = running_loss / max(n_steps, 1)
            print(
                f"  [Fold {fold} | Ep {ep}/{args.epochs}] loss={avg_loss:.4f} | "
                f"val Macro-F1={val_f1:.4f} (CR={val_m['Clear Reply_F1']:.4f}, CNR={val_m['Clear Non-Reply_F1']:.4f})"
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_l3, best_val_l9 = val_l3.copy(), val_l9.copy()
                best_epoch = ep
                # 只在 CPU 内存暂存最优权重，避免占用磁盘与显存
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        # 用最优轮权重做测试集推理
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        te_l3, te_l9 = predict_loader(model, test_loader, device, amp_dtype)

        oof_l3[val_idx] = best_val_l3
        oof_l9[val_idx] = best_val_l9
        test_l3_folds[fold] = te_l3
        test_l9_folds[fold] = te_l9

        np.savez_compressed(
            fold_cache,
            val_idx=val_idx,
            val_l3=best_val_l3,
            val_l9=best_val_l9,
            test_l3=te_l3,
            test_l9=te_l9,
            best_val_f1=best_val_f1,
            best_epoch=best_epoch,
        )
        dur = time.time() - t0
        fold_logs.append({"fold": fold, "best_epoch": best_epoch, "best_val_f1": round(best_val_f1, 4), "sec": round(dur, 1)})
        print(f"  [FOLD {fold} DONE] best_ep={best_epoch}, val_F1={best_val_f1:.4f}, 耗时 {dur:.1f}s")

        del model, best_state, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 汇总 5 折 OOF 与 5 折平均测试概率
    oof_p3 = softmax_np(oof_l3)
    oof_p9 = softmax_np(oof_l9)
    test_p3 = np.mean([softmax_np(test_l3_folds[f]) for f in range(5)], axis=0)
    test_p9 = np.mean([softmax_np(test_l9_folds[f]) for f in range(5)], axis=0)

    np.savez_compressed(
        exp_dir / "oof_and_test_probs.npz",
        oof_l3=oof_l3,
        oof_l9=oof_l9,
        oof_p3=oof_p3,
        oof_p9=oof_p9,
        test_p3=test_p3,
        test_p9=test_p9,
        test_l3_folds=test_l3_folds,
        test_l9_folds=test_l9_folds,
        folds=folds,
    )

    # 评估不同解码方式（全部仅在 OOF 上搜偏置）
    eval_summary = {
        "exp_name": args.exp_name,
        "model_name": args.model_name,
        "mode": args.mode,
        "max_length": effective_max_len,
        "use_rich_context": use_rich,
        "amp": amp_tag,
        "folds": fold_logs,
        "results": {},
    }

    if loss_mode == "flat3":
        raw_oof = evaluate_predictions(y3_all, oof_p3.argmax(axis=1))
        raw_te = evaluate_predictions(y3_test, test_p3.argmax(axis=1))
        bias, oof_tuned_f1 = search_oof_bias(oof_p3, y3_all, use_log_probs=True)
        tuned_te = evaluate_predictions(y3_test, apply_bias_predict(test_p3, bias, use_log_probs=True))
        eval_summary["results"]["flat3_raw"] = {"oof_macro_f1": raw_oof["macro_f1"], "test": raw_te}
        eval_summary["results"]["flat3_oof_bias"] = {"oof_macro_f1": oof_tuned_f1, "bias": bias.tolist(), "test": tuned_te}

    elif loss_mode == "fine9":
        # 硬聚合
        hard_map = TREE_M.argmax(axis=1)
        oof_hard = hard_map[oof_p9.argmax(axis=1)]
        te_hard = hard_map[test_p9.argmax(axis=1)]
        # 软聚合
        oof_soft_p = oof_p9 @ TREE_M
        te_soft_p = test_p9 @ TREE_M
        bias_s, oof_soft_tuned = search_oof_bias(oof_soft_p, y3_all, use_log_probs=True)

        eval_summary["results"]["fine9_hard_agg"] = {
            "oof_macro_f1": evaluate_predictions(y3_all, oof_hard)["macro_f1"],
            "test": evaluate_predictions(y3_test, te_hard),
        }
        eval_summary["results"]["fine9_soft_agg_raw"] = {
            "oof_macro_f1": evaluate_predictions(y3_all, oof_soft_p.argmax(axis=1))["macro_f1"],
            "test": evaluate_predictions(y3_test, te_soft_p.argmax(axis=1)),
        }
        eval_summary["results"]["fine9_soft_agg_oof_bias"] = {
            "oof_macro_f1": oof_soft_tuned,
            "bias": bias_s.tolist(),
            "test": evaluate_predictions(y3_test, apply_bias_predict(te_soft_p, bias_s, use_log_probs=True)),
        }
        # 额外记录 9 类自身 OOF 与测试集三标注员多数票 Macro-F1
        eval_summary["fine9_oof_macro_f1"] = float(
            evaluate_predictions(y9_all, oof_p9.argmax(axis=1), labels=list(range(9)))["macro_f1"]
        )
        valid_mask = y9_test_maj >= 0
        eval_summary["fine9_test_majority_macro_f1"] = float(
            evaluate_predictions(y9_test_maj[valid_mask], test_p9[valid_mask].argmax(axis=1), labels=list(range(9)))["macro_f1"]
        )

    else:  # himtl / himtl_plain
        # 1) 直接取 3 类头
        b3, f3_oof = search_oof_bias(oof_p3, y3_all, use_log_probs=True)
        eval_summary["results"]["head3_raw"] = {
            "oof_macro_f1": evaluate_predictions(y3_all, oof_p3.argmax(axis=1))["macro_f1"],
            "test": evaluate_predictions(y3_test, test_p3.argmax(axis=1)),
        }
        eval_summary["results"]["head3_oof_bias"] = {
            "oof_macro_f1": f3_oof,
            "bias": b3.tolist(),
            "test": evaluate_predictions(y3_test, apply_bias_predict(test_p3, b3, use_log_probs=True)),
        }
        # 2) 在 OOF 上搜索 3 类头与 9->3 树聚合概率的最优融合比例 alpha
        oof_p9_3 = oof_p9 @ TREE_M
        te_p9_3 = test_p9 @ TREE_M
        best_alpha, best_comb_oof = 1.0, -1.0
        for alpha in np.linspace(0.4, 1.0, 13):
            pc = alpha * oof_p3 + (1.0 - alpha) * oof_p9_3
            f = evaluate_predictions(y3_all, pc.argmax(axis=1))["macro_f1"]
            if f > best_comb_oof:
                best_comb_oof, best_alpha = f, float(alpha)

        oof_comb = best_alpha * oof_p3 + (1.0 - best_alpha) * oof_p9_3
        te_comb = best_alpha * test_p3 + (1.0 - best_alpha) * te_p9_3
        bc, fc_oof = search_oof_bias(oof_comb, y3_all, use_log_probs=True)
        eval_summary["results"]["himtl_tree_fused_raw"] = {
            "alpha": round(best_alpha, 3),
            "oof_macro_f1": best_comb_oof,
            "test": evaluate_predictions(y3_test, te_comb.argmax(axis=1)),
        }
        eval_summary["results"]["himtl_tree_fused_oof_bias"] = {
            "alpha": round(best_alpha, 3),
            "oof_macro_f1": fc_oof,
            "bias": bc.tolist(),
            "test": evaluate_predictions(y3_test, apply_bias_predict(te_comb, bc, use_log_probs=True)),
        }
        eval_summary["fine9_oof_macro_f1"] = float(
            evaluate_predictions(y9_all, oof_p9.argmax(axis=1), labels=list(range(9)))["macro_f1"]
        )
        valid_mask = y9_test_maj >= 0
        eval_summary["fine9_test_majority_macro_f1"] = float(
            evaluate_predictions(y9_test_maj[valid_mask], test_p9[valid_mask].argmax(axis=1), labels=list(range(9)))["macro_f1"]
        )

    save_json(summary_file, eval_summary)
    print(f"\n[SUMMARY] {args.exp_name} 已写出 {summary_file}")
    for k, v in eval_summary["results"].items():
        te = v["test"]
        print(
            f"  {k:<28} | OOF_F1={v['oof_macro_f1']:.4f} | "
            f"TEST Acc={te['accuracy']:.4f} Macro-F1={te['macro_f1']:.4f} "
            f"(CR={te['Clear Reply_F1']:.4f}, Amb={te['Ambivalent_F1']:.4f}, CNR={te['Clear Non-Reply_F1']:.4f})"
        )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_name", default="microsoft/deberta-v3-large")
    ap.add_argument("--mode", choices=["himtl", "himtl_focal", "flat3", "fine9", "himtl_plain"], default="himtl")
    ap.add_argument("--max_length", type=int, default=640)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--llrd", type=float, default=0.92)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--weight_power", type=float, default=0.5)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_model_root", default=None)
    ap.add_argument("--local_dataset_dir", default=None)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--no_length_bucket", action="store_true", help="关闭长度分桶采样（默认开启）")
    ap.add_argument("--bucket_noise", type=float, default=0.02, help="分桶排序键的相对噪声幅度")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.length_bucket = not args.no_length_bucket
    return args


if __name__ == "__main__":
    train_one_experiment(parse_args())
