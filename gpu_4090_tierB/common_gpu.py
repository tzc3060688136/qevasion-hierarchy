"""Tier B 公共基础设施：数据加载、严格同折校验、长度分桶采样、LLM 提示构造、OOF 校准与统计检验。

全部实验严格遵守零泄漏协议：
1. 按 url（缺省回退 title）做 5 折 GroupKFold，并与已有 8 组 4090 模型的 folds 逐位断言一致；
2. 严禁使用测试集缺失字段（president/title/date/gpt3.5_*）及测试集 annotator1/2/3 作为模型输入；
3. 所有融合权重、原型纠偏系数与 2D 决策偏置均在训练集 5 折 OOF（及严格嵌套 5 折 CV）上拟合，测试集仅推理一次。
"""

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from torch.utils.data import Sampler

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RANDOM_SEED = 42
COARSE_LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
COARSE2ID = {c: i for i, c in enumerate(COARSE_LABELS)}
ID2COARSE = {i: c for i, c in enumerate(COARSE_LABELS)}

FINE_LABELS = [
    "Explicit",
    "Dodging",
    "Implicit",
    "General",
    "Deflection",
    "Declining to answer",
    "Claims ignorance",
    "Clarification",
    "Partial/half-answer",
]
FINE2ID = {f: i for i, f in enumerate(FINE_LABELS)}
ID2FINE = {i: f for i, f in enumerate(FINE_LABELS)}

FINE_TO_COARSE = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}


def build_tree_matrix() -> np.ndarray:
    """构造 9x3 树映射矩阵 M，使 p_coarse = p_fine @ M。"""
    M = np.zeros((len(FINE_LABELS), len(COARSE_LABELS)), dtype=np.float32)
    for fi, fname in enumerate(FINE_LABELS):
        M[fi, COARSE2ID[FINE_TO_COARSE[fname]]] = 1.0
    return M


TREE_M = build_tree_matrix()


def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def detect_amp_dtype() -> Tuple[Optional[torch.dtype], str]:
    """RTX 4090 优先使用 bfloat16，兼顾速度与数值稳定。"""
    if not torch.cuda.is_available():
        return None, "fp32-cpu"
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bf16"
    return torch.float16, "fp16"


def resolve_model_name(model_name: str, local_model_root: Optional[str] = None) -> str:
    """若提供了离线本地权重目录且存在对应子目录，则优先加载本地权重。"""
    if local_model_root:
        root = Path(local_model_root)
        for c in (
            root / model_name.replace("/", "__"),
            root / model_name.split("/")[-1],
            root / model_name,
        ):
            if c.exists() and (c / "config.json").exists():
                print(f"[OFFLINE MODEL] {model_name} -> {c}")
                return str(c)
    return model_name


def load_tokenizer_safe(model_src: str, trust_remote_code: bool = False):
    """优先加载 Fast 分词器，失败自动回退慢速版。"""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_src, use_fast=True, trust_remote_code=trust_remote_code)
    except Exception as exc:
        print(f"[WARN] Fast tokenizer 加载失败 ({exc})，自动回退 use_fast=False")
        return AutoTokenizer.from_pretrained(model_src, use_fast=False, trust_remote_code=trust_remote_code)


def clean_text(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def make_groups(df: pd.DataFrame) -> np.ndarray:
    url = df["url"].fillna("").astype(str).str.strip() if "url" in df.columns else pd.Series([""] * len(df))
    title = df["title"].fillna("").astype(str).str.strip() if "title" in df.columns else pd.Series([""] * len(df))
    grp = url.mask(url.eq(""), title)
    grp = grp.mask(grp.eq(""), "row_" + df.index.astype(str))
    return grp.to_numpy()


def load_qevasion_splits(
    local_dataset_dir: Optional[str] = None,
    ref_output_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """加载 QEvasion train/test 并生成与旧 8 模型严格一致的 5 折 GroupKFold 划分。"""
    if local_dataset_dir and Path(local_dataset_dir).exists():
        from datasets import load_from_disk
        ds = load_from_disk(local_dataset_dir)
    else:
        ds = load_dataset("ailsntua/QEvasion")

    train_df = ds["train"].to_pandas().reset_index(drop=True)
    test_df = ds["test"].to_pandas().reset_index(drop=True)

    mapped = train_df["evasion_label"].map(FINE_TO_COARSE)
    assert int((mapped != train_df["clarity_label"]).sum()) == 0, "Tree mapping violation!"

    train_df["y3"] = train_df["clarity_label"].map(COARSE2ID).astype(int)
    train_df["y9"] = train_df["evasion_label"].map(FINE2ID).astype(int)
    test_df["y3"] = test_df["clarity_label"].map(COARSE2ID).astype(int)

    # 仅用于事后细粒度多数票评测，绝不进入模型输入
    def majority_fine(row):
        votes = [clean_text(row.get(k, "")) for k in ("annotator1", "annotator2", "annotator3")]
        votes = [v for v in votes if v in FINE2ID]
        if not votes:
            return -1
        vals, cnts = np.unique(votes, return_counts=True)
        return FINE2ID[vals[np.argmax(cnts)]]

    test_df["y9_majority"] = [majority_fine(r) for _, r in test_df.iterrows()]

    # 标记测试集采访 URL 是否在训练集中出现（用于抗泄漏压力测试）
    train_urls = set(train_df["url"].fillna("").astype(str).str.strip()) - {""}
    test_df["url_seen_in_train"] = test_df["url"].fillna("").astype(str).str.strip().isin(train_urls)

    groups = make_groups(train_df)
    ref_folds = None
    ref_src = None

    # 若存在已训好的旧 4090 模型，直接锁定复用其权威 folds（免疫跨机器 scikit-learn 版本差异导致的
    # GroupKFold 同规模分组排序变化），并严格校验：1) 全部旧模型逐位一致；2) 0 同源采访跨折泄漏。
    if ref_output_dir and Path(ref_output_dir).exists():
        for npz_p in sorted(Path(ref_output_dir).glob("*/oof_and_test_probs.npz")):
            d = np.load(npz_p)
            if "folds" not in d:
                continue
            cand = np.asarray(d["folds"], dtype=int)
            assert len(cand) == len(train_df), f"Fold length mismatch with {npz_p}: {len(cand)} vs {len(train_df)}"
            if ref_folds is None:
                ref_folds = cand
                ref_src = npz_p.parent.name
            else:
                assert np.array_equal(ref_folds, cand), f"Fold mismatch between {ref_src} and {npz_p.parent.name}!"

    if ref_folds is not None:
        folds = ref_folds
        # 强制验证 0 同源采访跨折泄漏
        grp_fold_cnt = pd.Series(folds).groupby(groups).nunique()
        n_leak = int((grp_fold_cnt > 1).sum())
        assert n_leak == 0, f"Detected {n_leak} leaked interview groups in reference folds ({ref_src})!"
        assert set(np.unique(folds).tolist()) == {0, 1, 2, 3, 4}, f"Invalid fold ids: {np.unique(folds)}"
        print(f"[FOLDS] 已锁定复用 {ref_src} 的权威 5 折 GroupKFold（跨模型逐位一致，同源跨折泄漏 = 0）")
    else:
        gkf = GroupKFold(n_splits=5)
        folds = np.zeros(len(train_df), dtype=int)
        for f_idx, (_, val_idx) in enumerate(gkf.split(train_df, train_df["y3"].values, groups)):
            folds[val_idx] = f_idx

    return train_df, test_df, folds


def format_question_flags(row: pd.Series) -> str:
    flags = []
    if bool(row.get("affirmative_questions", False)):
        flags.append("yes/no question")
    if bool(row.get("multiple_questions", False)):
        flags.append("multi-part question")
    if bool(row.get("inaudible", False)):
        flags.append("contains inaudible transcript")
    return ", ".join(flags) if flags else "single direct question"


def build_text_pair(row: pd.Series, use_rich_context: bool = True) -> Tuple[str, str]:
    """构造编码器输入文本对 (text_a, text_b)，仅使用 train/test 均 100% 非空字段。"""
    q = clean_text(row["question"])
    a = clean_text(row["interview_answer"])
    if not use_rich_context:
        return f"Question: {q}", f"Answer: {a}"

    iq = clean_text(row.get("interview_question", ""))
    flag_str = format_question_flags(row)
    q_order = row.get("question_order", None)
    ord_str = f" | Sub-question #{int(q_order)}" if q_order is not None and not (isinstance(q_order, float) and np.isnan(q_order)) else ""

    if iq and (iq.lower() != q.lower() and (q.lower() not in iq.lower()[: len(q) + 15] or len(iq) > len(q) + 25)):
        text_a = f"Target Question: {q}{ord_str} | Type: {flag_str} | Full Interview Question: {iq}"
    else:
        text_a = f"Target Question: {q}{ord_str} | Type: {flag_str}"
    return text_a, f"Interview Answer: {a}"


def build_llm_prompt_parts(row: pd.Series, style: str = "standard") -> Tuple[str, str, str]:
    """构造大模型结构化指令提示 (prefix, answer_body, suffix)，便于对超长回答做精准 Head+Tail 截断。"""
    q = clean_text(row["question"])
    iq = clean_text(row.get("interview_question", ""))
    a = clean_text(row["interview_answer"])
    flag_str = format_question_flags(row)

    iq_block = ""
    if iq and iq.lower() != q.lower() and len(iq) > len(q) + 20:
        iq_block = f"Full Journalist Question: {iq[:600]}\n"

    if style == "taxonomy":
        header = (
            "Task: Classify whether the politician's answer directly addresses the SPECIFIC Target Sub-Question.\n"
            "Label Hierarchy (3 coarse clarity classes -> 9 fine evasion strategies):\n"
            "- Clear Reply: Explicit (directly gives the requested answer).\n"
            "- Ambivalent: Implicit (hints without stating), Dodging (ignores topic), General (vague principles), "
            "Deflection (shifts focus), Partial/half-answer (answers only part).\n"
            "- Clear Non-Reply: Declining to answer (explicit refusal), Claims ignorance (says don't know / haven't reviewed), "
            "Clarification (asks to clarify).\n"
            "Note: Focus ONLY on whether the Target Sub-Question (not other sub-questions in a long answer) is answered.\n\n"
        )
    elif style == "pragmatic":
        header = (
            "You are a political discourse annotator. Judge response clarity ONLY for the Target Sub-Question below.\n"
            "Classes:\n"
            "A) Clear Reply: unmistakably answers the target sub-question (yes/no, concrete fact, clear commitment).\n"
            "B) Ambivalent: stays around the topic with vague remarks, partial info, deflection, or dodging.\n"
            "C) Clear Non-Reply: explicitly refuses to answer, claims not to know/remember, or asks for clarification.\n\n"
        )
    else:  # standard（QLoRA 主训练与推理默认提示，紧凑且含完整层级语义）
        header = (
            "Classify the politician's response clarity for the specific Target Sub-Question.\n"
            "Hierarchy:\n"
            "A. Clear Reply -> [Explicit]\n"
            "B. Ambivalent -> [Dodging, Implicit, General, Deflection, Partial/half-answer]\n"
            "C. Clear Non-Reply -> [Declining to answer, Claims ignorance, Clarification]\n"
            "Carefully distinguish: (1) answering a DIFFERENT sub-question in a multi-part reply, "
            "(2) opening with 'I don't know / won't comment' followed by long reassurance, "
            "(3) vague policy talk without answering yes/no.\n\n"
        )

    prefix = f"{header}Target Sub-Question: {q}\nQuestion Type: {flag_str}\n{iq_block}Interview Answer:\n"
    suffix = "\n\nClarity label (A, B, or C):"
    return prefix, a, suffix


def encode_llm_head_tail(
    tokenizer,
    row: pd.Series,
    max_length: int = 1024,
    style: str = "standard",
    head_ratio: float = 0.52,
) -> List[int]:
    """编码大模型输入：完整保留指令、目标子问题与结尾引导词，仅对超长回答执行 Head+Tail 截断。"""
    prefix, answer, suffix = build_llm_prompt_parts(row, style=style)
    ids_pre = tokenizer.encode(prefix, add_special_tokens=True)
    ids_suf = tokenizer.encode(suffix, add_special_tokens=False)
    ids_ans = tokenizer.encode(answer, add_special_tokens=False)

    budget_ans = max(96, max_length - len(ids_pre) - len(ids_suf))
    if len(ids_ans) > budget_ans:
        h = int(budget_ans * head_ratio)
        t = budget_ans - h
        sep_ids = tokenizer.encode(" ... [middle omitted] ... ", add_special_tokens=False)
        if len(sep_ids) < budget_ans // 4:
            h = max(32, h - len(sep_ids) // 2)
            t = max(32, budget_ans - h - len(sep_ids))
            ids_ans = ids_ans[:h] + sep_ids + ids_ans[-t:]
        else:
            ids_ans = ids_ans[:h] + ids_ans[-t:]

    ids = ids_pre + ids_ans + ids_suf
    return ids[:max_length]


def encode_head_tail_pair(
    tokenizer,
    text_a: str,
    text_b: str,
    max_length: int = 512,
    max_a_tokens: int = 180,
    head_ratio: float = 0.45,
) -> Dict[str, List[int]]:
    """同时兼容 transformers 4.x 与 5.x 的编码器首尾截断句对编码。"""
    ids_a = tokenizer.encode(text_a, add_special_tokens=False)
    ids_b = tokenizer.encode(text_b, add_special_tokens=False)
    try:
        num_special = tokenizer.num_special_tokens_to_add(pair=True)
    except Exception:
        num_special = 4
    budget = max_length - num_special

    if len(ids_a) > max_a_tokens:
        a_head = int(max_a_tokens * 0.7)
        ids_a = ids_a[:a_head] + ids_a[-(max_a_tokens - a_head) :]

    budget_b = max(64, budget - len(ids_a))
    if len(ids_b) > budget_b:
        b_head = int(budget_b * head_ratio)
        ids_b = ids_b[:b_head] + ids_b[-(budget_b - b_head) :]

    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        input_ids = tokenizer.build_inputs_with_special_tokens(ids_a, ids_b)
        token_type_ids = (
            tokenizer.create_token_type_ids_from_sequences(ids_a, ids_b)
            if hasattr(tokenizer, "create_token_type_ids_from_sequences")
            else None
        )
    else:
        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        left = ([cls_id] if cls_id is not None else []) + ids_a + ([sep_id] if sep_id is not None else [])
        right = ids_b + ([sep_id] if sep_id is not None else [])
        input_ids = left + right
        token_type_ids = [0] * len(left) + [1] * len(right)

    enc = {"input_ids": list(input_ids)[:max_length], "attention_mask": [1] * min(len(input_ids), max_length)}
    if token_type_ids is not None and len(token_type_ids) == len(input_ids):
        enc["token_type_ids"] = list(token_type_ids)[:max_length]
    return enc


class LengthBucketBatchSampler(Sampler[List[int]]):
    """按序列长度局部排序分桶（batch 间完全随机打乱），大幅减少 padding 浪费，提速 2x 且零掉分。"""

    def __init__(self, lengths: List[int], batch_size: int, mega_batch_mult: int = 32, seed: int = RANDOM_SEED):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.mega_size = max(batch_size * mega_batch_mult, batch_size)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idxs = list(range(len(self.lengths)))
        rng.shuffle(idxs)
        batches: List[List[int]] = []
        for i in range(0, len(idxs), self.mega_size):
            chunk = idxs[i : i + self.mega_size]
            chunk.sort(key=lambda x: self.lengths[x], reverse=True)
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        rng.shuffle(batches)
        return iter(batches)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels=None) -> Dict:
    if labels is None:
        labels = list(range(len(COARSE_LABELS)))
    rep = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=COARSE_LABELS if len(labels) == 3 else None,
        output_dict=True,
        zero_division=0,
    )
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if len(labels) == 3:
        for cname in COARSE_LABELS:
            out[f"{cname}_P"] = float(rep[cname]["precision"])
            out[f"{cname}_R"] = float(rep[cname]["recall"])
            out[f"{cname}_F1"] = float(rep[cname]["f1-score"])
    return out


def _fast_macro_f1_3class(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1s.mean())


def search_oof_bias(
    probs_or_logits: np.ndarray,
    y_true: np.ndarray,
    use_log_probs: bool = True,
    step: float = 0.05,
    span: float = 1.25,
    reg: float = 1.5e-3,
) -> Tuple[np.ndarray, float]:
    """2D 粗细全局搜索 (bias_CR, bias_CNR)，带轻微 L2 正则防边界过拟合，仅在 OOF 上调用。"""
    scores = np.log(np.clip(probs_or_logits, 1e-7, 1.0)) if use_log_probs else probs_or_logits.copy()
    y_int = np.asarray(y_true, dtype=np.int64)
    best_bias = np.zeros(3, dtype=np.float64)
    best_f1 = _fast_macro_f1_3class(y_int, np.argmax(scores, axis=1))
    best_obj = best_f1

    grid = np.arange(-span, span + 1e-9, step)
    for b0 in grid:
        s0 = scores[:, 0] + b0
        s1 = scores[:, 1]
        for b2 in grid:
            s2 = scores[:, 2] + b2
            pred = np.where(s0 >= s1, np.where(s0 >= s2, 0, 2), np.where(s1 >= s2, 1, 2))
            f1 = _fast_macro_f1_3class(y_int, pred)
            obj = f1 - reg * (b0 * b0 + b2 * b2)
            if obj > best_obj + 1e-9:
                best_obj, best_f1 = obj, f1
                best_bias = np.array([b0, 0.0, b2], dtype=np.float64)

    g0 = np.arange(best_bias[0] - step, best_bias[0] + step + 1e-9, 0.01)
    g2 = np.arange(best_bias[2] - step, best_bias[2] + step + 1e-9, 0.01)
    for b0 in g0:
        s0 = scores[:, 0] + b0
        s1 = scores[:, 1]
        for b2 in g2:
            s2 = scores[:, 2] + b2
            pred = np.where(s0 >= s1, np.where(s0 >= s2, 0, 2), np.where(s1 >= s2, 1, 2))
            f1 = _fast_macro_f1_3class(y_int, pred)
            obj = f1 - reg * (b0 * b0 + b2 * b2)
            if obj > best_obj + 1e-9:
                best_obj, best_f1 = obj, f1
                best_bias = np.array([b0, 0.0, b2], dtype=np.float64)

    return best_bias, float(best_f1)


def apply_bias_predict(probs_or_logits: np.ndarray, bias: np.ndarray, use_log_probs: bool = True) -> np.ndarray:
    scores = np.log(np.clip(probs_or_logits, 1e-7, 1.0)) if use_log_probs else probs_or_logits
    return np.argmax(scores + np.asarray(bias), axis=1)


def paired_bootstrap_and_mcnemar(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_new: np.ndarray,
    n_boot: int = 10000,
    seed: int = RANDOM_SEED,
) -> Dict:
    """10,000 次配对 Bootstrap Macro-F1 检验 + 精确 McNemar 准确率检验。"""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_base = np.asarray(pred_base, dtype=np.int64)
    pred_new = np.asarray(pred_new, dtype=np.int64)
    n = len(y_true)

    obs_base = _fast_macro_f1_3class(y_true, pred_base)
    obs_new = _fast_macro_f1_3class(y_true, pred_new)
    obs_diff = obs_new - obs_base

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = _fast_macro_f1_3class(y_true[idx], pred_new[idx]) - _fast_macro_f1_3class(y_true[idx], pred_base[idx])

    p_one_sided = float(np.mean(diffs <= 0.0))
    p_two_sided = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    ci_low, ci_high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    ok_base = pred_base == y_true
    ok_new = pred_new == y_true
    n_rescued = int(np.sum((~ok_base) & ok_new))
    n_broken = int(np.sum(ok_base & (~ok_new)))
    if n_rescued + n_broken > 0:
        mc_p = float(binomtest(n_rescued, n_rescued + n_broken, 0.5, alternative="two-sided").pvalue)
    else:
        mc_p = 1.0

    return {
        "base_macro_f1": round(obs_base, 4),
        "new_macro_f1": round(obs_new, 4),
        "delta_macro_f1": round(obs_diff, 4),
        "bootstrap_ci95": [round(ci_low, 4), round(ci_high, 4)],
        "bootstrap_p_onesided": round(p_one_sided, 5),
        "bootstrap_p_twosided": round(min(1.0, p_two_sided), 5),
        "mcnemar_rescued": n_rescued,
        "mcnemar_broken": n_broken,
        "mcnemar_p_twosided": round(mc_p, 5),
    }


def save_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
