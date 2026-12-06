"""公共基础设施：数据加载、结构化长上下文首尾截断、统一 5 折分组划分与评估工具。

全部实验严格遵守零泄漏协议：
1. 统一按 url（缺省回退 title）做 5 折 GroupKFold；
2. 严禁使用任何测试集缺失字段（president/title/date/gpt3.5_*）及测试集 annotator1/2/3 作为输入；
3. 所有超参、融合权重、温度与类别偏置仅在 5 折 OOF（Out-Of-Fold）上拟合，测试集仅推理一次。
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

# 默认开启国内镜像，如在海外或离线环境可由外部环境变量覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

RANDOM_SEED = 42
COARSE_LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
COARSE2ID = {c: i for i, c in enumerate(COARSE_LABELS)}
ID2COARSE = {i: c for i, c in enumerate(COARSE_LABELS)}

# 按训练集频次固定的 9 类细粒度回避策略顺序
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

# 严格 9 -> 3 树映射（已在训练集 3448/3448 零越界验证）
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
        ci = COARSE2ID[FINE_TO_COARSE[fname]]
        M[fi, ci] = 1.0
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
    """RTX 4090 / Ampere+ 优先使用 bfloat16，彻底避免 DeBERTa-v3 在 fp16 下的 NaN 梯度溢出。"""
    if not torch.cuda.is_available():
        return None, "fp32-cpu"
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, "bf16"
    return None, "fp32-gpu-safe"


def resolve_model_name(model_name: str, local_model_root: Optional[str] = None) -> str:
    """若提供了离线本地权重目录且对应子目录存在，优先返回本地路径。"""
    if local_model_root:
        root = Path(local_model_root)
        candidates = [
            root / model_name.replace("/", "__"),
            root / model_name.split("/")[-1],
            root / model_name,
        ]
        for c in candidates:
            if c.exists() and (c / "config.json").exists():
                print(f"[OFFLINE MODEL] {model_name} -> {c}")
                return str(c)
    return model_name


def load_tokenizer_safe(model_src: str):
    """优先加载 Fast 分词器，若缺 sentencepiece/protobuf/tiktoken 转换依赖则自动回退慢速版。"""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_src, use_fast=True)
    except Exception as exc:
        print(f"[WARN] Fast tokenizer 加载失败 ({exc})，自动回退 use_fast=False")
        return AutoTokenizer.from_pretrained(model_src, use_fast=False)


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


def load_qevasion_splits(local_dataset_dir: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """加载 QEvasion train/test，并生成严格一致的 5 折 GroupKFold 折号数组。"""
    if local_dataset_dir and Path(local_dataset_dir).exists():
        from datasets import load_from_disk
        ds = load_from_disk(local_dataset_dir)
    else:
        ds = load_dataset("ailsntua/QEvasion")

    train_df = ds["train"].to_pandas().reset_index(drop=True)
    test_df = ds["test"].to_pandas().reset_index(drop=True)

    # 校验粗细标签映射 0 越界
    mapped = train_df["evasion_label"].map(FINE_TO_COARSE)
    n_viol = int((mapped != train_df["clarity_label"]).sum())
    assert n_viol == 0, f"Tree mapping violation detected: {n_viol}"

    train_df["y3"] = train_df["clarity_label"].map(COARSE2ID).astype(int)
    train_df["y9"] = train_df["evasion_label"].map(FINE2ID).astype(int)
    test_df["y3"] = test_df["clarity_label"].map(COARSE2ID).astype(int)

    # 仅用于事后评估细粒度头，绝不进入模型输入
    def majority_fine(row):
        votes = [clean_text(row.get(k, "")) for k in ("annotator1", "annotator2", "annotator3")]
        votes = [v for v in votes if v in FINE2ID]
        if not votes:
            return -1
        vals, cnts = np.unique(votes, return_counts=True)
        return FINE2ID[vals[np.argmax(cnts)]]

    test_df["y9_majority"] = [majority_fine(r) for _, r in test_df.iterrows()]

    groups = make_groups(train_df)
    gkf = GroupKFold(n_splits=5)
    folds = np.zeros(len(train_df), dtype=int)
    for f_idx, (_, val_idx) in enumerate(gkf.split(train_df, train_df["y3"].values, groups)):
        folds[val_idx] = f_idx

    return train_df, test_df, folds


def build_text_pair(row: pd.Series, use_rich_context: bool = True) -> Tuple[str, str]:
    """构造输入文本对 (text_a, text_b)。

    use_rich_context=True 时利用 train/test 均 100% 非空的 interview_question 及问句类型标志，
    提供记者当场完整发问上下文，显著减少子问题切分造成的信息缺失。
    """
    q = clean_text(row["question"])
    a = clean_text(row["interview_answer"])
    if not use_rich_context:
        return f"Question: {q}", f"Answer: {a}"

    iq = clean_text(row.get("interview_question", ""))
    flags = []
    if bool(row.get("affirmative_questions", False)):
        flags.append("yes/no question")
    if bool(row.get("multiple_questions", False)):
        flags.append("multi-part question")
    if bool(row.get("inaudible", False)):
        flags.append("contains inaudible transcript")
    flag_str = ", ".join(flags) if flags else "single direct question"

    # 若完整原问与子问题内容几乎相同，则不重复拼接浪费 token 预算
    if iq and iq.lower() != q.lower() and q.lower() not in iq.lower()[: len(q) + 15]:
        text_a = f"Target Question: {q} | Question Type: {flag_str} | Full Interview Question: {iq}"
    elif iq and len(iq) > len(q) + 25:
        text_a = f"Target Question: {q} | Question Type: {flag_str} | Full Interview Question: {iq}"
    else:
        text_a = f"Target Question: {q} | Question Type: {flag_str}"

    return text_a, f"Interview Answer: {a}"


def encode_head_tail_pair(
    tokenizer,
    text_a: str,
    text_b: str,
    max_length: int = 640,
    max_a_tokens: int = 180,
    head_ratio: float = 0.45,
) -> Dict[str, List[int]]:
    """对 (text_a, text_b) 执行问题优先保留 + 长回答首尾保留（Head + Tail）编码。

    长政治访谈回答的直接回应或明确拒答常出现在开头或结尾，
    Head+Tail 截断能避免常规 only_second 截断丢弃结尾拒答句。
    """
    ids_a = tokenizer.encode(text_a, add_special_tokens=False)
    ids_b = tokenizer.encode(text_b, add_special_tokens=False)

    # 预留特殊符号位（BERT/DeBERTa/ELECTRA 用 3 个；RoBERTa 用 4 个）
    try:
        num_special = tokenizer.num_special_tokens_to_add(pair=True)
    except Exception:
        num_special = 4
    budget = max_length - num_special

    # 问题侧若超过上限也采用首尾保留（前 70% 保留目标子问题，后 30% 保留原问尾句）
    if len(ids_a) > max_a_tokens:
        a_head = int(max_a_tokens * 0.7)
        a_tail = max_a_tokens - a_head
        ids_a = ids_a[:a_head] + ids_a[-a_tail:]

    budget_b = max(64, budget - len(ids_a))
    if len(ids_b) > budget_b:
        b_head = int(budget_b * head_ratio)
        b_tail = budget_b - b_head
        ids_b = ids_b[:b_head] + ids_b[-b_tail:]

    # 同时兼容 transformers 4.x 与 5.x（5.x 移除了 prepare_for_model）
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

    enc = {
        "input_ids": list(input_ids),
        "attention_mask": [1] * len(input_ids),
    }
    if token_type_ids is not None and len(token_type_ids) == len(input_ids):
        enc["token_type_ids"] = list(token_type_ids)

    # 极端情况安全裁剪至 max_length
    if len(enc["input_ids"]) > max_length:
        for k in ("input_ids", "attention_mask", "token_type_ids"):
            if k in enc and enc[k] is not None:
                enc[k] = enc[k][:max_length]
    return enc


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, labels=None) -> Dict:
    if labels is None:
        labels = list(range(len(COARSE_LABELS)))
    rep = classification_report(
        y_true, y_pred, labels=labels, target_names=COARSE_LABELS if len(labels) == 3 else None,
        output_dict=True, zero_division=0,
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
    """使用单次 np.bincount 高速计算 3 分类 Macro-F1，用于 OOF 2D 全局搜索。"""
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
    reg: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    """在 OOF 概率/对数概率上执行 2D 粗细全局搜索 (bias_CR, bias_CNR)，最大化 Macro-F1。

    固定 Ambivalent（索引 1）偏置为 0 消除平移自由度；加入微弱 L2 正则 reg 避免过拟合边界噪声；
    仅在训练集 5 折 OOF 上搜索，绝不碰测试集。
    """
    scores = np.log(np.clip(probs_or_logits, 1e-7, 1.0)) if use_log_probs else probs_or_logits.copy()
    y_int = np.asarray(y_true, dtype=np.int64)

    best_bias = np.zeros(3, dtype=np.float64)
    best_f1 = _fast_macro_f1_3class(y_int, np.argmax(scores, axis=1))
    best_obj = best_f1

    # 第一阶段：全 2D 网格全局扫描（约 2600 点，耗时 <20ms）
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
                best_obj = obj
                best_f1 = f1
                best_bias = np.array([b0, 0.0, b2], dtype=np.float64)

    # 第二阶段：局部 0.01 精细搜索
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
                best_obj = obj
                best_f1 = f1
                best_bias = np.array([b0, 0.0, b2], dtype=np.float64)

    return best_bias, float(best_f1)


def apply_bias_predict(probs_or_logits: np.ndarray, bias: np.ndarray, use_log_probs: bool = True) -> np.ndarray:
    scores = np.log(np.clip(probs_or_logits, 1e-7, 1.0)) if use_log_probs else probs_or_logits
    return np.argmax(scores + np.asarray(bias), axis=1)


def save_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
