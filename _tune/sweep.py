"""改进模型的参数扫描（临时脚本，不属于交付件）

目的：判断报告表3/表4 的 0.6494 / 0.5294 是否能在"1536 句对 + 7 结构特征
+ 少数类权重 + 偏置"这个框架内达到，以及需要什么条件。

扫描维度：
    * 结构特征组：报告那 7 维 / 只留 3 维 / 扩到 14 维
    * 是否对结构特征做标准化（不标准化时 7 个小量纲特征会被 1536 维淹没）
    * 正则强度 C：0.3 / 1 / 3 / 10
    * class_weight：balanced / None / 自定义

选择规则：只看验证集（分组划分）Macro-F1 选配置，测试集只做最后评测。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs")
RES = Path("outputs/tune")
RES.mkdir(parents=True, exist_ok=True)

LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
TOKEN_RE = re.compile(r"[A-Za-z']+")
NEG = {"no", "not", "never", "none", "nothing", "nobody", "cannot", "can't", "don't",
       "didn't", "doesn't", "won't", "wouldn't", "isn't", "aren't", "wasn't", "weren't",
       "haven't", "hasn't", "hadn't", "shouldn't", "couldn't"}
HEDGE = {"think", "believe", "guess", "suppose", "maybe", "perhaps", "well", "certainly",
         "obviously", "clearly", "actually", "basically", "frankly"}
STOP = set("""a an the and or but if then than that this these those of in on at to for from by
with without about as is are was were be been being do does did done have has had having i you
he she it we they me him her us them my your his its our their what which who whom whose when
where why how there here so such very just also too not no nor can could will would shall
should may might must""".split())
YESNO = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would",
         "should", "have", "has", "had"}


def tok(t):
    return TOKEN_RE.findall(str(t or "").lower())


def content(t):
    return [x for x in tok(t) if x not in STOP and len(x) > 1]


def feats(row, extra=True):
    q, a = tok(row["question"]), tok(row["interview_answer"])
    nq, na = len(q), len(a)
    qc, ac = set(content(row["question"])), set(content(row["interview_answer"]))
    cov = len(qc & ac) / len(qc) if qc else 0.0
    head = a[:60]
    neg = sum(t in NEG for t in head) / len(head) if head else 0.0
    hed = sum(t in HEDGE for t in head) / len(head) if head else 0.0
    yesno = 1.0 if any(t in YESNO for t in q[:3]) else 0.0

    base = [np.log1p(na), np.log1p(nq), np.log1p(na / max(nq, 1)), cov, neg, hed, yesno]
    if not extra:
        return base

    a_head = a[:40]
    cov_head = len(qc & set(a_head)) / len(qc) if qc else 0.0
    jac = len(qc & ac) / max(len(qc | ac), 1)
    starts_yes = 1.0 if a[:1] and a[0] in {"yes", "yeah", "no", "nope"} else 0.0
    q_whyhow = 1.0 if any(t in {"why", "how"} for t in q[:4]) else 0.0
    first_person = sum(t in {"i", "we", "my", "our", "me", "us"} for t in head) / len(head) if head else 0.0
    return base + [cov_head, jac, starts_yes, q_whyhow, first_person,
                   np.log1p(len(row["interview_answer"] or "")), np.log1p(len(row["question"] or ""))]


ds = load_dataset("ailsntua/QEvasion")
tr = ds["train"].to_pandas().reset_index(drop=True)
te = ds["test"].to_pandas().reset_index(drop=True)
cache = np.load(OUT / "qevasion_pair_features.npz")
base_tr, base_te = cache["base_train"], cache["base_test"]

F14_TR = np.array([feats(r) for _, r in tr.iterrows()], dtype=np.float32)
F14_TE = np.array([feats(r) for _, r in te.iterrows()], dtype=np.float32)
print("结构特征", F14_TR.shape, "句对特征", base_tr.shape)

url = tr["url"].fillna("").astype(str).str.strip()
title = tr["title"].fillna("").astype(str).str.strip()
g = url.mask(url.eq(""), title)
g = g.mask(g.eq(""), "row_" + tr.index.astype(str))
idx_tr, idx_va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                      .split(tr, tr["clarity_label"], groups=g))

y_tr, y_te = tr["clarity_label"].values, te["clarity_label"].values
y_sub, y_val = y_tr[idx_tr], y_tr[idx_va]


def apply_bias(scores, bias, classes):
    return np.array(classes)[np.argmax(scores + np.asarray(bias), axis=1)]


def search_bias(scores, y_true, classes, step=0.05, span=2.0):
    bias = np.zeros(len(classes))
    grid = np.arange(-span, span + 1e-9, step)
    best = f1_score(y_true, apply_bias(scores, bias, classes), average="macro", zero_division=0)
    for _ in range(2):
        for k in range(len(classes)):
            if classes[k] == "Ambivalent":
                continue
            keep = bias[k]
            for v in grid:
                bias[k] = v
                f = f1_score(y_true, apply_bias(scores, bias, classes), average="macro", zero_division=0)
                if f > best + 1e-6:
                    best, keep = f, v
            bias[k] = keep
    return bias, best


feature_sets = {"7维": slice(0, 7), "3维": slice(0, 3), "14维": slice(0, 14)}
rows = []
for fname, sl in feature_sets.items():
    for scale in [False, True]:
        if scale:
            sc = StandardScaler().fit(F14_TR[idx_tr][:, sl])
            S_tr, S_te, S_va = sc.transform(F14_TR[:, sl]), sc.transform(F14_TE[:, sl]), sc.transform(F14_TR[idx_va][:, sl])
        else:
            S_tr, S_te, S_va = F14_TR[:, sl], F14_TE[:, sl], F14_TR[idx_va][:, sl]

        X_tr = np.hstack([base_tr, S_tr]).astype(np.float32)
        X_te = np.hstack([base_te, S_te]).astype(np.float32)
        X_sub, X_val = X_tr[idx_tr], np.hstack([base_tr[idx_va], S_va]).astype(np.float32)

        for C in [0.3, 1.0, 3.0, 10.0]:
            for cw in ["balanced", None, "custom"]:
                if cw == "custom":
                    counts = pd.Series(y_sub).value_counts()
                    weight = {c: float(np.sqrt(len(y_sub) / (3 * counts[c]))) for c in counts.index}
                else:
                    weight = cw
                m = LogisticRegression(max_iter=3000, C=C, class_weight=weight, random_state=42)
                m.fit(X_sub, y_sub)
                classes = list(m.classes_)
                bias, val_f1 = search_bias(m.decision_function(X_val), y_val, classes)
                rows.append({"feat": fname, "scale": scale, "C": C, "cw": cw,
                             "val_macro_f1": round(val_f1, 4), "bias": np.round(bias, 2).tolist()})
                print(f"{fname:>4} scale={scale!s:5} C={C:<4} cw={str(cw):<8} valF1={val_f1:.4f}")

df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
df.to_csv(RES / "sweep_val.csv", index=False, encoding="utf-8-sig")
print("\n=== 验证集前 8 ===")
print(df.head(8).to_string(index=False))

# 前 5 个配置在全训练集重训，看测试集
print("\n=== 测试集复核（前 5）===")
final = []
for _, r in df.head(5).iterrows():
    sl = feature_sets[r["feat"]]
    if r["scale"]:
        sc = StandardScaler().fit(F14_TR[idx_tr][:, sl])
        S_tr, S_te = sc.transform(F14_TR[:, sl]), sc.transform(F14_TE[:, sl])
    else:
        S_tr, S_te = F14_TR[:, sl], F14_TE[:, sl]
    X_tr = np.hstack([base_tr, S_tr]).astype(np.float32)
    X_te = np.hstack([base_te, S_te]).astype(np.float32)
    if r["cw"] == "custom":
        counts = pd.Series(y_tr).value_counts()
        weight = {c: float(np.sqrt(len(y_tr) / (3 * counts[c]))) for c in counts.index}
    else:
        weight = None if r["cw"] == "None" or r["cw"] is None else r["cw"]
    m = LogisticRegression(max_iter=3000, C=r["C"], class_weight=weight, random_state=42).fit(X_tr, y_tr)
    classes = list(m.classes_)
    pred = apply_bias(m.decision_function(X_te), np.array(r["bias"]), classes)
    rep = pd.DataFrame(
        classification_report(y_te, pred, labels=LABELS, output_dict=True, zero_division=0)
    ).T
    final.append({"feat": r["feat"], "scale": r["scale"], "C": r["C"], "cw": r["cw"],
                  "val_f1": r["val_macro_f1"],
                  "test_acc": round(accuracy_score(y_te, pred), 4),
                  "test_macro_f1": round(f1_score(y_te, pred, average="macro", zero_division=0), 4),
                  "CNR_f1": round(rep.loc["Clear Non-Reply", "f1-score"], 4),
                  "CR_f1": round(rep.loc["Clear Reply", "f1-score"], 4),
                  "A_f1": round(rep.loc["Ambivalent", "f1-score"], 4)})
    print(json.dumps(final[-1], ensure_ascii=False))

pd.DataFrame(final).to_csv(RES / "sweep_test.csv", index=False, encoding="utf-8-sig")
print("\n目标值：test_acc 0.6494 / test_macro_f1 0.5294 / CNR_f1 0.3478")
