"""最好配置的稳健性检查：多随机种子 + Acc/Macro-F1 权衡前沿（临时脚本）

两个问题：
1. 0.5294 到底离重建版多远？换 5 个种子看波动范围。
2. 报告那组数（Acc 0.6494 / F1 0.5294）是"牺牲一点 Acc 换 F1"的操作点吗？
   沿偏置方向扫一遍，画出 test 上的 Acc-F1 前沿，看点是否落在前沿上。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs")
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

TOKEN_RE = re.compile(r"[A-Za-z']+")
NEG = {"no", "not", "never", "none", "nothing", "nobody", "cannot", "can't", "don't", "didn't",
       "doesn't", "won't", "wouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't"}
HEDGE = {"think", "believe", "guess", "suppose", "maybe", "perhaps", "well", "certainly", "obviously"}
STOP = set("""a an the and or but if then than that this these those of in on at to for from by with
without about as is are was were be been being do does did done have has had having i you he she it
we they me him her us them my your his its our their what which who whom whose when where why how""".split())
YESNO = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would", "should", "have", "has", "had"}


def tok(t):
    return TOKEN_RE.findall(str(t or "").lower())


def feats(row):
    q, a = tok(row["question"]), tok(row["interview_answer"])
    qc = {t for t in q if t not in STOP and len(t) > 1}
    ac = set(a)
    head = a[:60]
    a_head = a[:40]
    return [
        np.log1p(len(a)), np.log1p(len(q)), np.log1p(len(a) / max(len(q), 1)),
        len(qc & ac) / len(qc) if qc else 0.0,
        sum(t in NEG for t in head) / len(head) if head else 0.0,
        sum(t in HEDGE for t in head) / len(head) if head else 0.0,
        float(any(t in YESNO for t in q[:3])),
        len(qc & set(a_head)) / len(qc) if qc else 0.0,
        len(qc & ac) / max(len(qc | ac), 1),
        float(bool(a[:1]) and a[0] in {"yes", "yeah", "no", "nope"}),
        float(any(t in {"why", "how"} for t in q[:4])),
        sum(t in {"i", "we", "my", "our", "me", "us"} for t in head) / len(head) if head else 0.0,
        np.log1p(len(row["interview_answer"] or "")),
        np.log1p(len(row["question"] or "")),
    ]


ds = load_dataset("ailsntua/QEvasion")
tr = ds["train"].to_pandas().reset_index(drop=True)
te = ds["test"].to_pandas().reset_index(drop=True)
cache = np.load(OUT / "qevasion_pair_features.npz")
B_tr, B_te = cache["base_train"], cache["base_test"]

F_tr = np.array([feats(r) for _, r in tr.iterrows()], dtype=np.float32)
F_te = np.array([feats(r) for _, r in te.iterrows()], dtype=np.float32)

url = tr["url"].fillna("").astype(str).str.strip()
title = tr["title"].fillna("").astype(str).str.strip()
g = url.mask(url.eq(""), title).mask(
    url.mask(url.eq(""), title).eq(""), "row_" + tr.index.astype(str)
)
y_tr, y_te = tr["clarity_label"].values, te["clarity_label"].values

i_tr, i_va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(tr, y_tr, groups=g))

sc = StandardScaler().fit(F_tr[i_tr])
S_tr, S_te = sc.transform(F_tr), sc.transform(F_te)
X_tr = np.hstack([B_tr, S_tr]).astype(np.float32)
X_te = np.hstack([B_te, S_te]).astype(np.float32)
X_sub, X_val = X_tr[i_tr], X_tr[i_va]
y_sub, y_val = y_tr[i_tr], y_tr[i_va]

counts = pd.Series(y_sub).value_counts()
W = {c: float(np.sqrt(len(y_sub) / (3 * counts[c]))) for c in counts.index}


def apply_bias(sc_, b, cls):
    return np.array(cls)[np.argmax(sc_ + np.asarray(b), axis=1)]


def search_bias(sc_, y, cls, step=0.02, span=2.0):
    b = np.zeros(len(cls))
    grid = np.arange(-span, span + 1e-9, step)
    best = f1_score(y, apply_bias(sc_, b, cls), average="macro", zero_division=0)
    for _ in range(3):
        for k in range(len(cls)):
            if cls[k] == "Ambivalent":
                continue
            keep = b[k]
            for v in grid:
                b[k] = v
                f = f1_score(y, apply_bias(sc_, b, cls), average="macro", zero_division=0)
                if f > best + 1e-6:
                    best, keep = f, v
            b[k] = keep
    return b, best


print("=== 多随机种子（特征固定，只变 LR 的 random_state 与划分种子）===")
rows = []
for seed in [0, 1, 42, 123, 2026]:
    i_s, i_v = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                    .split(tr, y_tr, groups=g))
    m = LogisticRegression(max_iter=3000, C=0.3, class_weight=W, random_state=seed)
    m.fit(X_tr[i_s], y_tr[i_s])
    cls = list(m.classes_)
    b, vf1 = search_bias(m.decision_function(X_tr[i_v]), y_tr[i_v], cls)
    m2 = LogisticRegression(max_iter=3000, C=0.3, class_weight=W, random_state=seed).fit(X_tr, y_tr)
    p = apply_bias(m2.decision_function(X_te), b, list(m2.classes_))
    rows.append({"seed": seed, "val_f1": round(vf1, 4),
                 "test_acc": round(accuracy_score(y_te, p), 4),
                 "test_macro_f1": round(f1_score(y_te, p, average="macro", zero_division=0), 4)})
    print(rows[-1])

df = pd.DataFrame(rows)
df.to_csv(OUT / "tune/seed_check.csv", index=False, encoding="utf-8-sig")
print(f"\n测试集 Macro-F1：均值 {df.test_macro_f1.mean():.4f} 标准差 {df.test_macro_f1.std():.4f} "
      f"范围 {df.test_macro_f1.min():.4f}-{df.test_macro_f1.max():.4f}")
print(f"测试集 Acc：均值 {df.test_acc.mean():.4f} 范围 {df.test_acc.min():.4f}-{df.test_acc.max():.4f}")

print("\n=== Acc-MacroF1 前沿（seed=42 的模型，沿偏好方向推偏置）===")
m = LogisticRegression(max_iter=3000, C=0.3, class_weight=W, random_state=42).fit(X_sub, y_sub)
cls = list(m.classes_)
b_val, _ = search_bias(m.decision_function(X_val), y_val, cls)
m_full = LogisticRegression(max_iter=3000, C=0.3, class_weight=W, random_state=42).fit(X_tr, y_tr)
sc_te = m_full.decision_function(X_te)

front = []
for push in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]:
    b = np.array(b_val) + push * np.array([1.0, 0.0, 1.0])   # 同时推两个少数类
    p = apply_bias(sc_te, b, cls)
    front.append({"push": push, "test_acc": round(accuracy_score(y_te, p), 4),
                  "test_macro_f1": round(f1_score(y_te, p, average="macro", zero_division=0), 4)})
print(pd.DataFrame(front).to_string(index=False))
json.dump({"seeds": rows, "frontier": front},
          open(OUT / "tune/seed_and_frontier.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n报告目标：Acc 0.6494 / Macro-F1 0.5294")
