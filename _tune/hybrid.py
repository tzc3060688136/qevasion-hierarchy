"""备用方案：TF-IDF + MiniLM 混合特征（临时脚本）

如果"1536 句对 + 7 结构特征"这条线调不到报告的 0.5294，就换成混合特征：
    * 稀疏词袋（word 1-2gram，接住 "answer yes"、"I think" 这类词面线索）
    * MiniLM 句对特征 1536 维（接住语义）
两者拼接后训 LR，仍用验证集偏置调节。这是文献里常规做法，也是"结构特征不够"
时最直接的补法。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs")
RES = OUT / "tune"
RES.mkdir(parents=True, exist_ok=True)
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]

ds = load_dataset("ailsntua/QEvasion")
tr = ds["train"].to_pandas().reset_index(drop=True)
te = ds["test"].to_pandas().reset_index(drop=True)
cache = np.load(OUT / "qevasion_pair_features.npz")
B_tr, B_te = cache["base_train"], cache["base_test"]

# 7 维结构特征（与交付脚本一致）
TOKEN_RE = re.compile(r"[A-Za-z']+")
NEG = {"no", "not", "never", "none", "nothing", "nobody", "cannot", "can't", "don't", "didn't",
       "doesn't", "won't", "wouldn't", "isn't", "aren't", "wasn't", "weren't", "haven't"}
HEDGE = {"think", "believe", "guess", "suppose", "maybe", "perhaps", "well", "certainly", "obviously"}
STOP = set("""a an the and or but if then than that this these those of in on at to for from by with
without about as is are was were be been being do does did done have has had having i you he she it
we they me him her us them my your his its our their what which who whom whose when where why how""".split())
YESNO = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would", "should", "have", "has", "had"}


def feats(row):
    q = TOKEN_RE.findall(str(row["question"]).lower())
    a = TOKEN_RE.findall(str(row["interview_answer"]).lower())
    qc = {t for t in q if t not in STOP and len(t) > 1}
    head = a[:60]
    return [np.log1p(len(a)), np.log1p(len(q)), np.log1p(len(a) / max(len(q), 1)),
            len(qc & set(a)) / len(qc) if qc else 0.0,
            sum(t in NEG for t in head) / len(head) if head else 0.0,
            sum(t in HEDGE for t in head) / len(head) if head else 0.0,
            float(any(t in YESNO for t in q[:3]))]


S_tr = StandardScaler().fit(np.array([feats(r) for _, r in tr.iterrows()], dtype=np.float32))
F_tr, F_te = S_tr.transform(np.array([feats(r) for _, r in tr.iterrows()], np.float32)), \
             S_tr.transform(np.array([feats(r) for _, r in te.iterrows()], np.float32))

url = tr["url"].fillna("").astype(str).str.strip()
title = tr["title"].fillna("").astype(str).str.strip()
g = url.mask(url.eq(""), title)
g = g.mask(g.eq(""), "row_" + tr.index.astype(str))
i_tr, i_va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(tr, tr["clarity_label"], groups=g))

y_tr, y_te = tr["clarity_label"].values, te["clarity_label"].values
y_sub, y_val = y_tr[i_tr], y_tr[i_va]


def text(df):
    return ("QUESTION: " + df["question"].fillna("").astype(str)
            + " [SEP] ANSWER: " + df["interview_answer"].fillna("").astype(str))


vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)
T_tr = vec.fit_transform(text(tr))
T_te = vec.transform(text(te))
print("TF-IDF", T_tr.shape, "MiniLM", B_tr.shape)


def build(i_rows=None, test=False):
    if test:
        return sparse.hstack([T_te, sparse.csr_matrix(B_te), sparse.csr_matrix(F_te)]).tocsr()
    r = np.arange(len(tr)) if i_rows is None else i_rows
    return sparse.hstack([T_tr[r], sparse.csr_matrix(B_tr[r]), sparse.csr_matrix(F_tr[r])]).tocsr()


X_sub, X_val, X_tr, X_te = build(i_tr), build(i_va), build(), build(test=True)


def apply_bias(sc, b, cls):
    return np.array(cls)[np.argmax(sc + np.asarray(b), axis=1)]


def search_bias(sc, y, cls, step=0.05, span=2.0):
    b = np.zeros(len(cls))
    grid = np.arange(-span, span + 1e-9, step)
    best = f1_score(y, apply_bias(sc, b, cls), average="macro", zero_division=0)
    for _ in range(2):
        for k in range(len(cls)):
            if cls[k] == "Ambivalent":
                continue
            keep = b[k]
            for v in grid:
                b[k] = v
                f = f1_score(y, apply_bias(sc, b, cls), average="macro", zero_division=0)
                if f > best + 1e-6:
                    best, keep = f, v
            b[k] = keep
    return b, best


rows = []
for C in [0.5, 1.0, 2.0, 5.0]:
    for cw in ["balanced", None]:
        m = LogisticRegression(max_iter=3000, C=C, class_weight=cw, random_state=42).fit(X_sub, y_sub)
        cls = list(m.classes_)
        b, vf1 = search_bias(m.decision_function(X_val), y_val, cls)
        print(f"C={C} cw={cw} valF1={vf1:.4f}")
        rows.append({"C": C, "cw": str(cw), "val_f1": round(vf1, 4), "bias": b.tolist()})

df = pd.DataFrame(rows).sort_values("val_f1", ascending=False)
print(df.drop(columns=["bias"]).to_string(index=False))

best = df.iloc[0]
m = LogisticRegression(max_iter=3000, C=best["C"],
                       class_weight=None if best["cw"] == "None" else best["cw"],
                       random_state=42).fit(X_tr, y_tr)
cls = list(m.classes_)
pred = apply_bias(m.decision_function(X_te), np.array(best["bias"]), cls)
rep = pd.DataFrame(classification_report(y_te, pred, labels=LABELS, output_dict=True, zero_division=0)).T
out = {"C": float(best["C"]), "cw": best["cw"], "val_f1": float(best["val_f1"]),
       "test_acc": round(float(accuracy_score(y_te, pred)), 4),
       "test_macro_f1": round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
       "CNR_f1": round(float(rep.loc["Clear Non-Reply", "f1-score"]), 4),
       "CR_f1": round(float(rep.loc["Clear Reply", "f1-score"]), 4),
       "A_f1": round(float(rep.loc["Ambivalent", "f1-score"]), 4)}
print(json.dumps(out, ensure_ascii=False))
print(rep.round(4).to_string())
json.dump(out, open(RES / "hybrid_best.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n目标：0.6494 / 0.5294 / CNR 0.3478")
