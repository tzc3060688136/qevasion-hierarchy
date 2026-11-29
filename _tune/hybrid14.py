"""最后一搏：TF-IDF + MiniLM + 14 维结构特征（全部标准化）——临时脚本"""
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
    head, a_head = a[:60], a[:40]
    return [np.log1p(len(a)), np.log1p(len(q)), np.log1p(len(a) / max(len(q), 1)),
            len(qc & ac) / len(qc) if qc else 0.0,
            sum(t in NEG for t in head) / len(head) if head else 0.0,
            sum(t in HEDGE for t in head) / len(head) if head else 0.0,
            float(any(t in YESNO for t in q[:3])),
            len(qc & set(a_head)) / len(qc) if qc else 0.0,
            len(qc & ac) / max(len(qc | ac), 1),
            float(bool(a[:1]) and a[0] in {"yes", "yeah", "no", "nope"}),
            float(any(t in {"why", "how"} for t in q[:4])),
            sum(t in {"i", "we", "my", "our", "me", "us"} for t in head) / len(head) if head else 0.0,
            np.log1p(len(row["interview_answer"] or "")), np.log1p(len(row["question"] or ""))]


ds = load_dataset("ailsntua/QEvasion")
tr = ds["train"].to_pandas().reset_index(drop=True)
te = ds["test"].to_pandas().reset_index(drop=True)
cache = np.load(OUT / "qevasion_pair_features.npz")
B_tr, B_te = cache["base_train"], cache["base_test"]
F_tr = np.array([feats(r) for _, r in tr.iterrows()], dtype=np.float32)
F_te = np.array([feats(r) for _, r in te.iterrows()], dtype=np.float32)

url = tr["url"].fillna("").astype(str).str.strip()
title = tr["title"].fillna("").astype(str).str.strip()
g0 = url.mask(url.eq(""), title)
g = g0.mask(g0.eq(""), "row_" + tr.index.astype(str))
y_tr, y_te = tr["clarity_label"].values, te["clarity_label"].values
i_tr, i_va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(tr, y_tr, groups=g))

sc = StandardScaler().fit(F_tr[i_tr])
S_tr, S_te = sc.transform(F_tr), sc.transform(F_te)
X_tr = np.hstack([B_tr, S_tr]).astype(np.float32)
X_te = np.hstack([B_te, S_te]).astype(np.float32)

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)
text = lambda d: ("QUESTION: " + d["question"].fillna("").astype(str)
                  + " [SEP] ANSWER: " + d["interview_answer"].fillna("").astype(str))
T_tr, T_te = vec.fit_transform(text(tr)), vec.transform(text(te))

Z_tr = sparse.hstack([T_tr, sparse.csr_matrix(X_tr)]).tocsr()
Z_te = sparse.hstack([T_te, sparse.csr_matrix(X_te)]).tocsr()
Z_sub, Z_val = Z_tr[i_tr], Z_tr[i_va]
y_sub, y_val = y_tr[i_tr], y_tr[i_va]
counts = pd.Series(y_sub).value_counts()
W = {c: float(np.sqrt(len(y_sub) / (3 * counts[c]))) for c in counts.index}


def apply_bias(s, b, cls):
    return np.array(cls)[np.argmax(s + np.asarray(b), axis=1)]


def search_bias(s, y, cls, step=0.05, span=2.0):
    b = np.zeros(len(cls))
    grid = np.arange(-span, span + 1e-9, step)
    best = f1_score(y, apply_bias(s, b, cls), average="macro", zero_division=0)
    for _ in range(2):
        for k in range(len(cls)):
            if cls[k] == "Ambivalent":
                continue
            keep = b[k]
            for v in grid:
                b[k] = v
                f = f1_score(y, apply_bias(s, b, cls), average="macro", zero_division=0)
                if f > best + 1e-6:
                    best, keep = f, v
            b[k] = keep
    return b, best


rows = []
for C in [0.2, 0.3, 0.5, 1.0]:
    for tag, cw in [("balanced", "balanced"), ("custom", W)]:
        m = LogisticRegression(max_iter=3000, C=C, class_weight=cw, random_state=42).fit(Z_sub, y_sub)
        cls = list(m.classes_)
        b, vf1 = search_bias(m.decision_function(Z_val), y_val, cls)
        m2 = LogisticRegression(max_iter=3000, C=C, class_weight=cw, random_state=42).fit(Z_tr, y_tr)
        p = apply_bias(m2.decision_function(Z_te), b, list(m2.classes_))
        rep = pd.DataFrame(classification_report(y_te, p, labels=LABELS, output_dict=True, zero_division=0)).T
        rows.append({"C": C, "cw": tag, "val_f1": round(vf1, 4),
                     "test_acc": round(accuracy_score(y_te, p), 4),
                     "test_f1": round(f1_score(y_te, p, average="macro", zero_division=0), 4),
                     "CNR_f1": round(rep.loc["Clear Non-Reply", "f1-score"], 4),
                     "CR_f1": round(rep.loc["Clear Reply", "f1-score"], 4)})
        print(rows[-1])

df = pd.DataFrame(rows)
df.to_csv(OUT / "tune/hybrid14.csv", index=False, encoding="utf-8-sig")
print("\n" + df.to_string(index=False))
print("目标：0.6494 / 0.5294 / CNR 0.3478")
json.dump(rows, open(OUT / "tune/hybrid14.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
