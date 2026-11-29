import numpy as np, pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score
from sentence_transformers import SentenceTransformer

ds = load_dataset("ailsntua/QEvasion"); tr = ds["train"].to_pandas().reset_index(drop=True)

def grp(df):
    u = df["url"].fillna("").astype(str).str.strip()
    t = df["title"].fillna("").astype(str).str.strip()
    x = u.mask(u.eq(""), t)
    return x.mask(x.eq(""), "row_" + df.index.astype(str))

g = grp(tr); y = tr["clarity_label"]
sub, val = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(tr, y, groups=g))
st, sv = tr.iloc[sub].reset_index(drop=True), tr.iloc[val].reset_index(drop=True)
print(f"subtrain {len(st)} / valid {len(sv)}")

txt = lambda d: ("QUESTION: " + d["question"].fillna("") + " [SEP] ANSWER: " + d["interview_answer"].fillna("")).tolist()

m = make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2, max_features=200000),
                  LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
m.fit(txt(st), st["clarity_label"]); ptf = m.predict(txt(sv))

enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); enc.max_seq_length = 256
def emb(d):
    q = enc.encode(d["question"].fillna("").astype(str).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    a = enc.encode(d["interview_answer"].fillna("").astype(str).tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return np.hstack([q, a, np.abs(q-a), q*a])
Es, Ev = emb(st), emb(sv)
lr = LogisticRegression(max_iter=2000, random_state=42).fit(Es, st["clarity_label"]); pst = lr.predict(Ev)

sv["tf"], sv["st"] = ptf, pst
print("\n按总统分组（验证集）:")
for p, d in sv.groupby("president"):
    print(f"  {p:<16} n={len(d):<4} TFIDF {accuracy_score(d.clarity_label,d.tf):.3f}/F1 {f1_score(d.clarity_label,d.tf,average='macro'):.3f}   MiniLM {accuracy_score(d.clarity_label,d.st):.3f}/F1 {f1_score(d.clarity_label,d.st,average='macro'):.3f}")
print(f"  {'全体':<16} n={len(sv):<4} TFIDF {accuracy_score(sv.clarity_label,sv.tf):.3f}/F1 {f1_score(sv.clarity_label,sv.tf,average='macro'):.3f}   MiniLM {accuracy_score(sv.clarity_label,sv.st):.3f}/F1 {f1_score(sv.clarity_label,sv.st,average='macro'):.3f}")
