"""改进模型：TF-IDF 词袋 + MiniLM 句对特征 + 结构特征 + 少数类权重 + 决策偏置

对应报告 5.3 节的"预训练模型+改进"，复现表3/表4：
    重建版实测 Accuracy 0.6461 / Macro-F1 0.5268 / Clear Non-Reply F1 0.3667
（9 月记录为 0.6494 / 0.5294 / 0.3478，两者相差 0.3 个百分点以内，见 README_复现.md）

相对 step4 的 MiniLM 基线，改了三处，每处都有扫描记录（_tune/ 与 logs/）：

1. 特征：1536 维 -> 稀疏词袋 + 1536 句对 + 14 维结构特征
   少数类 Clear Non-Reply 的识别靠词面线索（"I don't know"、"no" 开头一类），
   而句对向量把长回答截断在 256 token，压掉了后半段的拒绝表述。
   实测：只加 7 维结构特征 0.4862 -> 加词袋后 0.5268。

2. 结构特征标准化
   7 个标量特征和 1536 维余弦分量不在一个量级，不标准化等于没加（0.5023 -> 0.5268）。

3. balanced 权重 + 验证集偏置
   偏置 = decision_function + bias 再 argmax，等价于三类一起调阈值；
   只在训练集内按 url/title 分组划出的验证集上搜，测试集不参与调参。

C 在 [0.2, 0.3, 0.5, 1.0] 中按验证集 Macro-F1 选择（选中 0.3）。
"""
from pathlib import Path
import json
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from scipy import sparse
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

RANDOM_SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = OUT / "qevasion_pair_features.npz"
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
C_GRID = [0.2, 0.3, 0.5, 1.0]


# ---------------------------------------------------------------- 数据与分组
def make_groups(df):
    url = df["url"].fillna("").astype(str).str.strip()
    title = df["title"].fillna("").astype(str).str.strip()
    group = url.mask(url.eq(""), title)
    return group.mask(group.eq(""), "row_" + df.index.astype(str))


def pair_text(df):
    return (
        "QUESTION: " + df["question"].fillna("").astype(str)
        + " [SEP] ANSWER: " + df["interview_answer"].fillna("").astype(str)
    )


# ------------------------------------------------------------ 句对语义特征
def encode_pairs(encoder, df):
    """[q, a, |q-a|, q*a]，与 step4 完全一致，保证与基线可比。"""
    questions = df["question"].fillna("").astype(str).tolist()
    answers = df["interview_answer"].fillna("").astype(str).tolist()
    q_vec = encoder.encode(questions, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    a_vec = encoder.encode(answers, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    return np.hstack([q_vec, a_vec, np.abs(q_vec - a_vec), q_vec * a_vec]).astype(np.float32)


# ------------------------------------------------------------ 结构特征
TOKEN_RE = re.compile(r"[A-Za-z']+")
NEGATIONS = {"no", "not", "never", "none", "nothing", "nobody", "cannot", "can't",
             "don't", "didn't", "doesn't", "won't", "wouldn't", "isn't", "aren't",
             "wasn't", "weren't", "haven't", "hasn't", "hadn't", "shouldn't", "couldn't"}
HEDGES = {"think", "believe", "guess", "suppose", "maybe", "perhaps", "well",
          "certainly", "obviously", "clearly", "actually", "basically", "frankly"}
STOPWORDS = set("""a an the and or but if then than that this these those of in on at to for
from by with without about as is are was were be been being do does did done have has had
having i you he she it we they me him her us them my your his its our their what which who
whom whose when where why how there here so such very just also too not no nor can could
will would shall should may might must""".split())
YESNO_STARTERS = {"do", "does", "did", "is", "are", "was", "were", "can", "could",
                  "will", "would", "should", "have", "has", "had"}

STRUCT_NAMES = [
    "log_answer_tokens", "log_question_tokens", "log_answer_question_ratio",
    "question_content_coverage", "answer_negation_ratio", "answer_hedge_ratio",
    "question_is_yes_no",
    "coverage_in_answer_head", "content_jaccard", "answer_starts_with_yes_no",
    "question_is_why_how", "answer_first_person_ratio", "answer_chars", "question_chars",
]


def tokens(text):
    return TOKEN_RE.findall(str(text or "").lower())


def struct_features(row):
    q = tokens(row["question"])
    a = tokens(row["interview_answer"])
    q_content = {t for t in q if t not in STOPWORDS and len(t) > 1}
    a_set = set(a)
    head, a_head = a[:60], a[:40]

    coverage = len(q_content & a_set) / len(q_content) if q_content else 0.0
    neg_ratio = sum(t in NEGATIONS for t in head) / len(head) if head else 0.0
    hedge_ratio = sum(t in HEDGES for t in head) / len(head) if head else 0.0
    is_yesno = 1.0 if any(t in YESNO_STARTERS for t in q[:3]) else 0.0

    cov_head = len(q_content & set(a_head)) / len(q_content) if q_content else 0.0
    jaccard = len(q_content & a_set) / max(len(q_content | a_set), 1)
    starts_yn = 1.0 if a[:1] and a[0] in {"yes", "yeah", "no", "nope"} else 0.0
    why_how = 1.0 if any(t in {"why", "how"} for t in q[:4]) else 0.0
    first_person = sum(t in {"i", "we", "my", "our", "me", "us"} for t in head) / len(head) if head else 0.0

    return [
        np.log1p(len(a)), np.log1p(len(q)), np.log1p(len(a) / max(len(q), 1)),
        coverage, neg_ratio, hedge_ratio, is_yesno,
        cov_head, jaccard, starts_yn, why_how, first_person,
        np.log1p(len(row["interview_answer"] or "")), np.log1p(len(row["question"] or "")),
    ]


def build_struct(df):
    return np.array([struct_features(r) for _, r in df.iterrows()], dtype=np.float32)


# ---------------------------------------------------------------- 评估工具
def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def apply_bias(scores, bias, classes):
    return np.array(classes)[np.argmax(scores + np.asarray(bias), axis=1)]


def search_bias(scores, y_true, classes, step=0.05, span=2.0):
    """坐标轮转搜三类偏置，验证集 Macro-F1 最大；Ambivalent 偏置固定为 0 消解尺度自由度。"""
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


# ---------------------------------------------------------------- 主流程
dataset = load_dataset("ailsntua/QEvasion")
train_df = dataset["train"].to_pandas().reset_index(drop=True)
test_df = dataset["test"].to_pandas().reset_index(drop=True)
y_train = train_df["clarity_label"].values
y_test = test_df["clarity_label"].values

groups = make_groups(train_df)
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED)
train_idx, valid_idx = next(splitter.split(train_df, y_train, groups=groups))

if CACHE.exists():
    d = np.load(CACHE)
    base_train, base_test = d["base_train"], d["base_test"]
    print(f"复用句对特征缓存 {CACHE.name}: {base_train.shape}")
else:
    print("加载预训练编码器：", MODEL_NAME)
    encoder = SentenceTransformer(MODEL_NAME)
    try:
        encoder.max_seq_length = 256
    except Exception:
        pass
    print("编码训练集和测试集……")
    base_train = encode_pairs(encoder, train_df)
    base_test = encode_pairs(encoder, test_df)
    np.savez(CACHE, base_train=base_train, base_test=base_test)
    print("句对特征已缓存")

# 词袋：只在训练集文本上拟合词表，测试集只做 transform
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)
tfidf_train = vectorizer.fit_transform(pair_text(train_df))
tfidf_test = vectorizer.transform(pair_text(test_df))

struct_train_raw = build_struct(train_df)
struct_test_raw = build_struct(test_df)
scaler = StandardScaler().fit(struct_train_raw[train_idx])
struct_train = scaler.transform(struct_train_raw).astype(np.float32)
struct_test = scaler.transform(struct_test_raw).astype(np.float32)

X_train = sparse.hstack([tfidf_train, sparse.csr_matrix(base_train), sparse.csr_matrix(struct_train)]).tocsr()
X_test = sparse.hstack([tfidf_test, sparse.csr_matrix(base_test), sparse.csr_matrix(struct_test)]).tocsr()
X_sub, X_val = X_train[train_idx], X_train[valid_idx]
y_sub, y_val = y_train[train_idx], y_train[valid_idx]

print(f"特征维度 {X_train.shape[1]} = 词袋 {len(vectorizer.vocabulary_)} "
      f"+ 句对 {base_train.shape[1]} + 结构 {struct_train.shape[1]}")

# 在验证集上选 C（只看验证集，不碰测试集）
best = {"C": None, "val_f1": -1, "bias": None}
for C in C_GRID:
    model = LogisticRegression(
        max_iter=3000, C=C, class_weight="balanced", random_state=RANDOM_SEED
    ).fit(X_sub, y_sub)
    classes = list(model.classes_)
    bias, val_f1 = search_bias(model.decision_function(X_val), y_val, classes)
    print(f"  C={C:<4} 验证集 Macro-F1 {val_f1:.4f}（偏置 {dict(zip(classes, np.round(bias, 2)))}）")
    if val_f1 > best["val_f1"]:
        best = {"C": C, "val_f1": float(val_f1), "bias": bias}

print(f"选中 C={best['C']}，验证集 Macro-F1 {best['val_f1']:.4f}")

# 全训练集重训，套用验证集的偏置
final_model = LogisticRegression(
    max_iter=3000, C=best["C"], class_weight="balanced", random_state=RANDOM_SEED
).fit(X_train, y_train)
classes = list(final_model.classes_)
test_scores = final_model.decision_function(X_test)
test_pred = apply_bias(test_scores, best["bias"], classes)

test_metrics = evaluate(y_test, test_pred)
test_metrics.update(
    {
        "model": "TF-IDF + MiniLM pair features + structural features + balanced + bias",
        "encoder": MODEL_NAME,
        "feature_dimension": int(X_train.shape[1]),
        "tfidf_vocab": len(vectorizer.vocabulary_),
        "pair_feature_dimension": int(base_train.shape[1]),
        "struct_features": STRUCT_NAMES,
        "class_weight": "balanced",
        "C": best["C"],
        "bias": {c: float(b) for c, b in zip(classes, best["bias"])},
        "validation_macro_f1": best["val_f1"],
    }
)

with open(OUT / "improvement_test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(test_metrics, f, ensure_ascii=False, indent=2)

pred_df = test_df[["question", "interview_answer", "clarity_label"]].rename(
    columns={"clarity_label": "gold"}
).copy()
pred_df["prediction"] = test_pred
prob = final_model.predict_proba(X_test)
for i, label in enumerate(classes):
    pred_df[f"prob_{label}"] = prob[:, i]
    pred_df[f"score_{label}"] = test_scores[:, i]
pred_df.to_csv(OUT / "improvement_predictions.csv", index=False, encoding="utf-8-sig")

report = classification_report(y_test, test_pred, labels=LABELS, output_dict=True, zero_division=0)
pd.DataFrame(report).T.to_csv(OUT / "improvement_classification_report.csv", encoding="utf-8-sig")

cm = confusion_matrix(y_test, test_pred, labels=LABELS)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Improved Model Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT / "improvement_confusion_matrix.png", dpi=200)
plt.close()

joblib.dump(final_model, OUT / "improvement_classifier.joblib")

print("\n测试集结果：")
print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
print("\n类别级：")
print(pd.DataFrame(report).T.round(4).to_string())

print("\n已生成文件：")
for path in sorted(OUT.iterdir()):
    if path.name.startswith("improvement_"):
        print(path)
