"""step6：QNLI 上的三档迁移实验（全部在 QNLI validation 上评测）

对应报告表6 的四行里后三行：

    迁移数据基线   QNLI 上 TF-IDF + LR                     0.6107 / 0.6047
    直接迁移       固定 MiniLM 编码器 + 余弦相似度阈值 0.5    0.7000 / 0.6973
                   完全不训练参数：q 与 sentence 的余弦 >= 0.5 即判 entailment
    适配后训练     MiniLM 句对特征 + 在 QNLI 上重训分类头      0.7518 / 0.7517

三档的差别是"改动多少"：只换数据 -> 连分类器都不训，直接拿相似度当判据
-> 换数据并重训分类头。三者都在同一个验证集上评测，所以数字可以直接横比；
不要拿 QEvasion 测试集的 0.5422 来和这三个数相减（任务、标签、评测集都不同）。
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

RANDOM_SEED = 42
ENC_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = OUT / "qnli_features.npz"        # step5_transfer.py 也用这个缓存，键名保持一致
VAL_CACHE = OUT / "qnli_val_features.npz"


def pair_text(df):
    q = df["question"].fillna("").astype(str)
    s = df["sentence"].fillna("").astype(str)
    return ("QUESTION: " + q + " [SEP] SENTENCE: " + s).tolist()


def evaluate(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


_encoder = None


def encoder():
    global _encoder
    if _encoder is None:
        print("加载编码器", ENC_NAME)
        _encoder = SentenceTransformer(ENC_NAME)
        _encoder.max_seq_length = 256
    return _encoder


def embed_pair(qs, ss, tag=""):
    """[q, s, |q-s|, q*s]，与 step4 的 [q, a, |q-a|, q*a] 同构。"""
    enc = encoder()
    q = enc.encode(list(qs), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    s = enc.encode(list(ss), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    print(f"  {tag} 编码完成 {q.shape}")
    return np.hstack([q, s, np.abs(q - s), q * s]).astype(np.float32)


print("加载 QNLI")
qnli = load_dataset("nyu-mll/glue", "qnli")
tr_df = qnli["train"].to_pandas().reset_index(drop=True)
va_df = qnli["validation"].to_pandas().reset_index(drop=True)
y_tr = tr_df["label"].values
y_va = va_df["label"].values
print(f"train {len(tr_df)} / validation {len(va_df)}；entailment 占比 {y_va.mean():.4f}")

results = []

# ---------------------------------------------------------- S1 迁移数据基线
print("\n=== S1 迁移数据基线：QNLI 上 TF-IDF + LR ===")
# max_features=200000 与 ana_by_president.py 的配置一致，9 月那次就是这么跑的
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
x_tr = vec.fit_transform(pair_text(tr_df))
x_va = vec.transform(pair_text(va_df))
clf1 = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
clf1.fit(x_tr, y_tr)
pred1 = clf1.predict(x_va)
m1 = evaluate(y_va, pred1)
print(json.dumps(m1, ensure_ascii=False), f"vocab={len(vec.vocabulary_)}")
results.append({"setting": "迁移数据基线", "detail": "QNLI TF-IDF + LR", **m1})

# ------------------------------------------------------------- S2 直接迁移
print("\n=== S2 直接迁移：固定编码器 + 余弦相似度，阈值 0.5，不训练任何参数 ===")
if VAL_CACHE.exists():
    d = np.load(VAL_CACHE)
    Xva = d["Xva"]
    print(f"复用验证集特征缓存 {VAL_CACHE.name} {Xva.shape}")
else:
    Xva = embed_pair(va_df["question"], va_df["sentence"], "validation")
    np.savez(VAL_CACHE, Xva=Xva)
    print("验证集特征已缓存")

# Xva = [q, s, |q-s|, q*s]，q/s 已归一化，所以 q 与 s 的余弦相似度就是逐行点积
q_vec, s_vec = Xva[:, :384], Xva[:, 384:768]
sim = np.sum(q_vec * s_vec, axis=1)


def eval_threshold(thr):
    gold = (y_va == 0).astype(int)          # GLUE QNLI：0=entailment=答了
    pred = (sim >= thr).astype(int)
    return gold, pred


gold_reply, pred_reply = eval_threshold(0.5)
m2 = evaluate(gold_reply, pred_reply)
print(f"  余弦均值：entailment {sim[gold_reply == 1].mean():.3f} / "
      f"not_entailment {sim[gold_reply == 0].mean():.3f}")
print(f"  阈值 0.5 -> {json.dumps(m2, ensure_ascii=False)}  "
      f"判 entailment 比例 {(pred_reply == 1).mean():.4f}")
results.append({"setting": "直接迁移", "detail": "固定编码器 + 余弦相似度，阈值 0.5", **m2})

# 参考：把 QEvasion 训好的 3 类模型直接搬过来（不是报告用的口径，仅作对照）
ref = OUT / "sentence_classifier.joblib"
if ref.exists():
    model = joblib.load(ref)
    if getattr(model, "n_features_in_", 0) == Xva.shape[1]:
        proba = model.predict_proba(Xva)
        p_reply = proba[:, list(model.classes_).index("Clear Reply")]
        ref_m = evaluate(gold_reply, (p_reply >= 0.5).astype(int))
        print(f"  [对照] QEvasion 3 类模型 p(CR)>=0.5: {json.dumps(ref_m, ensure_ascii=False)}")

# ----------------------------------------------------------- S3 适配后训练
print("\n=== S3 适配后训练：MiniLM 句对特征 + 在 QNLI 上重训分类头 ===")
if CACHE.exists():
    d = np.load(CACHE)
    Xtr, Xva_full = d["Xtr"], d["Xva"]
    print(f"复用缓存 {CACHE.name}: train{Xtr.shape} val{Xva_full.shape}")
else:
    Xva_full = Xva
    print("编码 QNLI train（104743 条，CPU 上较慢，之后会缓存）…")
    Xtr = embed_pair(tr_df["question"], tr_df["sentence"], "train")
    np.savez(CACHE, Xtr=Xtr, ytr=y_tr, Xva=Xva_full, yva=y_va)
    print("全量特征已缓存")

ytr, yva = y_tr, y_va

clf3 = LogisticRegression(max_iter=3000, random_state=RANDOM_SEED).fit(Xtr, ytr)
pred3 = clf3.predict(Xva_full)
m3 = evaluate(y_va, pred3)
print(json.dumps(m3, ensure_ascii=False))
results.append({"setting": "适配后训练", "detail": "QNLI 上重新训练分类头", **m3})

# ---------------------------------------------------------------- 汇总输出
res_df = pd.DataFrame(results)[["setting", "detail", "accuracy", "macro_precision", "macro_recall", "macro_f1"]]
res_df.to_csv(OUT / "migration_results.csv", index=False, encoding="utf-8-sig")

json.dump(
    {
        "eval_set": "GLUE QNLI validation (5463)",
        "source_test_baseline": {"accuracy": 0.5422, "macro_f1": 0.4300, "note": "QEvasion 测试集，不可与下列数字相减"},
        "results": results,
        "s3_report": classification_report(
            y_va, pred3, target_names=["entailment", "not_entailment"], output_dict=True, zero_division=0
        ),
    },
    open(OUT / "migration_results.json", "w", encoding="utf-8"),
    ensure_ascii=False,
    indent=2,
)

print("\n=== 汇总（QNLI validation，n=5463）===")
print(res_df.to_string(index=False))
print("\n已写入 outputs/migration_results.csv、outputs/migration_results.json")
