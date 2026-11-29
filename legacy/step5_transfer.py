"""QNLI -> QEvasion 跨场景迁移实验

设计要点
1. 不硬性做 3 类映射。QNLI 只给 entailment / not_entailment 两档，
   强行把 Ambivalent 划到某一边会引入任意假设。改为保留 entailment 概率，
   用连续信号考察它能否区分 QEvasion 的三层清晰度。
2. 特征拼接方式与 step4 完全一致：[q, a, |q-a|, q*a]，保证可比。
3. 同时输出三组判别力指标：
   - CR vs (AMB+CNR)：能否判断"答了没答"
   - AMB vs CNR：能否进一步判断"答得清不清楚"
   - 三者均值单调性 + Spearman 相关：概率是否随清晰度单调变化
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
ENC_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = OUT / "qnli_features.npz"

print("加载编码器", ENC_NAME)
enc = SentenceTransformer(ENC_NAME)
enc.max_seq_length = 256


def embed_pair(qs, ss, tag=""):
    """[q, s, |q-s|, q*s]，与 step4 的 [q, a, |q-a|, q*a] 同构。"""
    q = enc.encode(list(qs), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    s = enc.encode(list(ss), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    print(f"  {tag} 编码完成 q{q.shape} s{s.shape}")
    return np.hstack([q, s, np.abs(q - s), q * s]).astype(np.float32)


# ---------- 1. QNLI 特征 ----------
if CACHE.exists():
    d = np.load(CACHE)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    print(f"复用缓存 {CACHE.name}: train{Xtr.shape} val{Xva.shape}")
else:
    print("加载 QNLI")
    qnli = load_dataset("nyu-mll/glue", "qnli")
    tr, va = qnli["train"], qnli["validation"]
    print(f"train {len(tr)} / validation {len(va)}")
    Xtr = embed_pair(tr["question"], tr["sentence"], "train")
    ytr = np.array(tr["label"])
    Xva = embed_pair(va["question"], va["sentence"], "validation")
    yva = np.array(va["label"])
    np.savez(CACHE, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    print("特征已缓存")

# ---------- 2. 在 QNLI 上训二分类 ----------
clf = LogisticRegression(max_iter=3000, random_state=42).fit(Xtr, ytr)
val_pred = clf.predict(Xva)
qnli_acc = accuracy_score(yva, val_pred)
qnli_f1 = f1_score(yva, val_pred, average="macro")
print(f"QNLI 验证集 Acc {qnli_acc:.4f}  Macro-F1 {qnli_f1:.4f}")

ent_idx = list(clf.classes_).index(0)  # GLUE QNLI: 0=entailment

# ---------- 3. 搬到 QEvasion 测试集 ----------
print("加载 QEvasion test")
qev = load_dataset("ailsntua/QEvasion")["test"].to_pandas()
qev = qev.reset_index(drop=True)
Xq = embed_pair(qev["question"].fillna("").astype(str), qev["interview_answer"].fillna("").astype(str), "qevasion")
p_ent = clf.predict_proba(Xq)[:, ent_idx]
qev["p_entail"] = p_ent

ORDER = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
print("\n=== entailment 概率按真实标签 ===")
stats = {}
for c in ORDER:
    v = qev.loc[qev.clarity_label == c, "p_entail"].values
    stats[c] = {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "q25": float(np.percentile(v, 25)),
        "q75": float(np.percentile(v, 75)),
    }
    print(f"  {c:<16} n={len(v):<4} mean={v.mean():.3f} median={np.median(v):.3f} "
          f"q25={np.percentile(v,25):.3f} q75={np.percentile(v,75):.3f}")

y = qev["clarity_label"].values
# 判别力 1：答了 vs 没答
y_bin = (y == "Clear Reply").astype(int)
auc_cr = roc_auc_score(y_bin, p_ent)
# 判别力 2：在"没答"内部区分 Ambivalent 与 CNR
m2 = y != "Clear Reply"
auc_in = roc_auc_score((y[m2] == "Ambivalent").astype(int), p_ent[m2])
# 判别力 3：单调性
score_map = {"Clear Reply": 2, "Ambivalent": 1, "Clear Non-Reply": 0}
y_ord = np.array([score_map[c] for c in y])
rho, pval = spearmanr(p_ent, y_ord)
print(f"\nAUC  答了(CR) vs 没答(AMB+CNR)     = {auc_cr:.4f}")
print(f"AUC  含糊(AMB) vs 明确没答(CNR)     = {auc_in:.4f}")
print(f"Spearman(p_entail, 清晰度序)       = {rho:.4f} (p={pval:.2e})")

# 阈值扫描：以最大化 CR-vs-rest F1 取阈值
best = {"thr": None, "f1": -1}
for thr in np.linspace(0.05, 0.95, 91):
    f1 = f1_score(y_bin, (p_ent >= thr).astype(int))
    if f1 > best["f1"]:
        best = {"thr": float(thr), "f1": float(f1)}
pred_cr = (p_ent >= best["thr"]).astype(int)
print(f"最佳阈值 {best['thr']:.2f}  二分类 Macro-F1 {best['f1']:.4f}  Acc {accuracy_score(y_bin, pred_cr):.4f}")

# 若强行二值化，三类各自被判为 CR 的比例
print("\n=== 以该阈值二值化后，各类被判为 Clear Reply 的比例 ===")
rate = {}
for c in ORDER:
    sub = qev[qev.clarity_label == c]
    r = float((sub["p_entail"] >= best["thr"]).mean())
    rate[c] = r
    print(f"  {c:<16} {r:.3f}")

result = {
    "encoder": ENC_NAME,
    "qnli_train": int(len(ytr)),
    "qnli_val_acc": float(qnli_acc),
    "qnli_val_macro_f1": float(qnli_f1),
    "qevasion_n": int(len(qev)),
    "p_entail_by_class": stats,
    "auc_reply_vs_not": float(auc_cr),
    "auc_ambivalent_vs_cnr": float(auc_in),
    "spearman_rho": float(rho),
    "spearman_p": float(pval),
    "best_threshold": best["thr"],
    "binary_macro_f1": best["f1"],
    "predicted_clear_reply_rate_by_class": rate,
    "variant": "A_直接搬QNLI分类器",
}
json.dump(result, open(OUT / "transfer_qnli_qevasion.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
qev[["question", "interview_answer", "clarity_label", "p_entail"]].to_csv(
    OUT / "transfer_p_entail.csv", index=False, encoding="utf-8-sig")

# ---------- 4. 对照：把 QEvasion 训出的 3 类模型搬到 QNLI（反向）----------
print("\n=== 反向：QEvasion 3 类模型 -> QNLI ===")
s3 = joblib.load(OUT / "sentence_classifier.joblib")
p3 = s3.predict(Xq)
print(f"（自检）QEvasion 测试集 Macro-F1 {f1_score(y, p3, average='macro'):.4f}")

p_q = s3.predict(Xva)  # QNLI val 特征顺序与训练时同构
# QNLI 的 entailment(0) 视为"答了"，not_entailment(1) 视为"没答"
qnli_gold_reply = (yva == 0).astype(int)
pred_reply = (p_q == "Clear Reply").astype(int)
acc_rev = accuracy_score(qnli_gold_reply, pred_reply)
f1_rev = f1_score(qnli_gold_reply, pred_reply, average="macro")
pred_dist = pd.Series(p_q).value_counts(normalize=True).round(4).to_dict()
print(f"QNLI 上判“答了/没答” Acc {acc_rev:.4f}  Macro-F1 {f1_rev:.4f}  预测分布 {pred_dist}")
result["reverse_qnli_acc"] = float(acc_rev)
result["reverse_qnli_macro_f1"] = float(f1_rev)
result["reverse_pred_dist"] = {str(k): float(v) for k, v in pred_dist.items()}
json.dump(result, open(OUT / "transfer_qnli_qevasion.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n完成，结果写入 outputs/transfer_qnli_qevasion.json")
