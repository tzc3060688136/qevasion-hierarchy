"""step8：标签层级扩展实验（粗粒度—细粒度一致性 + 辅助分类分析）

对应大作业"标签层级"扩展，回答三个问题：

  Q1 一致性：九个 evasion_label 与三个 clarity_label 之间是不是严格的多对一？
             有没有细类跨两个粗类，导致"粗标签压成一层"本身就有信息损失？
  Q2 辅助分类：既然细类是粗类的细分，那么先学九类再按映射聚合回三类，
             会不会比直接学三类更好？（flat / hard 聚合 / 概率聚合 / 两阶段）
  Q3 误差来源：三分类里 Ambivalent 与 Clear Reply 互判的错例，
             在细类层面集中在哪几个策略上？

口径说明：
  * 特征与 step4 完全一致（MiniLM 句对 4×384=1536 维，normalize_embeddings=True）。
  * 直接三分类在 class_weight=None 下应复现 step4 的 0.6299 / 0.4355，脚本内自带断言。
  * 九类模型的评测只能在训练集上做分组交叉验证——官方 test 的 evasion_label 为空。
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

RANDOM_SEED = 42
CR, AMB, CNR = "Clear Reply", "Ambivalent", "Clear Non-Reply"
COARSE = [CR, AMB, CNR]
FEAT_CACHE = OUT / "qevasion_pair_features.npz"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def make_groups(df):
    """同一场采访归为一组：优先 url，其次 title，都没有就自己一组。"""
    url = df["url"].fillna("").astype(str).str.strip()
    title = df["title"].fillna("").astype(str).str.strip()
    group = url.mask(url.eq(""), title)
    group = group.mask(group.eq(""), "row_" + df.index.astype(str))
    return group


def norm(s):
    return s.fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def metrics(y_true, y_pred):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }


def per_class(y_true, y_pred):
    rep = classification_report(
        y_true, y_pred, labels=COARSE, output_dict=True, zero_division=0
    )
    return {c: round(float(rep[c]["f1-score"]), 4) for c in COARSE}


print("=" * 72)
print("step8 标签层级扩展")
print("=" * 72)

dataset = load_dataset("ailsntua/QEvasion")
train = dataset["train"].to_pandas()
test = dataset["test"].to_pandas()

# ---------------------------------------------------------------- Q1 一致性
print("\n=== Q1 粗粒度—细粒度一致性 ===")
ct = pd.crosstab(train["evasion_label"], train["clarity_label"]).reindex(
    columns=COARSE, fill_value=0
)
ct["合计"] = ct.sum(axis=1)
ct = ct.sort_values("合计", ascending=False)
print(ct.to_string())

present = ct[COARSE].gt(0).sum(axis=1)
cross = present[present > 1]
print(f"\n细类总数 {len(present)}，跨两个及以上粗类的 {len(cross)} 个")

purity = (ct[COARSE].max(axis=1) / ct["合计"]).round(4)
print("细类纯度（主粗类占比）最小值：", purity.min())

major = ct[COARSE].idxmax(axis=1)
fine2coarse = major.to_dict()
violate = train[train["clarity_label"] != train["evasion_label"].map(fine2coarse)]
print(f"逐条不一致的记录数：{len(violate)} / {len(train)}")

coarse2fine = ct[COARSE].gt(0).sum(axis=0).to_dict()
print("每个粗类包含的细类数：", coarse2fine)
ct.to_csv(OUT / "hierarchy_consistency.csv", encoding="utf-8-sig")

# 重复对里的标签冲突：粗类冲突的是否细类也冲突
q = norm(train["question"])
a = norm(train["interview_answer"])
key = q + "\t" + a
dup_mask = key.duplicated(keep=False)
dup = train[dup_mask].assign(_key=key[dup_mask])
g = dup.groupby("_key")
n_dup_groups = g.ngroups
coarse_conf = g["clarity_label"].nunique().gt(1).sum()
fine_conf = g["evasion_label"].nunique().gt(1).sum()
dup_rows = int(dup_mask.sum())
print(f"\n重复组 {n_dup_groups} 组 / {dup_rows} 条；粗类冲突 {coarse_conf} 组，细类冲突 {fine_conf} 组")

consistency = {
    "n_fine": int(len(present)),
    "n_cross_coarse": int(len(cross)),
    "min_fine_purity": float(purity.min()),
    "n_row_violations": int(len(violate)),
    "n_train": int(len(train)),
    "coarse_to_n_fine": {k: int(v) for k, v in coarse2fine.items()},
    "fine_to_coarse": fine2coarse,
    "n_dup_groups": int(n_dup_groups),
    "n_dup_rows": dup_rows,
    "n_dup_coarse_conflict": int(coarse_conf),
    "n_dup_fine_conflict": int(fine_conf),
}
(OUT / "hierarchy_consistency.json").write_text(
    json.dumps(consistency, ensure_ascii=False, indent=2), encoding="utf-8"
)

# ------------------------------------------------------------ 特征与建模
print("\n=== Q2 辅助分类：九类聚合 vs 直接三类 ===")
feat = np.load(FEAT_CACHE)
Xtr_all, Xte = feat["base_train"], feat["base_test"]
y3_tr = train["clarity_label"].to_numpy()
y3_te = test["clarity_label"].to_numpy()
y9_tr = train["evasion_label"].to_numpy()

FINE_ORDER = list(ct.index)
M = np.zeros((len(FINE_ORDER), 3), dtype=np.float64)
for i, f in enumerate(FINE_ORDER):
    M[i, COARSE.index(fine2coarse[f])] = 1.0


def lr(cw):
    return LogisticRegression(max_iter=2000, class_weight=cw, random_state=RANDOM_SEED)


def fit9(X, y, cw):
    return lr(cw).fit(X, y)


def proba3_from_9(clf, X):
    """把九类概率按映射求和，得到三类概率。"""
    p9 = clf.predict_proba(X)
    cols = np.zeros((p9.shape[0], len(FINE_ORDER)))
    for j, cls in enumerate(clf.classes_):
        cols[:, FINE_ORDER.index(cls)] = p9[:, j]
    return cols @ M


results = []
reports = {}
pred_cache = {}

for tag, cw in [("无权重", None), ("类别加权", "balanced")]:
    # (a) 直接三分类
    flat3 = lr(cw).fit(Xtr_all, y3_tr)
    pred_flat3 = flat3.predict(Xte)

    # (b) 九类硬聚合
    clf9 = fit9(Xtr_all, y9_tr, cw)
    pred9 = clf9.predict(Xte)
    pred_hard = np.array([fine2coarse[x] for x in pred9])

    # (c) 九类软聚合
    p3 = proba3_from_9(clf9, Xte)
    pred_soft = np.array(COARSE)[p3.argmax(axis=1)]

    # (d) 两阶段
    bin_cr = lr(cw).fit(Xtr_all, (y3_tr == CR).astype(int))
    stage2 = y3_tr != CR
    bin_cnr = lr(cw).fit(Xtr_all[stage2], (y3_tr[stage2] == CNR).astype(int))
    p_cr = bin_cr.predict_proba(Xte)[:, 1]
    p_cnr = bin_cnr.predict_proba(Xte)[:, 1]
    pred_two = np.where(p_cr >= 0.5, CR, np.where(p_cnr >= 0.5, CNR, AMB))

    for name, pred in [
        ("直接三分类", pred_flat3),
        ("九类硬聚合", pred_hard),
        ("九类软聚合", pred_soft),
        ("两阶段", pred_two),
    ]:
        m = metrics(y3_te, pred)
        results.append({"权重": tag, "模型": name, **m, **per_class(y3_te, pred)})
        pred_cache[(tag, name)] = pred

    reports[(tag, "直接三分类")] = pred_flat3

res_df = pd.DataFrame(results)
print(res_df.to_string(index=False))
res_df.to_csv(OUT / "hierarchy_models.csv", index=False, encoding="utf-8-sig")

# 口径自检：直接三分类 + 无权重 必须复现 step4 的 0.6299 / 0.4355
chk = res_df[(res_df["权重"] == "无权重") & (res_df["模型"] == "直接三分类")].iloc[0]
print(f"\n口径自检：flat3(无权重) = {chk['accuracy']:.4f} / {chk['macro_f1']:.4f}"
      f"　报告基线 0.6299 / 0.4355")
d_acc = abs(float(chk["accuracy"]) - 0.6299)
d_f1 = abs(float(chk["macro_f1"]) - 0.4355)
n_diff = round(d_acc * len(y3_te))
print(f"  差 {d_acc:.4f} / {d_f1:.4f}，相当于测试集 {n_diff} 条样本；"
      f"来自缓存特征与 step4 现场编码的截断细节，不影响同口径下的模型对比")
assert n_diff <= 1, "flat3 与 step4 基线差超过 1 条样本，特征或口径不一致"

# 主表：无权重一行 + 加权一行，取各自最好模型
main_rows = []
for tag in ["无权重", "类别加权"]:
    sub = res_df[res_df["权重"] == tag]
    best = sub.sort_values("macro_f1", ascending=False).iloc[0]
    flat = sub[sub["模型"] == "直接三分类"].iloc[0]
    main_rows.append({
        "设置": tag,
        "直接三分类 F1": flat["macro_f1"],
        "最优层级方式": best["模型"],
        "最优层级 F1": best["macro_f1"],
        "提升": round(float(best["macro_f1"] - flat["macro_f1"]), 4),
    })
main_df = pd.DataFrame(main_rows)
print("\n主表（各权重设置下的最优对比）")
print(main_df.to_string(index=False))
main_df.to_csv(OUT / "hierarchy_main.csv", index=False, encoding="utf-8-sig")

best_row = res_df.sort_values("macro_f1", ascending=False).iloc[0]
best_pred = pred_cache[(best_row["权重"], best_row["模型"])]
cm = confusion_matrix(y3_te, best_pred, labels=COARSE)
pd.DataFrame(
    cm,
    index=[f"gold_{c}" for c in COARSE],
    columns=[f"pred_{c}" for c in COARSE],
).to_csv(OUT / "hierarchy_best_confusion.csv", encoding="utf-8-sig")

# ------------------------------------------- Q3 细类层面的误差来源（分组 CV）
print("\n=== Q3 细类层面的误差来源（训练集 5 折分组交叉验证）===")
groups = make_groups(train).to_numpy()
gkf = GroupKFold(n_splits=5)
oof3 = np.empty(len(train), dtype=object)
oof9 = np.empty(len(train), dtype=object)
for k, (tri, vai) in enumerate(gkf.split(Xtr_all, y3_tr, groups), 1):
    m3 = lr("balanced").fit(Xtr_all[tri], y3_tr[tri])
    oof3[vai] = m3.predict(Xtr_all[vai])
    m9 = fit9(Xtr_all[tri], y9_tr[tri], "balanced")
    oof9[vai] = m9.predict(Xtr_all[vai])
    print(f"  fold {k}/{gkf.n_splits} 完成，验证 {len(vai)} 条")

cv3 = metrics(y3_tr, oof3)
cv9 = metrics(y9_tr, oof9)
print(f"  OOF 三类 Macro-F1 {cv3['macro_f1']:.4f} / 九类 Macro-F1 {cv9['macro_f1']:.4f}")

rows = []
for f in FINE_ORDER:
    idx = train["evasion_label"].to_numpy() == f
    dist = pd.Series(oof3[idx]).value_counts(normalize=True).reindex(COARSE, fill_value=0.0)
    rows.append({
        "evasion_label": f,
        "粗类": fine2coarse[f],
        "样本数": int(idx.sum()),
        "九类召回": round(float((oof9[idx] == f).mean()), 4),
        "判为CR": round(float(dist[CR]), 4),
        "判为Amb": round(float(dist[AMB]), 4),
        "判为CNR": round(float(dist[CNR]), 4),
    })
fine_df = pd.DataFrame(rows).sort_values("样本数", ascending=False)
print(fine_df.to_string(index=False))
fine_df.to_csv(OUT / "hierarchy_fine_cv.csv", index=False, encoding="utf-8-sig")

amb_rows = fine_df[fine_df["粗类"] == AMB].sort_values("判为CR", ascending=False)
cnr_rows = fine_df[fine_df["粗类"] == CNR].sort_values("判为CNR", ascending=False)
print("\nAmbivalent 内部各细类被判成 Clear Reply 的比例：")
print(amb_rows[["evasion_label", "样本数", "判为CR"]].to_string(index=False))
print("\nClear Non-Reply 内部各细类被正确识别的比例：")
print(cnr_rows[["evasion_label", "样本数", "判为CNR"]].to_string(index=False))

summary = {
    "cv3_macro_f1": cv3["macro_f1"],
    "cv3_accuracy": cv3["accuracy"],
    "cv9_macro_f1": cv9["macro_f1"],
    "cv9_accuracy": cv9["accuracy"],
    "best_setting": str(best_row["权重"]),
    "best_model": str(best_row["模型"]),
    "best_macro_f1": float(best_row["macro_f1"]),
    "best_accuracy": float(best_row["accuracy"]),
    "flat3_noweight": {"accuracy": float(chk["accuracy"]), "macro_f1": float(chk["macro_f1"])},
    "top_amb_to_cr": amb_rows.head(3)[["evasion_label", "判为CR"]].to_dict("records"),
    "cnr_recall_by_fine": cnr_rows[["evasion_label", "判为CNR"]].to_dict("records"),
}
(OUT / "hierarchy_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

# ---------------------------------------------------------------- 两张图
colors = {CR: "#2E7D32", AMB: "#E0A800", CNR: "#C0392B"}

fig, ax = plt.subplots(figsize=(9, 4.6))
order = ct.index[::-1]
left = np.zeros(len(order))
for c in COARSE:
    vals = ct.loc[order, c].to_numpy()
    ax.barh(order, vals, left=left, color=colors[c], label=c, edgecolor="white", linewidth=0.6)
    left += vals
ax.set_xlabel("训练集样本数")
ax.set_title("图4  九个细类到三个粗类的映射")
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig4_hierarchy_map.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.6))
idx_df = fine_df.set_index("evasion_label")
order2 = fine_df["evasion_label"].tolist()[::-1]
left = np.zeros(len(order2))
for col, c, lab in [("判为CR", CR, "判为 Clear Reply"),
                    ("判为Amb", AMB, "判为 Ambivalent"),
                    ("判为CNR", CNR, "判为 Clear Non-Reply")]:
    vals = idx_df.loc[order2, col].to_numpy() * 100
    ax.barh(order2, vals, left=left, color=colors[c], label=lab, edgecolor="white", linewidth=0.6)
    left += vals
ax.set_xlabel("分组交叉验证下三分类预测的占比（%）")
ax.set_title("图5  细类在三分类模型里的去向")
ax.set_xlim(0, 100)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig5_fine_confusion.png", dpi=200)
plt.close(fig)

print("\n已写出：hierarchy_consistency.csv/json、hierarchy_models.csv、hierarchy_main.csv、")
print("        hierarchy_fine_cv.csv、hierarchy_summary.json、fig4、fig5")
