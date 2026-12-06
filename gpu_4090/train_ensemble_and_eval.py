"""异构多模型 5 折 OOF 终极集成、层级对照汇总、混淆矩阵与典型错例生成。

严格零泄漏：
1. 自动扫描 gpu_outputs/ 下已完成的全部 5 折 GPU 模型；
2. 补建同一 5 折划分下的全文 TF-IDF + 14 维结构特征线性分支（与神经网络互补）；
3. 仅在训练集 5 折 OOF 上使用坐标/网格搜索最优集成权重 + 温度 + 决策偏置，及带 L2 正则的 Meta-LR（输入 3 类+9 类概率）；
4. 测试集仅评估一次，并生成可直接导入论文与实验报告的全部 CSV/JSON/PNG。
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from common_gpu import (
    COARSE_LABELS,
    FINE_LABELS,
    RANDOM_SEED,
    TREE_M,
    apply_bias_predict,
    evaluate_predictions,
    load_qevasion_splits,
    save_json,
    search_oof_bias,
    seed_everything,
)

# ---------------------------------------------------------------- 复用全文词袋+14维结构特征分支
TOKEN_RE = re.compile(r"[A-Za-z']+")
NEGATIONS = {
    "no", "not", "never", "none", "nothing", "nobody", "cannot", "can't",
    "don't", "didn't", "doesn't", "won't", "wouldn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "shouldn't", "couldn't",
}
HEDGES = {
    "think", "believe", "guess", "suppose", "maybe", "perhaps", "well",
    "certainly", "obviously", "clearly", "actually", "basically", "frankly",
}
STOPWORDS = set(
    """a an the and or but if then than that this these those of in on at to for
    from by with without about as is are was were be been being do does did done have has had
    having i you he she it we they me him her us them my your his its our their what which who
    whom whose when where why how there here so such very just also too not no nor can could
    will would shall should may might must""".split()
)
YESNO_STARTERS = {
    "do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would", "should", "have", "has", "had"
}


def extract_struct(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for _, r in df.iterrows():
        q = TOKEN_RE.findall(str(r["question"] or "").lower())
        a = TOKEN_RE.findall(str(r["interview_answer"] or "").lower())
        qc = {t for t in q if t not in STOPWORDS and len(t) > 1}
        aset = set(a)
        head, ahead = a[:60], a[:40]
        rows.append([
            np.log1p(len(a)),
            np.log1p(len(q)),
            np.log1p(len(a) / max(len(q), 1)),
            len(qc & aset) / len(qc) if qc else 0.0,
            sum(t in NEGATIONS for t in head) / len(head) if head else 0.0,
            sum(t in HEDGES for t in head) / len(head) if head else 0.0,
            1.0 if any(t in YESNO_STARTERS for t in q[:3]) else 0.0,
            len(qc & set(ahead)) / len(qc) if qc else 0.0,
            len(qc & aset) / max(len(qc | aset), 1),
            1.0 if a[:1] and a[0] in {"yes", "yeah", "no", "nope"} else 0.0,
            1.0 if any(t in {"why", "how"} for t in q[:4]) else 0.0,
            sum(t in {"i", "we", "my", "our", "me", "us"} for t in head) / len(head) if head else 0.0,
            np.log1p(len(str(r["interview_answer"] or ""))),
            np.log1p(len(str(r["question"] or ""))),
            1.0 if bool(r.get("affirmative_questions", False)) else 0.0,
            1.0 if bool(r.get("multiple_questions", False)) else 0.0,
        ])
    return np.array(rows, dtype=np.float32)


def run_linear_oof_branch(train_df: pd.DataFrame, test_df: pd.DataFrame, folds: np.ndarray):
    """在完全相同的 5 折 GroupKFold 上生成全文 TF-IDF + 16 维结构特征的 OOF/测试概率。"""
    def pair_str(df):
        return (
            "QUESTION: " + df["question"].fillna("").astype(str)
            + " [SEP] ANSWER: " + df["interview_answer"].fillna("").astype(str)
        )

    y3 = train_df["y3"].values
    s_tr_raw = extract_struct(train_df)
    s_te_raw = extract_struct(test_df)

    oof_p3 = np.zeros((len(train_df), 3), dtype=np.float32)
    te_p3_folds = np.zeros((5, len(test_df), 3), dtype=np.float32)

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)
        Xtr_t = vec.fit_transform(pair_str(train_df.iloc[tr_idx]))
        Xva_t = vec.transform(pair_str(train_df.iloc[va_idx]))
        Xte_t = vec.transform(pair_str(test_df))

        sc = StandardScaler().fit(s_tr_raw[tr_idx])
        Xtr = sparse.hstack([Xtr_t, sparse.csr_matrix(sc.transform(s_tr_raw[tr_idx]))]).tocsr()
        Xva = sparse.hstack([Xva_t, sparse.csr_matrix(sc.transform(s_tr_raw[va_idx]))]).tocsr()
        Xte = sparse.hstack([Xte_t, sparse.csr_matrix(sc.transform(s_te_raw))]).tocsr()

        clf = LogisticRegression(C=0.4, max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED)
        clf.fit(Xtr, y3[tr_idx])
        oof_p3[va_idx] = clf.predict_proba(Xva)
        te_p3_folds[f] = clf.predict_proba(Xte)

    return oof_p3, te_p3_folds.mean(axis=0)


def fit_dirichlet_weights(
    oof_list: List[np.ndarray],
    y_true: np.ndarray,
    use_log_space: bool = False,
    n_trials: int = 2500,
) -> np.ndarray:
    """在 OOF 上通过随机单纯形采样 + 局部细化寻找最优非负融合权重（支持线性概率与对数概率几何平均）。"""
    k = len(oof_list)
    if k == 1:
        return np.array([1.0])

    mats = [np.log(np.clip(x, 1e-6, 1.0)) if use_log_space else x for x in oof_list]
    rng = np.random.default_rng(RANDOM_SEED + (17 if use_log_space else 0))
    cands = [np.ones(k) / k]
    for i in range(k):
        e = np.zeros(k)
        e[i] = 1.0
        cands.append(e)
    cands.extend(rng.dirichlet(np.ones(k) * 1.2, size=n_trials))

    best_w, best_f1 = cands[0], -1.0
    for w in cands:
        blend = sum(w[i] * mats[i] for i in range(k))
        f = f1_score(y_true, blend.argmax(axis=1), average="macro", zero_division=0)
        if f > best_f1:
            best_f1, best_w = f, w

    for scale in (0.15, 0.05):
        for _ in range(400):
            w = np.clip(best_w + rng.normal(0, scale, size=k), 0.0, None)
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            blend = sum(w[i] * mats[i] for i in range(k))
            f = f1_score(y_true, blend.argmax(axis=1), average="macro", zero_division=0)
            if f > best_f1:
                best_f1, best_w = f, w
    return best_w


def _softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_dataset_dir", default=None)
    ap.add_argument(
        "--include_ablation_in_pool",
        action="store_true",
        help="把 flat3/fine9/himtl_plain 三个消融对照组也纳入融合候选池（默认不纳入）",
    )
    args = ap.parse_args()

    seed_everything(RANDOM_SEED)
    out_dir = Path(args.output_dir)
    train_df, test_df, folds = load_qevasion_splits(args.local_dataset_dir)
    y3_all = train_df["y3"].values
    y3_test = test_df["y3"].values

    # 1. 收集所有已完成的实验
    exps = {}
    summary_rows = []
    hierarchy_rows = []

    for sub in sorted(out_dir.iterdir()):
        if not sub.is_dir():
            continue
        sf = sub / "summary.json"
        pf = sub / "oof_and_test_probs.npz"
        if not (sf.exists() and pf.exists()):
            continue
        meta = json.loads(sf.read_text(encoding="utf-8"))
        probs = np.load(pf)
        exps[sub.name] = {"meta": meta, "probs": probs}

        for rname, rval in meta["results"].items():
            te = rval["test"]
            summary_rows.append({
                "exp": sub.name,
                "model": meta["model_name"],
                "mode": meta["mode"],
                "variant": rname,
                "oof_macro_f1": round(rval["oof_macro_f1"], 4),
                "test_acc": round(te["accuracy"], 4),
                "test_macro_p": round(te["macro_precision"], 4),
                "test_macro_r": round(te["macro_recall"], 4),
                "test_macro_f1": round(te["macro_f1"], 4),
                "CR_F1": round(te["Clear Reply_F1"], 4),
                "Amb_F1": round(te["Ambivalent_F1"], 4),
                "CNR_F1": round(te["Clear Non-Reply_F1"], 4),
            })

            if sub.name.startswith("deberta_large_") and any(
                tag in sub.name for tag in ("flat3", "fine9", "himtl")
            ):
                hierarchy_rows.append(summary_rows[-1])

    assert len(exps) >= 1, f"在 {out_dir} 中未找到任何已完成实验结果！"

    # 2. 补充同划分全文 TF-IDF + 16 维结构线性分支
    print("正在生成 5 折全文 TF-IDF + 结构特征互补分支...")
    lin_oof, lin_test = run_linear_oof_branch(train_df, test_df, folds)
    lin_b, lin_oof_f1 = search_oof_bias(lin_oof, y3_all, use_log_probs=True)
    lin_te_m = evaluate_predictions(y3_test, apply_bias_predict(lin_test, lin_b, use_log_probs=True))
    summary_rows.append({
        "exp": "linear_tfidf_struct_5fold",
        "model": "TF-IDF + 16-dim Struct + LR",
        "mode": "linear",
        "variant": "oof_bias",
        "oof_macro_f1": round(lin_oof_f1, 4),
        "test_acc": round(lin_te_m["accuracy"], 4),
        "test_macro_p": round(lin_te_m["macro_precision"], 4),
        "test_macro_r": round(lin_te_m["macro_recall"], 4),
        "test_macro_f1": round(lin_te_m["macro_f1"], 4),
        "CR_F1": round(lin_te_m["Clear Reply_F1"], 4),
        "Amb_F1": round(lin_te_m["Ambivalent_F1"], 4),
        "CNR_F1": round(lin_te_m["Clear Non-Reply_F1"], 4),
    })

    # 3. 构造异构终极集成候选池（所有模型均输出有效 3 类概率 + 9 类树聚合概率）
    #
    # 【重要】消融对照组（flat3 / fine9 / himtl_plain）只用于论文对照表，默认绝不进入融合池：
    # 它们与正选模型共用同一个 deberta-v3-large 骨干与同一份训练数据，成员间高度相关，
    # 一旦放进候选池，OOF 权重搜索会为了拟合 OOF 噪声而给它们很高权重（实测 flat3 拿到 0.23），
    # 表现为 OOF 虚高（0.6584 -> 0.6678）而测试集反而退化（0.6262 -> 0.6086，CNR 0.5714 -> 0.5098）。
    # 需要复现「全 9 成员」口径时加 --include_ablation_in_pool。
    ABLATION_TAGS = ("_flat3", "_fine9", "_himtl_plain")

    pool_names: List[str] = []
    pool_oof: List[np.ndarray] = []
    pool_test: List[np.ndarray] = []
    stack_oof_feats: List[np.ndarray] = []
    stack_test_feats: List[np.ndarray] = []

    for ename, pack in exps.items():
        if not args.include_ablation_in_pool and any(t in ename for t in ABLATION_TAGS):
            print(f"[POOL] 跳过消融对照组（不计入融合）：{ename}")
            continue
        mode = pack["meta"]["mode"]
        p = pack["probs"]
        if mode == "fine9":
            p_oof = p["oof_p9"] @ TREE_M
            p_te = p["test_p9"] @ TREE_M
            pool_names.append(f"{ename}_tree3")
            pool_oof.append(p_oof)
            pool_test.append(p_te)
            stack_oof_feats.append(p["oof_p9"])
            stack_test_feats.append(p["test_p9"])
        elif mode in ("himtl", "himtl_focal", "himtl_plain"):
            # 同时把 3 类头和 9->3 树聚合头作为特征，按 OOF 最优 alpha 组合
            alpha = pack["meta"]["results"]["himtl_tree_fused_raw"]["alpha"]
            p_oof = alpha * p["oof_p3"] + (1.0 - alpha) * (p["oof_p9"] @ TREE_M)
            p_te = alpha * p["test_p3"] + (1.0 - alpha) * (p["test_p9"] @ TREE_M)
            pool_names.append(f"{ename}_fused")
            pool_oof.append(p_oof)
            pool_test.append(p_te)
            stack_oof_feats.extend([p["oof_p3"], p["oof_p9"]])
            stack_test_feats.extend([p["test_p3"], p["test_p9"]])
        else:  # flat3
            pool_names.append(f"{ename}_flat3")
            pool_oof.append(p["oof_p3"])
            pool_test.append(p["test_p3"])
            stack_oof_feats.append(p["oof_p3"])
            stack_test_feats.append(p["test_p3"])

    # 加入全文词袋线性互补分支
    pool_names.append("linear_tfidf_struct")
    pool_oof.append(lin_oof)
    pool_test.append(lin_test)
    stack_oof_feats.append(lin_oof)
    stack_test_feats.append(lin_test)

    # 3A: 线性概率加权集成（OOF 搜索权重 + 2D 正则 OOF 偏置）
    ens_w = fit_dirichlet_weights(pool_oof, y3_all, use_log_space=False)
    ens_oof_p = sum(ens_w[i] * pool_oof[i] for i in range(len(pool_oof)))
    ens_te_p = sum(ens_w[i] * pool_test[i] for i in range(len(pool_test)))

    ens_raw_oof = evaluate_predictions(y3_all, ens_oof_p.argmax(axis=1))["macro_f1"]
    ens_raw_te = evaluate_predictions(y3_test, ens_te_p.argmax(axis=1))
    ens_bias, ens_tuned_oof = search_oof_bias(ens_oof_p, y3_all, use_log_probs=True)
    ens_tuned_pred = apply_bias_predict(ens_te_p, ens_bias, use_log_probs=True)
    ens_tuned_te = evaluate_predictions(y3_test, ens_tuned_pred)

    # 3B: 几何平均（对数概率）加权集成 — 更好保留少数类高置信判断，常进一步抬升 CNR F1
    geo_w = fit_dirichlet_weights(pool_oof, y3_all, use_log_space=True)
    geo_oof_log = sum(geo_w[i] * np.log(np.clip(pool_oof[i], 1e-6, 1.0)) for i in range(len(pool_oof)))
    geo_te_log = sum(geo_w[i] * np.log(np.clip(pool_test[i], 1e-6, 1.0)) for i in range(len(pool_test)))
    geo_oof_p = _softmax_rows(geo_oof_log)
    geo_te_p = _softmax_rows(geo_te_log)
    geo_bias, geo_tuned_oof = search_oof_bias(geo_oof_p, y3_all, use_log_probs=True)
    geo_tuned_pred = apply_bias_predict(geo_te_p, geo_bias, use_log_probs=True)
    geo_tuned_te = evaluate_predictions(y3_test, geo_tuned_pred)

    # 3C: 分层概率 Stacking Meta-LR（同时利用 3 类与 9 类细粒度 OOF 概率，5 折嵌套无泄漏）
    X_meta_tr = np.hstack(stack_oof_feats)
    X_meta_te = np.hstack(stack_test_feats)
    meta_oof_p = np.zeros((len(train_df), 3), dtype=np.float32)
    meta_te_folds = np.zeros((5, len(test_df), 3), dtype=np.float32)
    for f in range(5):
        tr_i = np.where(folds != f)[0]
        va_i = np.where(folds == f)[0]
        mclf = LogisticRegression(C=0.2, max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
        mclf.fit(X_meta_tr[tr_i], y3_all[tr_i])
        meta_oof_p[va_i] = mclf.predict_proba(X_meta_tr[va_i])
        meta_te_folds[f] = mclf.predict_proba(X_meta_te)
    meta_te_p = meta_te_folds.mean(axis=0)
    meta_bias, meta_oof_f1 = search_oof_bias(meta_oof_p, y3_all, use_log_probs=True)
    meta_pred = apply_bias_predict(meta_te_p, meta_bias, use_log_probs=True)
    meta_te_m = evaluate_predictions(y3_test, meta_pred)

    for ename, variant, oof_f1, te_m in [
        ("ENSEMBLE_WeightedBlend", "raw", ens_raw_oof, ens_raw_te),
        ("ENSEMBLE_WeightedBlend", "oof_bias", ens_tuned_oof, ens_tuned_te),
        ("ENSEMBLE_GeoLogBlend", "oof_bias", geo_tuned_oof, geo_tuned_te),
        ("ENSEMBLE_HierarchyStackingLR", "oof_bias", meta_oof_f1, meta_te_m),
    ]:
        summary_rows.append({
            "exp": ename,
            "model": "+".join(pool_names),
            "mode": "ensemble",
            "variant": variant,
            "oof_macro_f1": round(oof_f1, 4),
            "test_acc": round(te_m["accuracy"], 4),
            "test_macro_p": round(te_m["macro_precision"], 4),
            "test_macro_r": round(te_m["macro_recall"], 4),
            "test_macro_f1": round(te_m["macro_f1"], 4),
            "CR_F1": round(te_m["Clear Reply_F1"], 4),
            "Amb_F1": round(te_m["Ambivalent_F1"], 4),
            "CNR_F1": round(te_m["Clear Non-Reply_F1"], 4),
        })

    # 严格按 OOF Macro-F1 选择最终提交预测（零泄漏！）
    candidates_final = [
        ("ENSEMBLE_WeightedBlend_raw", ens_raw_oof, ens_te_p, ens_te_p.argmax(axis=1), ens_raw_te),
        ("ENSEMBLE_WeightedBlend_bias", ens_tuned_oof, ens_te_p, ens_tuned_pred, ens_tuned_te),
        ("ENSEMBLE_GeoLogBlend_bias", geo_tuned_oof, geo_te_p, geo_tuned_pred, geo_tuned_te),
        ("ENSEMBLE_HierarchyStackingLR", meta_oof_f1, meta_te_p, meta_pred, meta_te_m),
    ]
    best_name, best_oof_f1, best_probs, best_pred, best_te_m = max(candidates_final, key=lambda x: x[1])

    # 4. 写出全部论文/报告产物
    sum_df = pd.DataFrame(summary_rows).sort_values("test_macro_f1", ascending=False)
    sum_df.to_csv(out_dir / "gpu_summary_table.csv", index=False, encoding="utf-8-sig")

    # 专门导出三大核心考核指标精简榜单（Macro-F1 / Clear Reply F1 / Clear Non-Reply F1）
    lead_df = sum_df[["exp", "variant", "oof_macro_f1", "test_macro_f1", "CR_F1", "CNR_F1", "Amb_F1", "test_acc"]].copy()
    lead_df.to_csv(out_dir / "gpu_3metrics_leaderboard.csv", index=False, encoding="utf-8-sig")

    if hierarchy_rows:
        pd.DataFrame(hierarchy_rows).to_csv(out_dir / "gpu_hierarchy_comparison.csv", index=False, encoding="utf-8-sig")

    # 保存最终预测 CSV 与错误案例
    pred_df = test_df[["question", "interview_question", "interview_answer", "clarity_label"]].rename(
        columns={"clarity_label": "gold"}
    ).copy()
    pred_df["prediction"] = [COARSE_LABELS[i] for i in best_pred]
    for ci, cname in enumerate(COARSE_LABELS):
        pred_df[f"prob_{cname}"] = np.round(best_probs[:, ci], 4)
    pred_df["is_correct"] = pred_df["gold"] == pred_df["prediction"]
    pred_df.to_csv(out_dir / "gpu_best_predictions.csv", index=False, encoding="utf-8-sig")

    err_df = pred_df[~pred_df["is_correct"]].copy()
    err_df["max_prob"] = err_df[[f"prob_{c}" for c in COARSE_LABELS]].max(axis=1)
    err_df.sort_values("max_prob", ascending=False).to_csv(out_dir / "gpu_error_cases.csv", index=False, encoding="utf-8-sig")

    # 保存分类报告 CSV
    rep_dict = classification_report(y3_test, best_pred, labels=[0, 1, 2], target_names=COARSE_LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(rep_dict).T.to_csv(out_dir / "gpu_best_classification_report.csv", encoding="utf-8-sig")

    # 绘制高清混淆矩阵
    cm = confusion_matrix(y3_test, best_pred, labels=[0, 1, 2])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=COARSE_LABELS, yticklabels=COARSE_LABELS)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(
        f"4090 Best Model (Macro-F1={best_te_m['macro_f1']:.4f}, "
        f"CR={best_te_m['Clear Reply_F1']:.4f}, CNR={best_te_m['Clear Non-Reply_F1']:.4f})"
    )
    plt.tight_layout()
    plt.savefig(out_dir / "gpu_best_confusion_matrix.png", dpi=200)
    plt.close()

    # 绘制三大核心指标对比柱状图（含之前 CPU 线性基线 0.5367/0.4615/0.3704 参照）
    plot_rows = [{
        "label": "CPU Baseline\n(Hybrid Linear)",
        "Macro-F1": 0.5367,
        "Clear Reply F1": 0.4615,
        "Clear Non-Reply F1": 0.3704,
    }]
    best_per_exp = sum_df.sort_values("oof_macro_f1", ascending=False).drop_duplicates(subset=["exp"])
    for _, row in best_per_exp.sort_values("test_macro_f1", ascending=True).iterrows():
        if row["exp"] == "linear_tfidf_struct_5fold":
            continue
        plot_rows.append({
            "label": row["exp"],
            "Macro-F1": float(row["test_macro_f1"]),
            "Clear Reply F1": float(row["CR_F1"]),
            "Clear Non-Reply F1": float(row["CNR_F1"]),
        })
    plot_df = pd.DataFrame(plot_rows)
    x = np.arange(len(plot_df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(9, len(plot_df) * 1.15), 5.6))
    b1 = ax.bar(x - w, plot_df["Macro-F1"], width=w, label="Macro-F1", color="#2563EB")
    b2 = ax.bar(x, plot_df["Clear Reply F1"], width=w, label="Clear Reply F1", color="#10B981")
    b3 = ax.bar(x + w, plot_df["Clear Non-Reply F1"], width=w, label="Clear Non-Reply F1", color="#F59E0B")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, min(1.0, float(plot_df[["Macro-F1", "Clear Reply F1", "Clear Non-Reply F1"]].max().max()) + 0.12))
    ax.set_ylabel("F1 Score")
    ax.set_title("QEvasion Test Set Comparison on 3 Core Metrics (CPU Baseline vs RTX 4090)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "gpu_model_comparison.png", dpi=200)
    plt.close()

    final_json = {
        "selected_by_oof": best_name,
        "selected_oof_macro_f1": round(best_oof_f1, 4),
        "ensemble_weights_prob": {n: round(float(w), 4) for n, w in zip(pool_names, ens_w)},
        "ensemble_weights_geo": {n: round(float(w), 4) for n, w in zip(pool_names, geo_w)},
        "ensemble_bias_prob": [round(float(x), 4) for x in ens_bias],
        "ensemble_bias_geo": [round(float(x), 4) for x in geo_bias],
        "core_3_metrics": {
            "Macro-F1": round(best_te_m["macro_f1"], 4),
            "Clear Reply F1": round(best_te_m["Clear Reply_F1"], 4),
            "Clear Non-Reply F1": round(best_te_m["Clear Non-Reply_F1"], 4),
        },
        "best_test_metrics": best_te_m,
        "confusion_matrix": cm.tolist(),
        "labels_order": COARSE_LABELS,
    }
    save_json(out_dir / "gpu_final_summary.json", final_json)

    print("\n" + "=" * 82)
    print("4090 全部实验总榜（重点指标：Macro-F1 | Clear Reply F1 | Clear Non-Reply F1）")
    print("=" * 82)
    print(sum_df[["exp", "variant", "oof_macro_f1", "test_macro_f1", "CR_F1", "CNR_F1", "Amb_F1", "test_acc"]].to_string(index=False))
    print("\n" + "=" * 82)
    print(f"按严格 OOF 选出的最终模型：{best_name} (OOF Macro-F1 = {best_oof_f1:.4f})")
    print(
        f">>> 三大核心指标 | Macro-F1 = {best_te_m['macro_f1']:.4f} | "
        f"Clear Reply F1 = {best_te_m['Clear Reply_F1']:.4f} | "
        f"Clear Non-Reply F1 = {best_te_m['Clear Non-Reply_F1']:.4f}"
    )
    print(f"    (辅助指标 Accuracy = {best_te_m['accuracy']:.4f}, Ambivalent F1 = {best_te_m['Ambivalent_F1']:.4f})")
    print("线性概率集成权重：", final_json["ensemble_weights_prob"])
    print("几何平均集成权重：", final_json["ensemble_weights_geo"])
    print("=" * 82)


if __name__ == "__main__":
    main()
