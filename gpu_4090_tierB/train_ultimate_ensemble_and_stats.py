"""Tier B 严格嵌套 5 折 CV 零泄漏跨尺度集成 + 完整统计显著性与抗泄漏压力测试套件。

自动兼容并合并：
  - 既有 8 组 4090 编码器模型（无需重训）
  - 新增 Tier B 模型（Qwen2.5-7B / 14B QLoRA HiMTL、ModernBERT-large 1024、BGE-large HiMTL）
  - 同划分全文 TF-IDF + 16 维结构特征线性分支
  - 可选 BGE 折外同源隔离 kNN 原型纠偏（若存在 bge_large_himtl/oof_and_test_embs.npz）

全部集成方案均按【严格嵌套 5 折 GroupKFold OOF Macro-F1】零泄漏选优（消除非嵌套 OOF 过拟合），
并输出 10,000 次配对 Bootstrap p 值、精确 McNemar 检验、190 未见采访 vs 118 同源采访压力测试、
粗细头一致率、9 细类 OOF 去向、高置信错例表与高清图表。
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from common_gpu import (
    COARSE2ID,
    COARSE_LABELS,
    FINE_LABELS,
    FINE_TO_COARSE,
    RANDOM_SEED,
    TREE_M,
    apply_bias_predict,
    evaluate_predictions,
    load_qevasion_splits,
    paired_bootstrap_and_mcnemar,
    save_json,
    search_oof_bias,
    seed_everything,
)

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
            np.log1p(len(a)), np.log1p(len(q)), np.log1p(len(a) / max(len(q), 1)),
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
    def pair_str(df):
        return "QUESTION: " + df["question"].fillna("").astype(str) + " [SEP] ANSWER: " + df["interview_answer"].fillna("").astype(str)

    y3 = train_df["y3"].values
    s_tr, s_te = extract_struct(train_df), extract_struct(test_df)
    oof_p3 = np.zeros((len(train_df), 3), dtype=np.float32)
    te_f = np.zeros((5, len(test_df), 3), dtype=np.float32)
    for f in range(5):
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=120000)
        Xtr_t = vec.fit_transform(pair_str(train_df.iloc[ti]))
        Xva_t = vec.transform(pair_str(train_df.iloc[vi]))
        Xte_t = vec.transform(pair_str(test_df))
        sc = StandardScaler().fit(s_tr[ti])
        Xtr = sparse.hstack([Xtr_t, sparse.csr_matrix(sc.transform(s_tr[ti]))]).tocsr()
        Xva = sparse.hstack([Xva_t, sparse.csr_matrix(sc.transform(s_tr[vi]))]).tocsr()
        Xte = sparse.hstack([Xte_t, sparse.csr_matrix(sc.transform(s_te))]).tocsr()
        clf = LogisticRegression(C=0.4, max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED)
        clf.fit(Xtr, y3[ti])
        oof_p3[vi] = clf.predict_proba(Xva)
        te_f[f] = clf.predict_proba(Xte)
    return oof_p3, te_f.mean(axis=0)


def fit_nll_weights(oof_list: List[np.ndarray], y_true: np.ndarray, l2_reg: float = 0.03) -> np.ndarray:
    """严格凸对数损失（NLL）+ 轻量均匀先验 L2 正则，多模型下极难过拟合。"""
    k = len(oof_list)
    if k == 1:
        return np.array([1.0])
    u = 1.0 / k
    idx_n = np.arange(len(y_true))

    def obj(w):
        p = sum(w[i] * oof_list[i] for i in range(k))
        nll = -float(np.mean(np.log(np.clip(p[idx_n, y_true], 1e-7, 1.0))))
        return nll + l2_reg * float(np.sum((w - u) ** 2))

    res = minimize(
        obj, np.ones(k) / k, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(w.sum(), 1e-8)


def fit_dirichlet_weights(oof_list: List[np.ndarray], y_true: np.ndarray, n_trials: int = 2000) -> np.ndarray:
    k = len(oof_list)
    if k == 1:
        return np.array([1.0])
    rng = np.random.default_rng(RANDOM_SEED)
    cands = [np.ones(k) / k] + [np.eye(k)[i] for i in range(k)]
    cands.extend(rng.dirichlet(np.ones(k) * 1.2, size=n_trials))
    best_w, best_f = cands[0], -1.0
    for w in cands:
        p = sum(w[i] * oof_list[i] for i in range(k))
        f = f1_score(y_true, p.argmax(axis=1), average="macro", zero_division=0)
        if f > best_f:
            best_f, best_w = f, w
    for scale in (0.12, 0.04):
        for _ in range(300):
            w = np.clip(best_w + rng.normal(0, scale, size=k), 0.0, None)
            if w.sum() <= 0:
                continue
            w /= w.sum()
            f = f1_score(y_true, sum(w[i] * oof_list[i] for i in range(k)).argmax(axis=1), average="macro", zero_division=0)
            if f > best_f:
                best_f, best_w = f, w
    return best_w


def build_knn_oof_probs(oof_emb: np.ndarray, test_emb: np.ndarray, y3: np.ndarray, folds: np.ndarray, k: int = 25, temp: float = 0.08):
    """严格折外同源隔离的余弦 kNN 原型概率（训练集每折只检索其余 4 折，绝不检索自身或同场采访）。"""
    E_tr = oof_emb.astype(np.float32)
    E_tr /= np.maximum(np.linalg.norm(E_tr, axis=1, keepdims=True), 1e-6)
    E_te = test_emb.astype(np.float32)
    E_te /= np.maximum(np.linalg.norm(E_te, axis=1, keepdims=True), 1e-6)

    y_oh = np.eye(3, dtype=np.float32)[y3]
    oof_knn = np.zeros((len(y3), 3), dtype=np.float32)
    for f in range(5):
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        sim = E_tr[vi] @ E_tr[ti].T
        top_idx = np.argpartition(-sim, kth=min(k, len(ti) - 1), axis=1)[:, :k]
        rows = np.arange(len(vi))[:, None]
        top_sim = sim[rows, top_idx]
        w = np.exp((top_sim - top_sim.max(axis=1, keepdims=True)) / temp)
        w /= w.sum(axis=1, keepdims=True)
        oof_knn[vi] = np.einsum("ij,ijk->ik", w, y_oh[ti[top_idx]])

    sim_te = E_te @ E_tr.T
    top_idx_te = np.argpartition(-sim_te, kth=min(k, len(y3) - 1), axis=1)[:, :k]
    rows_te = np.arange(len(E_te))[:, None]
    top_sim_te = sim_te[rows_te, top_idx_te]
    w_te = np.exp((top_sim_te - top_sim_te.max(axis=1, keepdims=True)) / temp)
    w_te /= w_te.sum(axis=1, keepdims=True)
    te_knn = np.einsum("ij,ijk->ik", w_te, y_oh[top_idx_te])
    return oof_knn, te_knn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="gpu_outputs")
    ap.add_argument("--local_dataset_dir", default=None)
    args = ap.parse_args()

    seed_everything(RANDOM_SEED)
    out_dir = Path(args.output_dir)
    train_df, test_df, folds = load_qevasion_splits(args.local_dataset_dir, ref_output_dir=str(out_dir))
    y3_all = train_df["y3"].values
    y3_test = test_df["y3"].values
    seen_mask = test_df["url_seen_in_train"].values
    unseen_mask = ~seen_mask

    # 1. 扫描所有已完成的 5 折模型（排除纯 zero-shot 与 qnli_gpu）
    exps = {}
    summary_rows = []
    consistency_rows = []
    zeroshot_records = {}

    for sub in sorted(out_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_") or sub.name == "qnli_gpu":
            continue
        sf = sub / "summary.json"
        if not sf.exists():
            continue
        meta = json.loads(sf.read_text(encoding="utf-8"))
        if meta.get("mode") == "zeroshot":
            zeroshot_records[sub.name] = meta
            for rname, te in meta["results"].items():
                summary_rows.append({
                    "exp": sub.name, "family": "llm_zeroshot", "variant": rname,
                    "nested_oof_f1": np.nan, "oof_macro_f1": np.nan,
                    "test_macro_f1": round(te["macro_f1"], 4),
                    "CR_F1": round(te["Clear Reply_F1"], 4),
                    "CNR_F1": round(te["Clear Non-Reply_F1"], 4),
                    "Amb_F1": round(te["Ambivalent_F1"], 4),
                    "test_acc": round(te["accuracy"], 4),
                })
            continue

        pf = sub / "oof_and_test_probs.npz"
        if not pf.exists():
            continue
        with np.load(pf) as zf:
            probs = {k: zf[k] for k in zf.files}
        is_llm = meta.get("family") == "llm_qlora" or any(k in sub.name.lower() for k in ("qwen", "llama", "deepseek", "mistral"))
        fam = "llm_qlora" if is_llm else "encoder"
        exps[sub.name] = {"meta": meta, "probs": probs, "family": fam}

        # 统计粗细头一致率 argmax(p3) == argmax(p9 @ TREE_M)
        if meta["mode"] in ("himtl", "himtl_focal", "himtl_plain"):
            oof_c = float(np.mean(probs["oof_p3"].argmax(axis=1) == (probs["oof_p9"] @ TREE_M).argmax(axis=1)))
            te_c = float(np.mean(probs["test_p3"].argmax(axis=1) == (probs["test_p9"] @ TREE_M).argmax(axis=1)))
            consistency_rows.append({"exp": sub.name, "family": fam, "oof_consistency": round(oof_c, 4), "test_consistency": round(te_c, 4)})

        for rname, rval in meta["results"].items():
            te = rval["test"]
            summary_rows.append({
                "exp": sub.name, "family": fam, "variant": rname,
                "nested_oof_f1": round(rval["oof_macro_f1"], 4),
                "oof_macro_f1": round(rval["oof_macro_f1"], 4),
                "test_macro_f1": round(te["macro_f1"], 4),
                "CR_F1": round(te["Clear Reply_F1"], 4),
                "CNR_F1": round(te["Clear Non-Reply_F1"], 4),
                "Amb_F1": round(te["Ambivalent_F1"], 4),
                "test_acc": round(te["accuracy"], 4),
            })

    assert len(exps) >= 1, f"在 {out_dir} 中未找到任何已完成 5 折模型！"
    print(f"已加载 {len(exps)} 个已完成 5 折模型：{list(exps.keys())}")

    # 2. 全文 TF-IDF + 16 维结构线性分支
    lin_oof, lin_test = run_linear_oof_branch(train_df, test_df, folds)
    lin_b, lin_oof_f1 = search_oof_bias(lin_oof, y3_all)
    lin_pred = apply_bias_predict(lin_test, lin_b)
    lin_tm = evaluate_predictions(y3_test, lin_pred)
    summary_rows.append({
        "exp": "linear_tfidf_struct_5fold", "family": "linear", "variant": "oof_bias",
        "nested_oof_f1": round(lin_oof_f1, 4), "oof_macro_f1": round(lin_oof_f1, 4),
        "test_macro_f1": round(lin_tm["macro_f1"], 4), "CR_F1": round(lin_tm["Clear Reply_F1"], 4),
        "CNR_F1": round(lin_tm["Clear Non-Reply_F1"], 4), "Amb_F1": round(lin_tm["Ambivalent_F1"], 4),
        "test_acc": round(lin_tm["accuracy"], 4),
    })

    # 3. 构造核心集成候选池（排除消融弱对照组 fine9 / himtl_plain，保留所有主力异构模型）
    core_names, core_oof, core_te = [], [], []
    llm_names, llm_oof, llm_te = [], [], []
    enc_names, enc_oof, enc_te = [], [], []
    stack_oof, stack_te = [], []

    for en, pk in exps.items():
        mode = pk["meta"]["mode"]
        if mode in ("fine9", "himtl_plain"):
            continue
        p = pk["probs"]
        if mode in ("himtl", "himtl_focal"):
            # 同时吸收 head3 与 9->3 树软聚合（固定 0.65/0.35 避免额外 OOF 自由度，或按模型最优 alpha）
            alpha = float(pk["meta"]["results"].get("himtl_tree_fused_raw", {}).get("alpha", 0.7))
            po = alpha * p["oof_p3"] + (1.0 - alpha) * (p["oof_p9"] @ TREE_M)
            pt = alpha * p["test_p3"] + (1.0 - alpha) * (p["test_p9"] @ TREE_M)
            stack_oof.extend([p["oof_p3"], p["oof_p9"]])
            stack_te.extend([p["test_p3"], p["test_p9"]])
        else:  # flat3
            po, pt = p["oof_p3"], p["test_p3"]
            stack_oof.append(po)
            stack_te.append(pt)

        core_names.append(en)
        core_oof.append(po)
        core_te.append(pt)
        if pk["family"] == "llm_qlora":
            llm_names.append(en)
            llm_oof.append(po)
            llm_te.append(pt)
        else:
            enc_names.append(en)
            enc_oof.append(po)
            enc_te.append(pt)

    core_names_lin = core_names + ["linear_tfidf_struct"]
    core_oof_lin = core_oof + [lin_oof]
    core_te_lin = core_te + [lin_test]
    stack_oof.append(lin_oof)
    stack_te.append(lin_test)

    # 严格嵌套 5 折评估辅助函数
    candidates: List[Dict] = []

    def eval_weight_family(tag: str, names: List[str], o_list: List[np.ndarray], t_list: List[np.ndarray], fitter, use_bias: bool):
        n_oof_pred = np.zeros(len(y3_all), dtype=int)
        for f in range(5):
            ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
            wf = fitter([x[ti] for x in o_list], y3_all[ti])
            tr_p = sum(wf[i] * o_list[i][ti] for i in range(len(wf)))
            va_p = sum(wf[i] * o_list[i][vi] for i in range(len(wf)))
            if use_bias:
                bf, _ = search_oof_bias(tr_p, y3_all[ti])
                n_oof_pred[vi] = apply_bias_predict(va_p, bf)
            else:
                n_oof_pred[vi] = va_p.argmax(axis=1)
        nested_f1 = evaluate_predictions(y3_all, n_oof_pred)["macro_f1"]

        w_full = fitter(o_list, y3_all)
        oof_p = sum(w_full[i] * o_list[i] for i in range(len(w_full)))
        te_p = sum(w_full[i] * t_list[i] for i in range(len(w_full)))
        if use_bias:
            b_full, full_f1 = search_oof_bias(oof_p, y3_all)
            te_pred = apply_bias_predict(te_p, b_full)
            oof_pred = apply_bias_predict(oof_p, b_full)
        else:
            b_full = np.zeros(3)
            oof_pred = oof_p.argmax(axis=1)
            full_f1 = evaluate_predictions(y3_all, oof_pred)["macro_f1"]
            te_pred = te_p.argmax(axis=1)
        tm = evaluate_predictions(y3_test, te_pred)
        candidates.append({
            "name": tag, "nested_oof_f1": nested_f1, "full_oof_f1": full_f1,
            "oof_p": oof_p, "oof_pred": oof_pred, "test_p": te_p, "test_pred": te_pred,
            "test_m": tm, "weights": {n: round(float(v), 4) for n, v in zip(names, w_full)},
            "bias": [round(float(x), 4) for x in b_full],
        })

    # 候选 1 & 2: 凸 NLL 概率融合（极稳，推荐多模型首选）
    eval_weight_family("TIERB_NLL_ConvexBlend_raw", core_names_lin, core_oof_lin, core_te_lin, lambda ol, y: fit_nll_weights(ol, y, 0.03), False)
    eval_weight_family("TIERB_NLL_ConvexBlend_bias", core_names_lin, core_oof_lin, core_te_lin, lambda ol, y: fit_nll_weights(ol, y, 0.03), True)

    # 候选 3: Dirichlet 概率融合（与 v1 口径保持可比）
    eval_weight_family("TIERB_Dirichlet_ProbBlend_bias", core_names_lin, core_oof_lin, core_te_lin, lambda ol, y: fit_dirichlet_weights(ol, y, 1800), True)

    # 候选 4: 跨尺度 LLM + Encoder 双族低自由度融合（若有 7B/14B LLM 模型，允许 beta=1.0 纯 LLM）
    if llm_oof and enc_oof:
        # 族内先用凸 NLL 合并，再仅用 1 个标量 beta 融合 LLM 族与 Encoder 族
        n_oof_pred_b = np.zeros(len(y3_all), dtype=int)
        n_oof_pred_r = np.zeros(len(y3_all), dtype=int)
        for f in range(5):
            ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
            wl = fit_nll_weights([x[ti] for x in llm_oof], y3_all[ti], 0.02)
            we = fit_nll_weights([x[ti] for x in enc_oof], y3_all[ti], 0.04)
            lt, lv = sum(wl[i] * llm_oof[i][ti] for i in range(len(wl))), sum(wl[i] * llm_oof[i][vi] for i in range(len(wl)))
            et, ev = sum(we[i] * enc_oof[i][ti] for i in range(len(we))), sum(we[i] * enc_oof[i][vi] for i in range(len(we)))
            bb, bf_score = 0.7, -1.0
            for beta in np.linspace(0.2, 1.0, 17):
                sc = f1_score(y3_all[ti], (beta * lt + (1 - beta) * et).argmax(axis=1), average="macro", zero_division=0)
                if sc > bf_score:
                    bf_score, bb = sc, float(beta)
            n_oof_pred_r[vi] = (bb * lv + (1 - bb) * ev).argmax(axis=1)
            b_bias, _ = search_oof_bias(bb * lt + (1 - bb) * et, y3_all[ti])
            n_oof_pred_b[vi] = apply_bias_predict(bb * lv + (1 - bb) * ev, b_bias)
        nested_cs_b = evaluate_predictions(y3_all, n_oof_pred_b)["macro_f1"]
        nested_cs_r = evaluate_predictions(y3_all, n_oof_pred_r)["macro_f1"]

        wl_f = fit_nll_weights(llm_oof, y3_all, 0.02)
        we_f = fit_nll_weights(enc_oof, y3_all, 0.04)
        lo_f = sum(wl_f[i] * llm_oof[i] for i in range(len(wl_f)))
        lt_f = sum(wl_f[i] * llm_te[i] for i in range(len(wl_f)))
        eo_f = sum(we_f[i] * enc_oof[i] for i in range(len(we_f)))
        et_f = sum(we_f[i] * enc_te[i] for i in range(len(we_f)))
        best_beta, best_bf = 0.7, -1.0
        for beta in np.linspace(0.2, 1.0, 17):
            sc = f1_score(y3_all, (beta * lo_f + (1 - beta) * eo_f).argmax(axis=1), average="macro", zero_division=0)
            if sc > best_bf:
                best_bf, best_beta = sc, float(beta)
        cs_oof_p = best_beta * lo_f + (1 - best_beta) * eo_f
        cs_te_p = best_beta * lt_f + (1 - best_beta) * et_f
        cs_w = {
            "beta_llm_family": round(best_beta, 3),
            "llm_inner": {n: round(float(v), 4) for n, v in zip(llm_names, wl_f)},
            "enc_inner": {n: round(float(v), 4) for n, v in zip(enc_names, we_f)},
        }
        cs_raw_pred = cs_te_p.argmax(axis=1)
        candidates.append({
            "name": "TIERB_CrossScale_LLM_Enc_raw", "nested_oof_f1": nested_cs_r,
            "full_oof_f1": evaluate_predictions(y3_all, cs_oof_p.argmax(axis=1))["macro_f1"],
            "oof_p": cs_oof_p, "oof_pred": cs_oof_p.argmax(axis=1),
            "test_p": cs_te_p, "test_pred": cs_raw_pred,
            "test_m": evaluate_predictions(y3_test, cs_raw_pred),
            "weights": cs_w, "bias": [0.0, 0.0, 0.0],
        })
        cs_b, cs_full_f1 = search_oof_bias(cs_oof_p, y3_all)
        cs_pred = apply_bias_predict(cs_te_p, cs_b)
        candidates.append({
            "name": "TIERB_CrossScale_LLM_Enc_bias", "nested_oof_f1": nested_cs_b, "full_oof_f1": cs_full_f1,
            "oof_p": cs_oof_p, "oof_pred": apply_bias_predict(cs_oof_p, cs_b),
            "test_p": cs_te_p, "test_pred": cs_pred,
            "test_m": evaluate_predictions(y3_test, cs_pred),
            "weights": cs_w, "bias": [round(float(x), 4) for x in cs_b],
        })

    # 候选 5: 分层 Stacking Meta-LR（5 折嵌套，输入全部 3 类 + 9 类细粒度概率）
    Xm_tr, Xm_te = np.hstack(stack_oof), np.hstack(stack_te)
    meta_oof_p = np.zeros((len(y3_all), 3), dtype=np.float32)
    meta_te_f = np.zeros((5, len(y3_test), 3), dtype=np.float32)
    for f in range(5):
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        mclf = LogisticRegression(C=0.15, max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
        mclf.fit(Xm_tr[ti], y3_all[ti])
        meta_oof_p[vi] = mclf.predict_proba(Xm_tr[vi])
        meta_te_f[f] = mclf.predict_proba(Xm_te)
    meta_te_p = meta_te_f.mean(axis=0)
    mb, mf_full = search_oof_bias(meta_oof_p, y3_all)
    # 嵌套计算 meta bias 折外分
    meta_np = np.zeros(len(y3_all), dtype=int)
    for f in range(5):
        ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
        bf, _ = search_oof_bias(meta_oof_p[ti], y3_all[ti])
        meta_np[vi] = apply_bias_predict(meta_oof_p[vi], bf)
    meta_nested = evaluate_predictions(y3_all, meta_np)["macro_f1"]
    meta_pred = apply_bias_predict(meta_te_p, mb)
    candidates.append({
        "name": "TIERB_Hierarchy_StackingLR_bias", "nested_oof_f1": meta_nested, "full_oof_f1": mf_full,
        "oof_p": meta_oof_p, "oof_pred": apply_bias_predict(meta_oof_p, mb),
        "test_p": meta_te_p, "test_pred": meta_pred,
        "test_m": evaluate_predictions(y3_test, meta_pred),
        "weights": {"meta_lr_C": 0.15, "n_features": int(Xm_tr.shape[1])},
        "bias": [round(float(x), 4) for x in mb],
    })

    # 候选 6: 若存在 BGE-large 折外向量，测试折外同源隔离 kNN 原型纠偏（在当前最优候选之上）
    bge_emb_p = out_dir / "bge_large_himtl" / "oof_and_test_embs.npz"
    if bge_emb_p.exists():
        be = np.load(bge_emb_p)
        oof_knn, te_knn = build_knn_oof_probs(be["oof_emb"], be["test_emb"], y3_all, folds, k=25, temp=0.08)
        base_c = max(candidates, key=lambda c: c["nested_oof_f1"])
        bo, bt = base_c["oof_p"], base_c["test_p"]
        n_kp = np.zeros(len(y3_all), dtype=int)
        for f in range(5):
            ti, vi = np.where(folds != f)[0], np.where(folds == f)[0]
            bl, bs = 0.0, -1.0
            for lam in (0.0, 0.05, 0.10, 0.15, 0.20):
                sc = f1_score(y3_all[ti], ((1 - lam) * bo[ti] + lam * oof_knn[ti]).argmax(axis=1), average="macro", zero_division=0)
                if sc > bs:
                    bs, bl = sc, lam
            bf, _ = search_oof_bias((1 - bl) * bo[ti] + bl * oof_knn[ti], y3_all[ti])
            n_kp[vi] = apply_bias_predict((1 - bl) * bo[vi] + bl * oof_knn[vi], bf)
        nested_k = evaluate_predictions(y3_all, n_kp)["macro_f1"]
        bl_f, bs_f = 0.0, -1.0
        for lam in (0.0, 0.05, 0.10, 0.15, 0.20):
            sc = f1_score(y3_all, ((1 - lam) * bo + lam * oof_knn).argmax(axis=1), average="macro", zero_division=0)
            if sc > bs_f:
                bs_f, bl_f = sc, lam
        ko_p, kt_p = (1 - bl_f) * bo + bl_f * oof_knn, (1 - bl_f) * bt + bl_f * te_knn
        kb, kf = search_oof_bias(ko_p, y3_all)
        kp = apply_bias_predict(kt_p, kb)
        candidates.append({
            "name": "TIERB_BGE_kNN_Rectified_bias", "nested_oof_f1": nested_k, "full_oof_f1": kf,
            "oof_p": ko_p, "oof_pred": apply_bias_predict(ko_p, kb),
            "test_p": kt_p, "test_pred": kp,
            "test_m": evaluate_predictions(y3_test, kp),
            "weights": {"base": base_c["name"], "knn_lambda": bl_f, "k": 25},
            "bias": [round(float(x), 4) for x in kb],
        })

    for c in candidates:
        tm = c["test_m"]
        summary_rows.append({
            "exp": c["name"], "family": "ensemble", "variant": "nested_cv",
            "nested_oof_f1": round(c["nested_oof_f1"], 4),
            "oof_macro_f1": round(c["full_oof_f1"], 4),
            "test_macro_f1": round(tm["macro_f1"], 4),
            "CR_F1": round(tm["Clear Reply_F1"], 4),
            "CNR_F1": round(tm["Clear Non-Reply_F1"], 4),
            "Amb_F1": round(tm["Ambivalent_F1"], 4),
            "test_acc": round(tm["accuracy"], 4),
        })

    # 严格按【嵌套 5 折 OOF Macro-F1】选出最终主推模型（完全零泄漏！）
    best = max(candidates, key=lambda c: c["nested_oof_f1"])
    best_tm = best["test_m"]
    best_pred = best["test_pred"]
    best_probs = best["test_p"]

    # 4. 统计显著性检验（10,000 次配对 Bootstrap + 精确 McNemar）
    sig_tests = {}
    sig_tests["vs_linear_tfidf_5fold"] = paired_bootstrap_and_mcnemar(y3_test, lin_pred, best_pred)
    if "deberta_large_flat3" in exps:
        p_f3 = exps["deberta_large_flat3"]["probs"]["test_p3"].argmax(axis=1)
        sig_tests["vs_deberta_large_flat3"] = paired_bootstrap_and_mcnemar(y3_test, p_f3, best_pred)
    if "deberta_large_himtl" in exps:
        dm = exps["deberta_large_himtl"]["meta"]["results"]["head3_oof_bias"]
        p_dh = apply_bias_predict(exps["deberta_large_himtl"]["probs"]["test_p3"], np.array(dm["bias"]))
        sig_tests["vs_deberta_large_himtl_single"] = paired_bootstrap_and_mcnemar(y3_test, p_dh, best_pred)
    # 复现 v1 4090 集成 (0.6466) 作为直接对照，并记录其未见/同源压力测试与显著性
    v1_ref = {}
    v1_needed = {"deberta_large_himtl", "deberta_large_himtl_focal", "electra_large_himtl"}
    if v1_needed.issubset(exps.keys()):
        def _fused(en):
            a = float(exps[en]["meta"]["results"].get("himtl_tree_fused_raw", {}).get("alpha", 0.7))
            pr = exps[en]["probs"]
            return a * pr["test_p3"] + (1 - a) * (pr["test_p9"] @ TREE_M)
        v1_p = 0.6545 * _fused("deberta_large_himtl") + 0.1844 * _fused("deberta_large_himtl_focal") + 0.1365 * _fused("electra_large_himtl") + 0.0245 * lin_test
        v1_pred = apply_bias_predict(v1_p, np.array([0.08, 0.0, 0.0]))
        sig_tests["vs_v1_4090_ensemble_06466"] = paired_bootstrap_and_mcnemar(y3_test, v1_pred, best_pred)
        v1_hc = v1_p.max(axis=1) >= 0.80
        v1_ref = {
            "test_metrics": evaluate_predictions(y3_test, v1_pred),
            "unseen_190_metrics": evaluate_predictions(y3_test[unseen_mask], v1_pred[unseen_mask]),
            "seen_118_metrics": evaluate_predictions(y3_test[seen_mask], v1_pred[seen_mask]),
            "high_conf_ge_080_count": int(v1_hc.sum()),
            "high_conf_ge_080_error_count": int(np.sum(v1_pred[v1_hc] != y3_test[v1_hc])) if v1_hc.any() else 0,
            "high_conf_ge_080_error_rate": round(float(np.mean(v1_pred[v1_hc] != y3_test[v1_hc])), 4) if v1_hc.any() else 0.0,
            "vs_linear_tfidf_5fold": paired_bootstrap_and_mcnemar(y3_test, lin_pred, v1_pred),
        }

    # 5. 来源群体抗泄漏压力测试（190 未见采访 vs 118 同源采访 + 高置信错例率）
    max_conf = best_probs.max(axis=1)
    hc_mask = max_conf >= 0.80
    stress_test = {
        "n_unseen_url": int(unseen_mask.sum()),
        "n_seen_url": int(seen_mask.sum()),
        "unseen_metrics": evaluate_predictions(y3_test[unseen_mask], best_pred[unseen_mask]),
        "seen_metrics": evaluate_predictions(y3_test[seen_mask], best_pred[seen_mask]),
        "high_conf_ge_080_count": int(hc_mask.sum()),
        "high_conf_ge_080_error_count": int(np.sum(best_pred[hc_mask] != y3_test[hc_mask])) if hc_mask.any() else 0,
        "high_conf_ge_080_error_rate": round(float(np.mean(best_pred[hc_mask] != y3_test[hc_mask])), 4) if hc_mask.any() else 0.0,
    }

    # 6. 9 细类 OOF 去向诊断
    fine_rows = []
    for fl in FINE_LABELS:
        m = (train_df["evasion_label"] == fl).values
        pf = best["oof_pred"][m]
        fine_rows.append({
            "evasion_label": fl, "coarse_gold": FINE_TO_COARSE[fl], "n": int(m.sum()),
            "pred_CR": round(float((pf == 0).mean()), 4),
            "pred_Amb": round(float((pf == 1).mean()), 4),
            "pred_CNR": round(float((pf == 2).mean()), 4),
            "coarse_acc": round(float((pf == COARSE2ID[FINE_TO_COARSE[fl]]).mean()), 4),
        })
    pd.DataFrame(fine_rows).to_csv(out_dir / "tierB_fine_oof_diagnosis.csv", index=False, encoding="utf-8-sig")

    # 7. 保存总榜、预测、错例、分类报告与高清图
    sum_df = pd.DataFrame(summary_rows).sort_values("test_macro_f1", ascending=False)
    sum_df.to_csv(out_dir / "tierB_3metrics_leaderboard.csv", index=False, encoding="utf-8-sig")
    if consistency_rows:
        pd.DataFrame(consistency_rows).to_csv(out_dir / "tierB_coarse_fine_consistency.csv", index=False, encoding="utf-8-sig")

    pred_df = test_df[["question", "interview_question", "interview_answer", "clarity_label", "url_seen_in_train"]].rename(
        columns={"clarity_label": "gold"}
    ).copy()
    pred_df["test_idx"] = np.arange(len(pred_df))
    pred_df["prediction"] = [COARSE_LABELS[i] for i in best_pred]
    for ci, cn in enumerate(COARSE_LABELS):
        pred_df[f"prob_{cn}"] = np.round(best_probs[:, ci], 4)
    pred_df["is_correct"] = pred_df["gold"] == pred_df["prediction"]
    pred_df.to_csv(out_dir / "tierB_best_predictions.csv", index=False, encoding="utf-8-sig")
    err_df = pred_df[~pred_df["is_correct"]].copy()
    err_df["max_prob"] = err_df[[f"prob_{c}" for c in COARSE_LABELS]].max(axis=1)
    err_df.sort_values("max_prob", ascending=False).to_csv(out_dir / "tierB_error_cases.csv", index=False, encoding="utf-8-sig")

    rep = classification_report(y3_test, best_pred, labels=[0, 1, 2], target_names=COARSE_LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out_dir / "tierB_best_classification_report.csv", encoding="utf-8-sig")

    cm = confusion_matrix(y3_test, best_pred, labels=[0, 1, 2])
    plt.figure(figsize=(6.8, 5.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=COARSE_LABELS, yticklabels=COARSE_LABELS, annot_kws={"size": 13, "weight": "bold"})
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Tier B Best ({best['name']})\nMacro-F1={best_tm['macro_f1']:.4f} | CR={best_tm['Clear Reply_F1']:.4f} | CNR={best_tm['Clear Non-Reply_F1']:.4f}")
    plt.tight_layout()
    plt.savefig(out_dir / "tierB_best_confusion_matrix.png", dpi=220)
    plt.close()

    save_json(out_dir / "tierB_stats_report.json", {
        "selected_by_nested_oof": best["name"],
        "selected_nested_oof_macro_f1": round(best["nested_oof_f1"], 4),
        "selected_full_oof_macro_f1": round(best["full_oof_f1"], 4),
        "weights": best["weights"],
        "bias": best["bias"],
        "core_3_metrics": {
            "Macro-F1": round(best_tm["macro_f1"], 4),
            "Clear Reply F1": round(best_tm["Clear Reply_F1"], 4),
            "Clear Non-Reply F1": round(best_tm["Clear Non-Reply_F1"], 4),
        },
        "best_test_metrics": best_tm,
        "confusion_matrix": cm.tolist(),
        "cnr_to_cr_errors": int(cm[2, 0]),
        "all_ensemble_candidates": [
            {
                "name": c["name"],
                "nested_oof_f1": round(c["nested_oof_f1"], 4),
                "full_oof_f1": round(c["full_oof_f1"], 4),
                "test_macro_f1": round(c["test_m"]["macro_f1"], 4),
                "CR_F1": round(c["test_m"]["Clear Reply_F1"], 4),
                "Amb_F1": round(c["test_m"]["Ambivalent_F1"], 4),
                "CNR_F1": round(c["test_m"]["Clear Non-Reply_F1"], 4),
                "test_acc": round(c["test_m"]["accuracy"], 4),
            }
            for c in candidates
        ],
        "significance_tests": sig_tests,
        "v1_4090_reference_06466": v1_ref,
        "source_leakage_stress_test": stress_test,
        "coarse_fine_consistency": consistency_rows,
        "zeroshot_benchmarks": {k: v["results"] for k, v in zeroshot_records.items()},
    })

    print("\n" + "=" * 90)
    print("Tier B 全部模型与集成总榜（Top 18，按 Test Macro-F1 排序）")
    print("=" * 90)
    print(sum_df.head(18)[["exp", "family", "variant", "nested_oof_f1", "test_macro_f1", "CR_F1", "CNR_F1", "Amb_F1", "test_acc"]].to_string(index=False))
    print("\n" + "=" * 90)
    print(f"严格嵌套 5 折 OOF 选出最终方案：{best['name']} (Nested OOF = {best['nested_oof_f1']:.4f})")
    print(f">>> 三大核心指标 | Macro-F1 = {best_tm['macro_f1']:.4f} | CR = {best_tm['Clear Reply_F1']:.4f} | CNR = {best_tm['Clear Non-Reply_F1']:.4f} | Acc = {best_tm['accuracy']:.4f} | CNR->CR = {cm[2,0]}/23")
    print(f">>> 抗泄漏压力测试 | {stress_test['n_unseen_url']} 未见采访 Macro-F1={stress_test['unseen_metrics']['macro_f1']:.4f} (Acc={stress_test['unseen_metrics']['accuracy']:.4f}) | {stress_test['n_seen_url']} 同源采访 Macro-F1={stress_test['seen_metrics']['macro_f1']:.4f} | 高置信(>=0.8)错例={stress_test['high_conf_ge_080_error_count']}/{stress_test['high_conf_ge_080_count']}")
    for sk, sv in sig_tests.items():
        print(f">>> 显著性 {sk:<30}: delta={sv['delta_macro_f1']:+.4f}, boot_p(1s)={sv['bootstrap_p_onesided']:.5f}, McNemar(+{sv['mcnemar_rescued']}/-{sv['mcnemar_broken']}, p={sv['mcnemar_p_twosided']:.5f})")
    print("=" * 90)


if __name__ == "__main__":
    main()
