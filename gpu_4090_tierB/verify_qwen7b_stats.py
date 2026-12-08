"""主模型 Qwen2.5-7B-Instruct 5 折 QLoRA HiMTL (0.7484) 独立离线复算与统计检验脚本。

说明：
- 仓库中的 tierB_stats_report.json 由总控按自动 Nested OOF argmax 选出
  TIERB_BGE_kNN_Rectified_bias（Nested OOF=0.7116，测试集 0.6713）；
- 由于 0.7116 与单族低自由度 Qwen2.5-7B HiMTL（OOF=0.7062，仅 alpha 与 2 维偏置共 3 个标量）
  的差值 0.0054 远小于 5 折标准误（1 SE = 0.0239 / sqrt(5) ≈ 0.0107），按 1-SE 简约原则
  正文采用 Qwen2.5-7B 5 折 QLoRA HiMTL（树软融合 + OOF 偏置校准，Test Macro-F1=0.7484）
  为主推模型，并透明披露自动 argmax 集成结果（0.6713）。
- 本脚本直接读取已保存的 oof_and_test_probs.npz，在 CPU 上数秒内完整复算正文全部检验指标，
  输出 qwen7b_primary_stats.json 与 qwen7b_error_cases.csv（63 条真实错例）。
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from common_gpu import (
    COARSE_LABELS,
    TREE_M,
    apply_bias_predict,
    evaluate_predictions,
    load_qevasion_splits,
    paired_bootstrap_and_mcnemar,
    save_json,
)


def main():
    ap = argparse.ArgumentParser(description="复算 Qwen2.5-7B 主模型全部统计检验与分组指标")
    ap.add_argument(
        "--output_dir",
        default=str(REPO_ROOT / "gpu_outputs_tierB_stage1" / "gpu_outputs"),
        help="Tier B 阶段 1 gpu_outputs 目录路径",
    )
    ap.add_argument("--n_boot", type=int, default=10000, help="配对 Bootstrap 重采样次数")
    ap.add_argument("--seed", type=int, default=42, help="Bootstrap 随机种子")
    args = ap.parse_args()

    out_dir = Path(args.output_dir).resolve()
    train_df, test_df, folds = load_qevasion_splits(ref_output_dir=str(out_dir))
    y_tr = train_df["y3"].values
    y_te = test_df["y3"].values

    # 1. 读取 Qwen2.5-7B-Instruct 5 折 QLoRA HiMTL 概率与配置
    q7_meta = json.loads((out_dir / "qwen7b_himtl_qlora" / "summary.json").read_text(encoding="utf-8"))
    q7_npz = np.load(out_dir / "qwen7b_himtl_qlora" / "oof_and_test_probs.npz")
    alpha = float(q7_meta["results"]["himtl_tree_fused_oof_bias"]["alpha"])
    bias = np.array(q7_meta["results"]["himtl_tree_fused_oof_bias"]["bias"], dtype=np.float64)

    oof_p_fused = alpha * q7_npz["oof_p3"] + (1.0 - alpha) * (q7_npz["oof_p9"] @ TREE_M)
    te_p_fused = alpha * q7_npz["test_p3"] + (1.0 - alpha) * (q7_npz["test_p9"] @ TREE_M)

    oof_pred = apply_bias_predict(oof_p_fused, bias)
    te_pred_raw = te_p_fused.argmax(axis=1)
    te_pred_bias = apply_bias_predict(te_p_fused, bias)

    cm = confusion_matrix(y_te, te_pred_bias, labels=[0, 1, 2])
    fold_vals = [float(f["best_val_f1"]) for f in q7_meta["folds"]]
    val_mean = statistics.mean(fold_vals)
    val_std = statistics.stdev(fold_vals)
    val_se = val_std / (len(fold_vals) ** 0.5)

    # 2. 1-SE 简约原则对照（读取自动 argmax 集成结果）
    auto_stats = json.loads((out_dir / "tierB_stats_report.json").read_text(encoding="utf-8"))
    auto_nested_oof = float(auto_stats["selected_nested_oof_macro_f1"])
    q7_oof_f1 = float(evaluate_predictions(y_tr, oof_pred)["macro_f1"])

    # 3. 构造各对照组测试集预测（均直接来自原始保存文件）
    def load_npz_meta(name: str):
        m = json.loads((out_dir / name / "summary.json").read_text(encoding="utf-8"))
        z = np.load(out_dir / name / "oof_and_test_probs.npz")
        return m, z

    dm_h, dz_h = load_npz_meta("deberta_large_himtl")
    dm_f, dz_f = load_npz_meta("deberta_large_himtl_focal")
    dm_e, dz_e = load_npz_meta("electra_large_himtl")
    _, dz_flat = load_npz_meta("deberta_large_flat3")

    pred_flat3 = dz_flat["test_p3"].argmax(axis=1)
    pred_deb_himtl = apply_bias_predict(
        dz_h["test_p3"],
        np.array(dm_h["results"]["head3_oof_bias"]["bias"], dtype=np.float64),
    )

    # 复现 v1 4090 异构概率加权集成 (0.6466)：复用 train_ultimate_ensemble_and_stats 的词袋+结构线性分支
    from train_ultimate_ensemble_and_stats import run_linear_oof_branch
    _, lin_test = run_linear_oof_branch(train_df, test_df, folds)
    pred_lin = lin_test.argmax(axis=1)

    def _fused(m, z):
        a = float(m["results"].get("himtl_tree_fused_raw", {}).get("alpha", 0.7))
        return a * z["test_p3"] + (1.0 - a) * (z["test_p9"] @ TREE_M)

    v1_p = (
        0.6545 * _fused(dm_h, dz_h)
        + 0.1844 * _fused(dm_f, dz_f)
        + 0.1365 * _fused(dm_e, dz_e)
        + 0.0245 * lin_test
    )
    pred_v1 = apply_bias_predict(v1_p, np.array([0.08, 0.0, 0.0]))
    v1_f1 = evaluate_predictions(y_te, pred_v1)["macro_f1"]

    # 零样本 3 提示集成
    zs_npz = np.load(out_dir / "qwen7b_zeroshot" / "zeroshot_test_probs.npz")
    zs_keys = list(zs_npz.keys())
    if "3prompt_ensemble" in zs_npz:
        pred_zs3 = zs_npz["3prompt_ensemble"].argmax(axis=1)
    elif {"standard", "taxonomy", "pragmatic"}.issubset(zs_keys):
        pred_zs3 = ((zs_npz["standard"] + zs_npz["taxonomy"] + zs_npz["pragmatic"]) / 3.0).argmax(axis=1)
    else:
        pred_zs3 = None

    # 4. 10,000 次配对 Bootstrap + 精确 McNemar
    sig = {
        "vs_v1_4090_ensemble_06466": paired_bootstrap_and_mcnemar(y_te, pred_v1, te_pred_bias, args.n_boot, args.seed),
        "raw_vs_v1_4090_ensemble_06466": paired_bootstrap_and_mcnemar(y_te, pred_v1, te_pred_raw, args.n_boot, args.seed),
        "vs_deberta_large_himtl_06298": paired_bootstrap_and_mcnemar(y_te, pred_deb_himtl, te_pred_bias, args.n_boot, args.seed),
        "vs_deberta_large_flat3_06123": paired_bootstrap_and_mcnemar(y_te, pred_flat3, te_pred_bias, args.n_boot, args.seed),
        "vs_linear_tfidf_5fold": paired_bootstrap_and_mcnemar(y_te, pred_lin, te_pred_bias, args.n_boot, args.seed),
    }
    if pred_zs3 is not None:
        sig["vs_qwen7b_zeroshot_3prompt"] = paired_bootstrap_and_mcnemar(y_te, pred_zs3, te_pred_bias, args.n_boot, args.seed)

    # 5. 来源抗泄漏压力测试（190 未见采访 vs 118 同源采访）与高置信错例率
    tr_urls = set(train_df["url"].fillna("").astype(str).str.strip()) - {""}
    te_urls = test_df["url"].fillna("").astype(str).str.strip()
    seen_mask = te_urls.isin(tr_urls).values
    unseen_mask = ~seen_mask
    max_p = te_p_fused.max(axis=1)
    hc90 = max_p >= 0.90
    hc80 = max_p >= 0.80

    # 6. 测试集回答词数三段 & 训练集 5 折 OOF 分总统统计
    ans_words = test_df["interview_answer"].fillna("").astype(str).str.split().str.len().values
    len_buckets = {}
    for label, mask in [
        ("short_lt_150", ans_words < 150),
        ("mid_150_350", (ans_words >= 150) & (ans_words < 350)),
        ("long_ge_350", ans_words >= 350),
    ]:
        len_buckets[label] = {
            "n": int(mask.sum()),
            "class_counts": {COARSE_LABELS[c]: int(np.sum(y_te[mask] == c)) for c in range(3)},
            "metrics": evaluate_predictions(y_te[mask], te_pred_bias[mask]),
        }

    pres_oof = {}
    for pres, grp in train_df.groupby("president"):
        idx = grp.index.values
        pres_oof[str(pres)] = {
            "n": int(len(idx)),
            "metrics": evaluate_predictions(y_tr[idx], oof_pred[idx]),
        }

    # 7. 粗细双头一致率
    cons_oof = float(np.mean(q7_npz["oof_p3"].argmax(axis=1) == (q7_npz["oof_p9"] @ TREE_M).argmax(axis=1)))
    cons_te = float(np.mean(q7_npz["test_p3"].argmax(axis=1) == (q7_npz["test_p9"] @ TREE_M).argmax(axis=1)))

    # 8. 导出 63 条 Qwen2.5-7B 真实测试集错例 CSV
    err_rows = []
    for i in range(len(test_df)):
        if te_pred_bias[i] != y_te[i]:
            row = test_df.iloc[i]
            err_rows.append({
                "test_idx": i,
                "gold_label": COARSE_LABELS[int(y_te[i])],
                "pred_label": COARSE_LABELS[int(te_pred_bias[i])],
                "p_CR": round(float(te_p_fused[i, 0]), 4),
                "p_Amb": round(float(te_p_fused[i, 1]), 4),
                "p_CNR": round(float(te_p_fused[i, 2]), 4),
                "answer_words": int(ans_words[i]),
                "seen_url": bool(seen_mask[i]),
                "annotator1": str(row.get("annotator1", "")),
                "annotator2": str(row.get("annotator2", "")),
                "annotator3": str(row.get("annotator3", "")),
                "question": str(row.get("question", ""))[:200],
            })
    err_path = out_dir / "qwen7b_error_cases.csv"
    pd.DataFrame(err_rows).to_csv(err_path, index=False, encoding="utf-8-sig")

    report = {
        "primary_model": "qwen7b_himtl_qlora (himtl_tree_fused_oof_bias)",
        "selection_protocol_note": (
            "按 1-SE 简约原则选定单族低自由度 Qwen2.5-7B HiMTL（仅 alpha=0.8 与 2 维偏置共 3 个标量）；"
            "tierB_stats_report.json 中自动 Nested OOF argmax 选出 TIERB_BGE_kNN_Rectified_bias"
            f"（Nested OOF={auto_nested_oof:.4f}，Test={auto_stats['best_test_metrics']['macro_f1']:.4f}），"
            f"两者 OOF 差值 {auto_nested_oof - q7_oof_f1:+.4f} 小于 5 折标准误 1 SE={val_se:.4f}。"
        ),
        "alpha": alpha,
        "oof_bias": [round(float(x), 4) for x in bias],
        "five_fold_val_f1": fold_vals,
        "five_fold_val_mean": round(val_mean, 4),
        "five_fold_val_std_sample": round(val_std, 4),
        "five_fold_val_se": round(val_se, 4),
        "oof_macro_f1": round(q7_oof_f1, 4),
        "auto_argmax_nested_oof_model": auto_stats["selected_by_nested_oof"],
        "auto_argmax_nested_oof_f1": round(auto_nested_oof, 4),
        "auto_argmax_test_macro_f1": round(float(auto_stats["best_test_metrics"]["macro_f1"]), 4),
        "test_metrics_oof_bias": evaluate_predictions(y_te, te_pred_bias),
        "test_metrics_raw": evaluate_predictions(y_te, te_pred_raw),
        "v1_reconstructed_macro_f1": round(float(v1_f1), 4),
        "confusion_matrix_CR_Amb_CNR": cm.tolist(),
        "total_errors": int(np.sum(te_pred_bias != y_te)),
        "cnr_to_cr_errors": int(cm[2, 0]),
        "cr_to_cnr_errors": int(cm[0, 2]),
        "coarse_fine_consistency_oof": round(cons_oof, 4),
        "coarse_fine_consistency_test": round(cons_te, 4),
        "significance_tests_10000_boot": sig,
        "source_leakage_stress_test": {
            "unseen_n": int(unseen_mask.sum()),
            "unseen_metrics": evaluate_predictions(y_te[unseen_mask], te_pred_bias[unseen_mask]),
            "seen_n": int(seen_mask.sum()),
            "seen_metrics": evaluate_predictions(y_te[seen_mask], te_pred_bias[seen_mask]),
            "high_conf_ge_090": {"n": int(hc90.sum()), "errors": int(np.sum(te_pred_bias[hc90] != y_te[hc90]))},
            "high_conf_ge_080": {"n": int(hc80.sum()), "errors": int(np.sum(te_pred_bias[hc80] != y_te[hc80]))},
        },
        "test_length_buckets_words": len_buckets,
        "train_oof_by_president": pres_oof,
    }

    out_json = out_dir / "qwen7b_primary_stats.json"
    save_json(out_json, report)
    print(f"[OK] Saved {out_json.name} & {err_path.name} ({len(err_rows)} errors)")
    print(f"  Test MF1={report['test_metrics_oof_bias']['macro_f1']:.4f} | Acc={report['test_metrics_oof_bias']['accuracy']:.4f} | CM={cm.tolist()}")
    print(f"  1-SE check: delta_oof={auto_nested_oof - q7_oof_f1:+.4f} vs 1 SE={val_se:.4f}")
    for sk, sv in sig.items():
        print(f"  {sk:32s}: delta={sv['delta_macro_f1']:+.4f} CI95={sv['bootstrap_ci95']} p2s={sv['bootstrap_p_twosided']:.5f} McNemar(+{sv['mcnemar_rescued']}/-{sv['mcnemar_broken']}, p={sv['mcnemar_p_twosided']:.5f})")


if __name__ == "__main__":
    main()
