"""step7：错误分析与泄漏对照

做四件事：
    1. 三个模型（TF-IDF / MiniLM / 改进）在同一测试集上的错误构成，重点看
       Ambivalent <-> Clear Reply 的双向混淆数——这是报告 5.4 节的核心证据
    2. 导出错例清单，并按"真实标签->预测标签"给每类挑一个最高置信度的样本，
       用于核对/重写表5
    3. 泄漏对照：同一份 TF-IDF 在"随机划分"和"按采访分组划分"下的 Macro-F1 差
    4. 字段可用性：test 的 president/title/date 是否为空、train 的总统分布，
       以及 TF-IDF 高权重词里 `answer yes` 这类拼接标记的来源

所有数字都从 outputs/ 下的预测文件读，不重新训练（除泄漏对照那一节）。
"""
from pathlib import Path
import json

import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

OUT = Path("outputs")
RANDOM_SEED = 42
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
SHORT = {"Clear Reply": "CR", "Ambivalent": "A", "Clear Non-Reply": "CNR"}


def summarize(name, pred_df):
    y, p = pred_df["gold"].values, pred_df["prediction"].values
    cm = pd.DataFrame(confusion_matrix(y, p, labels=LABELS), index=LABELS, columns=LABELS)
    errors = int((y != p).sum())
    a_cr = int(cm.loc["Ambivalent", "Clear Reply"] + cm.loc["Clear Reply", "Ambivalent"])
    a_cnr = int(cm.loc["Ambivalent", "Clear Non-Reply"] + cm.loc["Clear Non-Reply", "Ambivalent"])
    cr_cnr = int(cm.loc["Clear Reply", "Clear Non-Reply"] + cm.loc["Clear Non-Reply", "Clear Reply"])
    return {
        "model": name,
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro", zero_division=0)), 4),
        "errors": errors,
        "A<->CR": a_cr,
        "A<->CR_share_of_errors": round(a_cr / errors, 4) if errors else 0.0,
        "A_to_CR": int(cm.loc["Ambivalent", "Clear Reply"]),
        "CR_to_A": int(cm.loc["Clear Reply", "Ambivalent"]),
        "A<->CNR": a_cnr,
        "CR<->CNR": cr_cnr,
    }, cm


print("=" * 70)
print("1. 三个模型的错误构成")
print("=" * 70)

files = {
    "TF-IDF + LR": "tfidf_predictions.csv",
    "MiniLM + LR": "sentence_predictions.csv",
    "改进模型": "improvement_predictions.csv",
}

summaries, matrices = [], {}
for name, fname in files.items():
    path = OUT / fname
    if not path.exists():
        print(f"跳过 {name}：缺 {fname}")
        continue
    pred_df = pd.read_csv(path)
    row, cm = summarize(name, pred_df)
    summaries.append(row)
    matrices[name] = cm
    print(f"\n【{name}】Acc {row['accuracy']:.4f}  Macro-F1 {row['macro_f1']:.4f}  "
          f"错 {row['errors']} 条")
    print("  混淆矩阵（行=真实，列=预测）")
    print(cm.rename(index=SHORT, columns=SHORT).to_string())
    print(f"  A<->CR 合计 {row['A<->CR']} 条，占错误 {row['A<->CR_share_of_errors']:.1%}"
          f"（A→CR {row['A_to_CR']} / CR→A {row['CR_to_A']}，方向比 "
          f"{row['A_to_CR']}:{row['CR_to_A']}）")
    print(f"  A<->CNR {row['A<->CNR']} 条，CR<->CNR {row['CR<->CNR']} 条")

summary_df = pd.DataFrame(summaries)
summary_df.to_csv(OUT / "error_summary.csv", index=False, encoding="utf-8-sig")

print("\n" + summary_df.to_string(index=False))

print("\n" + "=" * 70)
print("2. 错例清单与表5 候选样本")
print("=" * 70)

imp = pd.read_csv(OUT / "improvement_predictions.csv")
imp["err_type"] = imp["gold"].map(SHORT) + "→" + imp["prediction"].map(SHORT)

conf_cols = [c for c in imp.columns if c.startswith("prob_")]
imp["confidence"] = imp[conf_cols].max(axis=1)
imp["is_error"] = imp["gold"] != imp["prediction"]

errors = imp[imp["is_error"]].sort_values("confidence", ascending=False)
errors_out = errors[
    ["gold", "prediction", "err_type", "confidence", "question", "interview_answer"]
].rename(columns={"gold": "真实标签", "prediction": "预测标签", "err_type": "误差类型"})
errors_out.to_csv(OUT / "error_analysis_samples.csv", index=False, encoding="utf-8-sig")
print(f"改进模型错误 {len(errors)} 条，已写入 outputs/error_analysis_samples.csv")
print("错误类型分布：")
print(errors["err_type"].value_counts().to_string())

# 表5 五条样本按"误差类型"各取一条最高置信度的，便于人工复核后替换
targets = ["A→CR", "CR→A", "A→CNR", "CNR→A"]
rows = []
for t in targets:
    sub = errors[errors["err_type"] == t]
    if sub.empty:
        continue
    r = sub.iloc[0]
    rows.append(
        {
            "误差类型": t,
            "真实标签": r["gold"],
            "预测标签": r["prediction"],
            "置信度": round(float(r["confidence"]), 3),
            "问题摘要": str(r["question"])[:60],
            "回答摘要": str(r["interview_answer"])[:80],
        }
    )
table5 = pd.DataFrame(rows)
table5.to_csv(OUT / "table5_candidates.csv", index=False, encoding="utf-8-sig")
print("\n表5 候选（每类一条最高置信度错误）：")
print(table5.to_string(index=False))

print("\n" + "=" * 70)
print("3. 泄漏对照：随机划分 vs 按采访分组划分")
print("=" * 70)

ds = load_dataset("ailsntua/QEvasion")
train_df = ds["train"].to_pandas().reset_index(drop=True)


def make_groups(df):
    url = df["url"].fillna("").astype(str).str.strip()
    title = df["title"].fillna("").astype(str).str.strip()
    g = url.mask(url.eq(""), title)
    return g.mask(g.eq(""), "row_" + df.index.astype(str))


def make_text(df):
    return (
        "QUESTION: " + df["question"].fillna("").astype(str)
        + " [SEP] ANSWER: " + df["interview_answer"].fillna("").astype(str)
    )


def fit_eval(sub, val):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_sub = vec.fit_transform(make_text(sub))
    x_val = vec.transform(make_text(val))
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
    clf.fit(x_sub, sub["clarity_label"])
    pred = clf.predict(x_val)
    return {
        "accuracy": round(float(accuracy_score(val["clarity_label"], pred)), 4),
        "macro_f1": round(float(f1_score(val["clarity_label"], pred, average="macro", zero_division=0)), 4),
    }


random_idx, random_val_idx = train_test_split(
    train_df.index, test_size=0.2, random_state=RANDOM_SEED, stratify=train_df["clarity_label"]
)
rnd = fit_eval(train_df.loc[random_idx], train_df.loc[random_val_idx])

group_idx, group_val_idx = next(
    GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED).split(
        train_df, train_df["clarity_label"], groups=make_groups(train_df)
    )
)
grp = fit_eval(train_df.iloc[group_idx], train_df.iloc[group_val_idx])

leak = pd.DataFrame(
    [
        {"划分方式": "随机 80/20", **rnd, "验证集条数": len(random_val_idx)},
        {"划分方式": "按 url/title 分组 80/20", **grp, "验证集条数": len(group_val_idx)},
    ]
)
leak["差值"] = ""
leak.loc[0, "差值"] = f"Macro-F1 高 {leak.loc[0,'macro_f1'] - leak.loc[1,'macro_f1']:+.4f}"
leak.to_csv(OUT / "leakage_check.csv", index=False, encoding="utf-8-sig")
print(leak.to_string(index=False))
print(f"\nMacro-F1 差 {leak.loc[0,'macro_f1'] - leak.loc[1,'macro_f1']:.4f}，"
      f"Accuracy 差 {leak.loc[0,'accuracy'] - leak.loc[1,'accuracy']:.4f}")

print("\n" + "=" * 70)
print("4. 字段可用性与 TF-IDF 高权重词来源")
print("=" * 70)

test_df = ds["test"].to_pandas()
for col in ["president", "title", "date", "url"]:
    if col in test_df.columns:
        empty = int((test_df[col].fillna("").astype(str).str.strip() == "").sum())
        print(f"test.{col:<10} 空值 {empty}/{len(test_df)}")

print("\ntrain.president 分布：")
print(train_df["president"].fillna("(空)").value_counts().to_string())

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
x = vec.fit_transform(make_text(train_df))
freq = pd.DataFrame(
    {"term": vec.get_feature_names_out(), "idf": vec.idf_}
).sort_values("idf").head(15)
print("\nIDF 最低（最普遍）的 15 个词条：")
print(freq.to_string(index=False))

field_check = {
    "test_president_empty": int((test_df["president"].fillna("").astype(str).str.strip() == "").sum()),
    "test_title_empty": int((test_df["title"].fillna("").astype(str).str.strip() == "").sum()),
    "test_n": int(len(test_df)),
    "train_president_counts": train_df["president"].fillna("(空)").value_counts().to_dict(),
    "leakage_random_macro_f1": rnd["macro_f1"],
    "leakage_group_macro_f1": grp["macro_f1"],
    "leakage_random_acc": rnd["accuracy"],
    "leakage_group_acc": grp["accuracy"],
}
json.dump(field_check, open(OUT / "error_analysis_meta.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

print("\n已写入：error_summary.csv, error_analysis_samples.csv, table5_candidates.csv,")
print("        leakage_check.csv, error_analysis_meta.json")
