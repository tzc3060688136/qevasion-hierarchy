"""step5：QNLI 迁移数据的基本统计

对应报告表1 的两行"迁移数据-train / 迁移验证集"：
    104743 / 5463 条，无缺失，平均问题长度 58.54 / 58.93，平均句子长度 165.63 / 171.21

长度一律按字符数统计（与 QEvasion 统计口径一致），不使用分词后的 token 数，
这样表1 的四行可以直接横向比较。
"""
from pathlib import Path
import json

import pandas as pd
from datasets import load_dataset

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

qnli = load_dataset("nyu-mll/glue", "qnli")
train, valid = qnli["train"], qnli["validation"]

rows = []
for name, split in [("迁移数据-train", train), ("迁移验证集", valid)]:
    df = split.to_pandas()
    q_len = df["question"].fillna("").astype(str).str.len()
    s_len = df["sentence"].fillna("").astype(str).str.len()

    rows.append(
        {
            "数据划分": name,
            "样本数": len(df),
            "缺失样本": int(df[["question", "sentence"]].isna().any(axis=1).sum()),
            "平均问题长度": round(float(q_len.mean()), 2),
            "平均回答长度": round(float(s_len.mean()), 2),
            "最长问题": int(q_len.max()),
            "最长回答": int(s_len.max()),
        }
    )

    print(f"\n===== {name} =====")
    print("样本数：", len(df))
    print("字段：", df.columns.tolist())
    print("缺失：", int(df[["question", "sentence"]].isna().any(axis=1).sum()))
    print(f"问题长度 均值 {q_len.mean():.2f} / 最长 {q_len.max()}")
    print(f"句子长度 均值 {s_len.mean():.2f} / 最长 {s_len.max()}")
    print("标签分布：")
    print(df["label"].value_counts().rename({0: "entailment", 1: "not_entailment"}))

stats = pd.DataFrame(rows)
stats.to_csv(OUT / "qnli_statistics.csv", index=False, encoding="utf-8-sig")

label_counts = pd.concat(
    [
        qnli[split]
        .to_pandas()["label"]
        .value_counts()
        .rename({0: "entailment", 1: "not_entailment"})
        .rename(split)
        for split in ["train", "validation"]
    ],
    axis=1,
).fillna(0).astype(int)
label_counts.to_csv(OUT / "qnli_label_counts.csv", encoding="utf-8-sig")

print("\n" + stats.to_string(index=False))
print("\n" + label_counts.to_string())

json.dump(
    {
        "train": int(len(train)),
        "validation": int(len(valid)),
        "avg_question_len_train": float(rows[0]["平均问题长度"]),
        "avg_sentence_len_train": float(rows[0]["平均回答长度"]),
        "avg_question_len_valid": float(rows[1]["平均问题长度"]),
        "avg_sentence_len_valid": float(rows[1]["平均回答长度"]),
    },
    open(OUT / "qnli_statistics.json", "w", encoding="utf-8"),
    ensure_ascii=False,
    indent=2,
)
print("\n已写入 outputs/qnli_statistics.csv、outputs/qnli_label_counts.csv")
