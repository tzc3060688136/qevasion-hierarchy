from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import load_dataset


OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

dataset = load_dataset("ailsntua/QEvasion")

stats = []
all_labels = []
all_evasion = []
all_lengths = []
all_groups = []

for split in ["train", "test"]:
    df = dataset[split].to_pandas()

    question = df["question"].fillna("").astype(str).str.strip()
    answer = df["interview_answer"].fillna("").astype(str).str.strip()

    df["question_len"] = question.str.len()
    df["answer_len"] = answer.str.len()

    pair = question + "\t" + answer

    stats.append({
        "split": split,
        "样本数": len(df),
        "问题缺失数": int(question.eq("").sum()),
        "回答缺失数": int(answer.eq("").sum()),
        "重复问答数": int(pair.duplicated().sum()),
        "平均问题长度": round(df["question_len"].mean(), 2),
        "平均回答长度": round(df["answer_len"].mean(), 2),
    })

    label_count = (
        df["clarity_label"]
        .value_counts()
        .rename_axis("label")
        .reset_index(name="count")
    )
    label_count["split"] = split
    all_labels.append(label_count)

    evasion = df["evasion_label"].fillna("").astype(str).str.strip()
    evasion_count = (
        evasion[evasion != ""]
        .value_counts()
        .rename_axis("label")
        .reset_index(name="count")
    )
    evasion_count["split"] = split
    all_evasion.append(evasion_count)

    length_part = df[["clarity_label", "question_len", "answer_len"]].copy()
    length_part["split"] = split
    all_lengths.append(length_part)

    group = df["url"].fillna("").astype(str).str.strip()
    group = group.mask(
        group.eq(""),
        df["title"].fillna("").astype(str).str.strip()
    )
    group = group.mask(
        group.eq(""),
        "row_" + df.index.astype(str)
    )

    group_count = group.value_counts().rename_axis("group").reset_index(name="count")
    group_count["split"] = split
    all_groups.append(group_count)

pd.DataFrame(stats).to_csv(
    OUT / "data_statistics.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(all_labels, ignore_index=True).to_csv(
    OUT / "clarity_label_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(all_evasion, ignore_index=True).to_csv(
    OUT / "evasion_label_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.concat(all_groups, ignore_index=True).to_csv(
    OUT / "group_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

sns.set_theme(style="whitegrid")

# 图1：清晰度标签分布
label_df = pd.concat(all_labels, ignore_index=True)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=label_df,
    x="label",
    y="count",
    hue="split"
)
plt.title("Clarity Label Distribution")
plt.xlabel("Clarity Label")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(OUT / "fig1_clarity_distribution.png", dpi=200)
plt.close()

# 图2：细粒度回避标签分布
evasion_df = pd.concat(all_evasion, ignore_index=True)

plt.figure(figsize=(11, 5))
sns.barplot(
    data=evasion_df,
    x="label",
    y="count",
    hue="split"
)
plt.title("Evasion Label Distribution")
plt.xlabel("Evasion Label")
plt.ylabel("Count")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(OUT / "fig2_evasion_distribution.png", dpi=200)
plt.close()

# 图3：问题和回答长度
length_df = pd.concat(all_lengths, ignore_index=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.boxplot(
    data=length_df,
    x="clarity_label",
    y="question_len",
    hue="split",
    showfliers=False,
    ax=axes[0]
)
axes[0].set_title("Question Length by Clarity Label")
axes[0].tick_params(axis="x", rotation=20)

sns.boxplot(
    data=length_df,
    x="clarity_label",
    y="answer_len",
    hue="split",
    showfliers=False,
    ax=axes[1]
)
axes[1].set_title("Answer Length by Clarity Label")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(OUT / "fig3_length_distribution.png", dpi=200)
plt.close()

print("\n数据统计：")
print(pd.DataFrame(stats))

print("\n输出文件：")
for path in sorted(OUT.iterdir()):
    print(path)