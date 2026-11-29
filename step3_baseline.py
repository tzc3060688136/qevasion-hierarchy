from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import load_dataset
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


OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

RANDOM_SEED = 42


def make_text(df):
    question = df["question"].fillna("").astype(str)
    answer = df["interview_answer"].fillna("").astype(str)

    return (
        "QUESTION: " + question +
        " [SEP] ANSWER: " + answer
    )


def make_groups(df):
    url = df["url"].fillna("").astype(str).str.strip()
    title = df["title"].fillna("").astype(str).str.strip()

    group = url.mask(url.eq(""), title)
    group = group.mask(
        group.eq(""),
        "row_" + df.index.astype(str)
    )
    return group


def evaluate(model, x, y):
    pred = model.predict(x)

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(
            precision_score(y, pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y, pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y, pred, average="macro", zero_division=0)
        ),
    }


dataset = load_dataset("ailsntua/QEvasion")

train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

# 按 url/title 分组划分验证集，避免同一采访泄漏
groups = make_groups(train_df)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=RANDOM_SEED
)

train_idx, valid_idx = next(
    splitter.split(
        train_df,
        train_df["clarity_label"],
        groups=groups
    )
)

subtrain_df = train_df.iloc[train_idx].reset_index(drop=True)
valid_df = train_df.iloc[valid_idx].reset_index(drop=True)

configs = [
    {
        "name": "unigram_none",
        "ngram_range": (1, 1),
        "class_weight": None,
    },
    {
        "name": "unigram_balanced",
        "ngram_range": (1, 1),
        "class_weight": "balanced",
    },
    {
        "name": "bigram_none",
        "ngram_range": (1, 2),
        "class_weight": None,
    },
    {
        "name": "bigram_balanced",
        "ngram_range": (1, 2),
        "class_weight": "balanced",
    },
]

validation_results = []

for config in configs:
    vectorizer = TfidfVectorizer(
        ngram_range=config["ngram_range"],
        min_df=2,
        sublinear_tf=True,
    )

    x_subtrain = vectorizer.fit_transform(make_text(subtrain_df))
    x_valid = vectorizer.transform(make_text(valid_df))

    model = LogisticRegression(
        max_iter=2000,
        class_weight=config["class_weight"],
        random_state=RANDOM_SEED,
    )

    model.fit(
        x_subtrain,
        subtrain_df["clarity_label"]
    )

    metrics = evaluate(
        model,
        x_valid,
        valid_df["clarity_label"]
    )

    result = {
        "config": config["name"],
        "ngram_range": str(config["ngram_range"]),
        "class_weight": config["class_weight"],
        "vocab_size": len(vectorizer.vocabulary_),
        **metrics,
    }

    validation_results.append(result)
    print(result)

validation_results_df = pd.DataFrame(validation_results)
validation_results_df.to_csv(
    OUT / "tfidf_validation_results.csv",
    index=False,
    encoding="utf-8-sig",
)

best_result = max(
    validation_results,
    key=lambda item: item["macro_f1"]
)

print("\n最佳配置：")
print(best_result)

# 在完整训练集上重新训练最佳模型
best_ngram = (
    (1, 1)
    if best_result["ngram_range"] == "(1, 1)"
    else (1, 2)
)

vectorizer = TfidfVectorizer(
    ngram_range=best_ngram,
    min_df=2,
    sublinear_tf=True,
)

x_train = vectorizer.fit_transform(make_text(train_df))
x_test = vectorizer.transform(make_text(test_df))

final_model = LogisticRegression(
    max_iter=2000,
    class_weight=best_result["class_weight"],
    random_state=RANDOM_SEED,
)

final_model.fit(
    x_train,
    train_df["clarity_label"]
)

test_metrics = evaluate(
    final_model,
    x_test,
    test_df["clarity_label"]
)

test_metrics["model"] = "TF-IDF + Logistic Regression"
test_metrics["best_config"] = best_result["config"]
test_metrics["vocab_size"] = len(vectorizer.vocabulary_)

with open(
    OUT / "tfidf_test_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        test_metrics,
        f,
        ensure_ascii=False,
        indent=2
    )

test_pred = final_model.predict(x_test)
test_prob = final_model.predict_proba(x_test)

predictions = test_df[
    ["question", "interview_answer", "clarity_label"]
].copy()

predictions = predictions.rename(
    columns={"clarity_label": "gold"}
)

predictions["prediction"] = test_pred

for i, label in enumerate(final_model.classes_):
    predictions[f"prob_{label}"] = test_prob[:, i]

predictions.to_csv(
    OUT / "tfidf_predictions.csv",
    index=False,
    encoding="utf-8-sig",
)

report = classification_report(
    test_df["clarity_label"],
    test_pred,
    output_dict=True,
    zero_division=0,
)

pd.DataFrame(report).T.to_csv(
    OUT / "tfidf_classification_report.csv",
    encoding="utf-8-sig"
)

labels = list(final_model.classes_)
cm = confusion_matrix(
    test_df["clarity_label"],
    test_pred,
    labels=labels
)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("TF-IDF Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig(
    OUT / "tfidf_confusion_matrix.png",
    dpi=200
)
plt.close()

joblib.dump(
    vectorizer,
    OUT / "tfidf_vectorizer.joblib"
)

joblib.dump(
    final_model,
    OUT / "tfidf_model.joblib"
)

print("\n测试集结果：")
print(test_metrics)

print("\n已生成文件：")
for path in sorted(OUT.iterdir()):
    if path.name.startswith("tfidf_"):
        print(path)