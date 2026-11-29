from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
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
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def make_groups(df):
    url = df["url"].fillna("").astype(str).str.strip()
    title = df["title"].fillna("").astype(str).str.strip()

    group = url.mask(url.eq(""), title)
    group = group.mask(
        group.eq(""),
        "row_" + df.index.astype(str)
    )
    return group


def encode_pairs(encoder, df):
    questions = df["question"].fillna("").astype(str).tolist()
    answers = df["interview_answer"].fillna("").astype(str).tolist()

    q_vec = encoder.encode(
        questions,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    a_vec = encoder.encode(
        answers,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    return np.hstack([
        q_vec,
        a_vec,
        np.abs(q_vec - a_vec),
        q_vec * a_vec,
    ])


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

print("加载预训练编码器：", MODEL_NAME)

encoder = SentenceTransformer(MODEL_NAME)

try:
    encoder.max_seq_length = 256
except Exception:
    pass

print("编码训练集和测试集……")

all_train_features = encode_pairs(encoder, train_df)
all_test_features = encode_pairs(encoder, test_df)

x_subtrain = all_train_features[train_idx]
x_valid = all_train_features[valid_idx]

y_subtrain = subtrain_df["clarity_label"]
y_valid = valid_df["clarity_label"]

configs = [
    {
        "name": "sentence_transformer_none",
        "class_weight": None,
    },
    {
        "name": "sentence_transformer_balanced",
        "class_weight": "balanced",
    },
]

validation_results = []

for config in configs:
    model = LogisticRegression(
        max_iter=2000,
        class_weight=config["class_weight"],
        random_state=RANDOM_SEED,
    )

    model.fit(x_subtrain, y_subtrain)

    metrics = evaluate(
        model,
        x_valid,
        y_valid
    )

    result = {
        "config": config["name"],
        "class_weight": config["class_weight"],
        "feature_dimension": int(x_subtrain.shape[1]),
        **metrics,
    }

    validation_results.append(result)
    print(result)

validation_results_df = pd.DataFrame(validation_results)
validation_results_df.to_csv(
    OUT / "sentence_validation_results.csv",
    index=False,
    encoding="utf-8-sig",
)

best_result = max(
    validation_results,
    key=lambda item: item["macro_f1"]
)

print("\n最佳配置：")
print(best_result)

final_model = LogisticRegression(
    max_iter=2000,
    class_weight=best_result["class_weight"],
    random_state=RANDOM_SEED,
)

final_model.fit(
    all_train_features,
    train_df["clarity_label"]
)

test_metrics = evaluate(
    final_model,
    all_test_features,
    test_df["clarity_label"]
)

test_metrics["model"] = "Sentence Transformer + Logistic Regression"
test_metrics["encoder"] = MODEL_NAME
test_metrics["max_seq_length"] = 256
test_metrics["feature_dimension"] = int(all_train_features.shape[1])
test_metrics["best_config"] = best_result["config"]

with open(
    OUT / "sentence_test_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        test_metrics,
        f,
        ensure_ascii=False,
        indent=2
    )

test_pred = final_model.predict(all_test_features)
test_prob = final_model.predict_proba(all_test_features)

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
    OUT / "sentence_predictions.csv",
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
    OUT / "sentence_classification_report.csv",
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
plt.title("Sentence Transformer Confusion Matrix")
plt.tight_layout()
plt.savefig(
    OUT / "sentence_confusion_matrix.png",
    dpi=200
)
plt.close()

joblib.dump(
    final_model,
    OUT / "sentence_classifier.joblib"
)

print("\n测试集结果：")
print(test_metrics)

print("\n已生成文件：")
for path in sorted(OUT.iterdir()):
    if path.name.startswith("sentence_"):
        print(path)