from pathlib import Path
import json
import pandas as pd
from datasets import load_dataset
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)

ds = load_dataset("ailsntua/QEvasion")
train = ds["train"].to_pandas()
test = ds["test"].to_pandas()

m = DummyClassifier(strategy="most_frequent", random_state=42)
m.fit([[0]] * len(train), train["clarity_label"])
pred = m.predict([[0]] * len(test))
y = test["clarity_label"]

metrics = {
    "model": "Majority class baseline (DummyClassifier most_frequent)",
    "majority_class": str(m.classes_[0]),
    "accuracy": float(accuracy_score(y, pred)),
    "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
    "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
    "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
}
json.dump(metrics, open(OUT / "majority_test_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
pd.DataFrame(classification_report(y, pred, output_dict=True, zero_division=0)).T.to_csv(
    OUT / "majority_classification_report.csv", encoding="utf-8-sig")
print(json.dumps(metrics, ensure_ascii=False, indent=2))
print(test["clarity_label"].value_counts())
