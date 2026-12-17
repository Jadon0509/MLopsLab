"""Repeatable Iris classification lab, with an optional JSON report."""
import argparse
import json
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def evaluate(seed=42):
    iris = load_iris()
    train, test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=seed,
        stratify=iris.target,
    )
    tree = DecisionTreeClassifier(random_state=seed).fit(train, y_train)
    predicted = tree.predict(test)
    return {
        "seed": seed,
        "training_rows": len(train),
        "test_rows": len(test),
        "accuracy": accuracy_score(y_test, predicted),
        "macro_f1": f1_score(y_test, predicted, average="macro"),
        "classes": iris.target_names.tolist(),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "feature_importance": dict(zip(iris.feature_names, tree.feature_importances_.tolist())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, help="Write a new JSON report")
    args = parser.parse_args()
    result = evaluate(args.seed)
    print("Accuracy =", result["accuracy"])
    print("Macro F1 =", result["macro_f1"])
    print("Rows = actual, columns = predicted", result["classes"])
    for row in result["confusion_matrix"]:
        print(*row)
    if args.report:
        with args.report.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
