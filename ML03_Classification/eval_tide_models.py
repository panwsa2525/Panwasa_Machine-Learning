import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
)
from shore_ingest import CSV_DIR
from tide_prep import load_train_test
from base_tide_tree import PLOT_DIR, BASE_MODEL_FILE
from tune_tide_tree import BEST_MODEL_FILE


def test_model(model, X_test, y_test, labels, name):
    y_pred = model.predict(X_test)
    names = [str(c) for c in labels]

    report = classification_report(y_test, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.round(4).to_csv(os.path.join(CSV_DIR, f"tide_06_report_{name}.csv"))
    pd.DataFrame({"actual": y_test.values, "predicted": y_pred}).to_csv(
        os.path.join(CSV_DIR, f"tide_06_pred_{name}.csv"), index=False
    )

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=names).plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion matrix - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"tide_06_cm_{name}.png"), dpi=150)
    plt.close()

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
    }


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    _, X_test, y_train, y_test = load_train_test()
    labels = sorted(y_train.unique())

    compare = pd.DataFrame([
        test_model(joblib.load(BASE_MODEL_FILE), X_test, y_test, labels, "baseline"),
        test_model(joblib.load(BEST_MODEL_FILE), X_test, y_test, labels, "tuned"),
    ]).round(4)
    compare.to_csv(os.path.join(CSV_DIR, "tide_06_model_compare.csv"), index=False)

    ax = compare.set_index("model")[["accuracy", "precision", "recall", "f1"]].T.plot(kind="bar", figsize=(8, 5))
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.title("Baseline vs Tuned Decision Tree (test set)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "tide_06_model_compare.png"), dpi=150)
    plt.close()
    print(compare.to_string(index=False))


if __name__ == "__main__":
    main()