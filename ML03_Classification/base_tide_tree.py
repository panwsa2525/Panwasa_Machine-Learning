import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score
from shore_ingest import BASE_DIR, CSV_DIR, RANDOM_STATE
from tide_prep import load_train_test, FEATURES

PLOT_DIR = os.path.join(BASE_DIR, "tide_plots")
MODEL_DIR = os.path.join(BASE_DIR, "dt_artifacts")
BASE_MODEL_FILE = os.path.join(MODEL_DIR, "tide_base_tree.joblib")


def evaluate(model, X, y):
    pred = model.predict(X)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro", zero_division=0)


def plot_feature_importance(model, file_name, title):
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(imp.index, imp.values, color="teal")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=150)
    plt.close()
    return imp.sort_values(ascending=False)


def plot_tree_top(model, class_names, file_name, title, depth=3):
    plt.figure(figsize=(22, 10))
    plot_tree(
        model,
        feature_names=FEATURES,
        class_names=[str(c) for c in class_names],
        filled=True,
        rounded=True,
        max_depth=depth,
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=150)
    plt.close()


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()
    model = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_train, y_train)

    tr_acc, tr_f1 = evaluate(model, X_train, y_train)
    te_acc, te_f1 = evaluate(model, X_test, y_test)
    pd.DataFrame([{
        "model": "baseline",
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_accuracy": round(tr_acc, 4),
        "train_f1": round(tr_f1, 4),
        "test_accuracy": round(te_acc, 4),
        "test_f1": round(te_f1, 4),
    }]).to_csv(os.path.join(CSV_DIR, "tide_04_base_summary.csv"), index=False)

    imp = plot_feature_importance(model, "tide_04_base_importance.png", "Feature importance (baseline)")
    imp.reset_index().rename(columns={"index": "feature", 0: "importance"}).to_csv(
        os.path.join(CSV_DIR, "tide_04_base_importance.csv"), index=False
    )
    plot_tree_top(model, sorted(y_train.astype(str).unique()), "tide_04_base_tree.png", "Baseline Decision Tree (top 3)")
    joblib.dump(model, BASE_MODEL_FILE)
    print("Saved baseline model:", BASE_MODEL_FILE)


if __name__ == "__main__":
    main()