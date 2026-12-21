import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from shore_ingest import CSV_DIR, RANDOM_STATE
from tide_prep import load_train_test
from base_tide_tree import MODEL_DIR, PLOT_DIR, evaluate, plot_feature_importance, plot_tree_top

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "tide_tuned_tree.joblib")


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()
    depth_rows = []
    for depth in range(1, 16):
        m = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE).fit(X_train, y_train)
        tr_acc, tr_f1 = evaluate(m, X_train, y_train)
        te_acc, te_f1 = evaluate(m, X_test, y_test)
        depth_rows.append({
            "max_depth": depth,
            "train_accuracy": round(tr_acc, 4),
            "train_f1": round(tr_f1, 4),
            "test_accuracy": round(te_acc, 4),
            "test_f1": round(te_f1, 4),
        })
    depth_df = pd.DataFrame(depth_rows)
    depth_df.to_csv(os.path.join(CSV_DIR, "tide_05_depth_curve.csv"), index=False)

    plt.figure(figsize=(8, 4.8))
    plt.plot(depth_df["max_depth"], depth_df["train_accuracy"], marker="o", label="Train accuracy")
    plt.plot(depth_df["max_depth"], depth_df["test_accuracy"], marker="s", label="Test accuracy")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs max_depth")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "tide_05_depth_curve.png"), dpi=150)
    plt.close()

    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 6, 8, 10, 12, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 5, 10, 20],
        "class_weight": [None, "balanced"],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    ).fit(X_train, y_train)

    best = grid.best_estimator_
    joblib.dump(best, BEST_MODEL_FILE)

    best_info = {
        **grid.best_params_,
        "cv_f1_macro": round(float(grid.best_score_), 4),
        "depth": best.get_depth(),
        "n_leaves": best.get_n_leaves(),
    }
    pd.DataFrame([best_info]).to_csv(os.path.join(CSV_DIR, "tide_05_grid_best.csv"), index=False)
    pd.DataFrame(grid.cv_results_).sort_values("rank_test_score").to_csv(
        os.path.join(CSV_DIR, "tide_05_grid_all.csv"), index=False
    )

    imp = plot_feature_importance(best, "tide_05_tuned_importance.png", "Feature importance (tuned)")
    imp.reset_index().rename(columns={"index": "feature", 0: "importance"}).to_csv(
        os.path.join(CSV_DIR, "tide_05_tuned_importance.csv"), index=False
    )
    plot_tree_top(best, sorted(y_train.astype(str).unique()), "tide_05_tuned_tree.png", "Tuned Decision Tree (top 3)")
    print("Best params:", best_info)


if __name__ == "__main__":
    main()