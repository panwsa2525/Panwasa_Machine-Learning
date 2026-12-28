import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ingest_pattaya import FEATURES, ROOT

K_VALUES = [3, 5, 7, 11, 15, 21]


def _make_labels(hourly: pd.DataFrame, scheme: str, train_proxy: pd.Series):
    if scheme == "fixed_3class":
        classes = ["calm", "moderate", "rough"]
        cuts = [-np.inf, 14.0, 26.0, np.inf]
    else:
        classes = ["low", "mid", "high"]
        q1, q2 = train_proxy.quantile([1 / 3, 2 / 3]).tolist()
        cuts = [-np.inf, q1, q2, np.inf]
    labels = pd.cut(hourly["wave_proxy"], bins=cuts, labels=classes, right=False).astype(str)
    return classes, cuts, labels


def run_experiments(hourly: pd.DataFrame):
    train = hourly.loc[hourly["split"] == "train"]
    val = hourly.loc[hourly["split"] == "validation"]
    test = hourly.loc[hourly["split"] == "test"]

    schemes = {
        "fixed_3class": train["wave_proxy"],
        "quantile_3class": train["wave_proxy"],
    }

    results = []
    tuning = []
    thresholds = []
    distributions = []
    predictions = pd.DataFrame(index=test.index)
    predictions["wave_proxy_test"] = test["wave_proxy"]
    matrices = {}

    for name, ref_series in schemes.items():
        classes, cuts, labels = _make_labels(hourly, name, ref_series)
        y_train = labels.loc[train.index]
        y_val = labels.loc[val.index]
        y_test = labels.loc[test.index]

        for i, cut in enumerate(cuts):
            thresholds.append({"experiment": name, "boundary_idx": i, "value": cut})

        for sp in ["train", "validation", "test"]:
            counts = labels.loc[hourly["split"] == sp].value_counts()
            for lb in classes:
                distributions.append({"experiment": name, "split": sp, "class": lb, "count": int(counts.get(lb, 0))})

        best_score = -1.0
        best_k = K_VALUES[0]
        best_model = None

        for k in K_VALUES:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="uniform"),
            )
            model.fit(train[FEATURES], y_train)
            val_pred = model.predict(val[FEATURES])
            val_f1 = f1_score(y_val, val_pred, labels=classes, average="macro", zero_division=0)
            val_acc = accuracy_score(y_val, val_pred)
            tuning.append(
                {
                    "experiment": name,
                    "k": k,
                    "validation_macro_f1": round(float(val_f1), 4),
                    "validation_accuracy": round(float(val_acc), 4),
                }
            )
            if val_f1 > best_score:
                best_score, best_k, best_model = float(val_f1), k, model

        test_pred = best_model.predict(test[FEATURES])
        dummy = make_pipeline(SimpleImputer(strategy="median"), DummyClassifier(strategy="most_frequent"))
        dummy.fit(train[FEATURES], y_train)
        base_pred = dummy.predict(test[FEATURES])

        target_cls = "rough" if "rough" in classes else "high"
        rough_recall = recall_score(
            (y_test == target_cls).astype(int),
            (test_pred == target_cls).astype(int),
            zero_division=0,
        )

        results.append(
            {
                "experiment": name,
                "classes": len(classes),
                "selected_k": best_k,
                "validation_macro_f1": round(best_score, 4),
                "test_accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
                "test_macro_f1": round(float(f1_score(y_test, test_pred, labels=classes, average="macro", zero_division=0)), 4),
                "test_weighted_f1": round(float(f1_score(y_test, test_pred, labels=classes, average="weighted", zero_division=0)), 4),
                "rough_or_high_recall": round(float(rough_recall), 4),
                "baseline_accuracy": round(float(accuracy_score(y_test, base_pred)), 4),
                "baseline_macro_f1": round(float(f1_score(y_test, base_pred, labels=classes, average="macro", zero_division=0)), 4),
            }
        )

        rep = classification_report(y_test, test_pred, labels=classes, output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.to_csv(ROOT / "knn_scores" / f"{name}_clf_report.csv")

        cm = confusion_matrix(y_test, test_pred, labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(ROOT / "knn_scores" / f"{name}_cm.csv")
        matrices[name] = (classes, cm)

        predictions[f"{name}_actual"] = y_test
        predictions[f"{name}_predicted"] = test_pred

    results_df = pd.DataFrame(results)
    tuning_df = pd.DataFrame(tuning)
    dist_df = pd.DataFrame(distributions)

    results_df.to_csv(ROOT / "knn_scores" / "knn_summary.csv", index=False)
    tuning_df.to_csv(ROOT / "knn_scores" / "k_sweep.csv", index=False)
    pd.DataFrame(thresholds).to_csv(ROOT / "knn_scores" / "cut_thresholds.csv", index=False)
    dist_df.to_csv(ROOT / "knn_scores" / "label_counts.csv", index=False)
    predictions.to_csv(ROOT / "run_logs" / "test_preds.csv")

    return results_df, tuning_df, dist_df, matrices