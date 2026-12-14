import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    normalized_mutual_info_score,
    silhouette_score,
)


def compute_purity(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    cm = confusion_matrix(y_true, y_pred)
    return float(np.sum(np.max(cm, axis=0)) / len(y_true))


def evaluate_clustering(X, labels, y_true=None, sample_size=5000, random_state=42):
    X_arr = np.asarray(X)
    labels_arr = np.asarray(labels)
    metrics = {}

    unique_clusters = np.unique(labels_arr)
    if len(unique_clusters) >= 2 and len(labels_arr) > len(unique_clusters):
        n_samples = len(X_arr)
        if sample_size is not None and n_samples > sample_size:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(n_samples, size=sample_size, replace=False)
            if len(np.unique(labels_arr[idx])) >= 2:
                metrics["silhouette"] = float(
                    silhouette_score(X_arr[idx], labels_arr[idx])
                )
            else:
                metrics["silhouette"] = float(silhouette_score(X_arr, labels_arr))
        else:
            metrics["silhouette"] = float(silhouette_score(X_arr, labels_arr))
    else:
        metrics["silhouette"] = float("nan")

    if y_true is not None:
        y_true_arr = np.asarray(y_true)
        metrics["purity"] = compute_purity(y_true_arr, labels_arr)
        metrics["ari"] = float(adjusted_rand_score(y_true_arr, labels_arr))
        metrics["nmi"] = float(normalized_mutual_info_score(y_true_arr, labels_arr))
    else:
        metrics["purity"] = float("nan")
        metrics["ari"] = float("nan")
        metrics["nmi"] = float("nan")

    return metrics


def save_metrics_csv(records, filepath="results/evaluation_metrics.csv"):
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    return df