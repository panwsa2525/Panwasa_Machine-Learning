import os
import pandas as pd
from evaluation import evaluate_clustering
from k_mean import run_kmeans


def tune_k_values(
    X,
    y_true=None,
    k_values=(2, 3, 4, 5, 6),
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=42,
    sample_size=5000,
    save_path="results/tuning_k_results.csv",
):
    records = []
    for k in k_values:
        labels, _, inertia, _ = run_kmeans(
            X,
            n_clusters=int(k),
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        )
        metrics = evaluate_clustering(
            X,
            labels,
            y_true=y_true,
            sample_size=sample_size,
            random_state=random_state,
        )
        row = {
            "k": int(k),
            "init": init,
            "n_init": int(n_init),
            "inertia": float(inertia),
            **metrics,
        }
        records.append(row)

    df_results = pd.DataFrame(records)
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        df_results.to_csv(save_path, index=False, encoding="utf-8-sig")

    return df_results


def tune_init_methods(
    X,
    y_true=None,
    n_clusters=2,
    init_methods=("k-means++", "random"),
    n_init_values=(5, 10, 20),
    random_state=42,
    sample_size=5000,
    save_path="results/tuning_init_results.csv",
):
    records = []
    for init_method in init_methods:
        for n_init_val in n_init_values:
            labels, _, inertia, _ = run_kmeans(
                X,
                n_clusters=int(n_clusters),
                init=init_method,
                n_init=int(n_init_val),
                random_state=random_state,
            )
            metrics = evaluate_clustering(
                X,
                labels,
                y_true=y_true,
                sample_size=sample_size,
                random_state=random_state,
            )
            row = {
                "k": int(n_clusters),
                "init": init_method,
                "n_init": int(n_init_val),
                "inertia": float(inertia),
                **metrics,
            }
            records.append(row)

    df_results = pd.DataFrame(records)
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        df_results.to_csv(save_path, index=False, encoding="utf-8-sig")

    return df_results