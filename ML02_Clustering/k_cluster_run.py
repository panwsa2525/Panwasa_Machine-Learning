import argparse
import os
import pandas as pd
from evaluation import evaluate_clustering, save_metrics_csv
from k_mean import run_kmeans
from load_data import load_ecg_data
from plot_result import (
    plot_cluster_waveforms,
    plot_evaluation_metrics,
    plot_pca_clusters,
    plot_tuning_curves,
)
from preprocess import preprocess_ecg_data
from tune_kmean import tune_init_methods, tune_k_values


def parse_args():
    parser = argparse.ArgumentParser(description="ECG Clustering Pipeline with K-Means")
    parser.add_argument("--data-dir", type=str, default="ECG-Dataset")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--figures-dir", type=str, default="figures")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--k-list", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--pca-components", type=int, default=20)
    parser.add_argument("--no-scale", action="store_true")
    parser.add_argument("--init", type=str, default="k-means++")
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    print("1. Loading ECG dataset...")
    X_raw, y_true = load_ecg_data(mode="ptb", data_dir=args.data_dir)
    print(f"   Loaded X shape: {X_raw.shape}, y shape: {y_true.shape}")

    print("2. Preprocessing ECG features...")
    n_comp = args.pca_components if args.pca_components > 0 else None
    X_proc, _, _ = preprocess_ecg_data(
        X_raw,
        standardize=not args.no_scale,
        n_components=n_comp,
        random_state=args.random_state,
    )
    print(f"   Processed X shape: {X_proc.shape}")

    print("3. Tuning K-Means hyperparameters...")
    tuning_k_path = os.path.join(args.results_dir, "tuning_k_results.csv")
    df_tune_k = tune_k_values(
        X_proc,
        y_true=y_true,
        k_values=args.k_list,
        init=args.init,
        n_init=args.n_init,
        max_iter=args.max_iter,
        random_state=args.random_state,
        sample_size=args.sample_size,
        save_path=tuning_k_path,
    )

    tuning_init_path = os.path.join(args.results_dir, "tuning_init_results.csv")
    df_tune_init = tune_init_methods(
        X_proc,
        y_true=y_true,
        n_clusters=args.k,
        init_methods=("k-means++", "random"),
        n_init_values=(5, 10, 20),
        random_state=args.random_state,
        sample_size=args.sample_size,
        save_path=tuning_init_path,
    )

    print(f"4. Running final K-Means with k={args.k}...")
    labels, _, inertia, _ = run_kmeans(
        X_proc,
        n_clusters=args.k,
        init=args.init,
        n_init=args.n_init,
        max_iter=args.max_iter,
        random_state=args.random_state,
    )

    print("5. Evaluating clustering performance...")
    metrics = evaluate_clustering(
        X_proc,
        labels,
        y_true=y_true,
        sample_size=args.sample_size,
        random_state=args.random_state,
    )
    summary_record = [
        {
            "k": int(args.k),
            "init": args.init,
            "n_init": int(args.n_init),
            "pca_components": n_comp if n_comp is not None else "None",
            "standardized": not args.no_scale,
            "inertia": float(inertia),
            **metrics,
        }
    ]
    eval_csv_path = os.path.join(args.results_dir, "evaluation_metrics.csv")
    save_metrics_csv(summary_record, filepath=eval_csv_path)

    pred_csv_path = os.path.join(args.results_dir, "cluster_predictions.csv")
    pd.DataFrame({"cluster": labels, "y_true": y_true}).to_csv(
        pred_csv_path, index=False, encoding="utf-8-sig"
    )

    print("6. Generating result plots...")
    plot_pca_clusters(
        X_proc,
        labels,
        y_true=y_true,
        save_path=os.path.join(args.figures_dir, "pca_clusters.png"),
        random_state=args.random_state,
    )
    plot_tuning_curves(
        df_tune_k,
        save_path=os.path.join(args.figures_dir, "tuning_k_curves.png"),
    )
    plot_evaluation_metrics(
        metrics,
        save_path=os.path.join(args.figures_dir, "evaluation_metrics.png"),
    )
    plot_cluster_waveforms(
        X_raw,
        labels,
        save_path=os.path.join(args.figures_dir, "cluster_waveforms.png"),
    )

    print("\n=== Summary Metrics ===")
    for k_name, val in metrics.items():
        print(f"  {k_name}: {val:.4f}")
    print(f"  inertia: {inertia:.2f}")
    print("\nPipeline completed successfully!")
    print(f"Results saved in '{args.results_dir}/' and figures saved in '{args.figures_dir}/'.")


if __name__ == "__main__":
    main()