import os
import matplotlib.pyplot as plt
import numpy as np
from preprocess import get_pca_2d


def _ensure_dir(filepath):
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)


def plot_pca_clusters(
    X,
    labels,
    y_true=None,
    save_path="figures/pca_clusters.png",
    random_state=42,
):
    _ensure_dir(save_path)
    X_2d = get_pca_2d(X, random_state=random_state)
    labels = np.asarray(labels)

    if y_true is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(7, 5))
        axes = [axes]

    ax_cluster = axes[0]
    for c in np.unique(labels):
        mask = labels == c
        ax_cluster.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            s=12,
            alpha=0.65,
            label=f"Cluster {c} (n={np.sum(mask)})",
        )
    ax_cluster.set_title("K-Means Clusters (PCA 2D)")
    ax_cluster.set_xlabel("PC 1")
    ax_cluster.set_ylabel("PC 2")
    ax_cluster.legend(loc="best", fontsize=8)
    ax_cluster.grid(True, linestyle="--", alpha=0.3)

    if y_true is not None:
        ax_true = axes[1]
        y_true_arr = np.asarray(y_true)
        class_names = {0: "Normal (0)", 1: "Abnormal (1)"}
        for cls in np.unique(y_true_arr):
            mask = y_true_arr == cls
            label_name = class_names.get(int(cls), f"Class {cls}")
            ax_true.scatter(
                X_2d[mask, 0],
                X_2d[mask, 1],
                s=12,
                alpha=0.65,
                label=f"{label_name} (n={np.sum(mask)})",
            )
        ax_true.set_title("Ground Truth Labels (PCA 2D)")
        ax_true.set_xlabel("PC 1")
        ax_true.set_ylabel("PC 2")
        ax_true.legend(loc="best", fontsize=8)
        ax_true.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def plot_tuning_curves(df_tuning, save_path="figures/tuning_k_curves.png"):
    _ensure_dir(save_path)
    k_vals = df_tuning["k"].values
    inertias = df_tuning["inertia"].values

    has_sil = "silhouette" in df_tuning.columns and not df_tuning["silhouette"].isna().all()
    ncols = 2 if has_sil else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.5))
    if ncols == 1:
        axes = [axes]

    axes[0].plot(k_vals, inertias, marker="o", linewidth=2)
    axes[0].set_title("Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(k_vals)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    if has_sil:
        sil_vals = df_tuning["silhouette"].values
        axes[1].plot(k_vals, sil_vals, marker="s", linewidth=2)
        axes[1].set_title("Silhouette Score vs k")
        axes[1].set_xlabel("Number of Clusters (k)")
        axes[1].set_ylabel("Silhouette Score")
        axes[1].set_xticks(k_vals)
        axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def plot_evaluation_metrics(metrics_dict, save_path="figures/evaluation_metrics.png"):
    _ensure_dir(save_path)
    keys = ["silhouette", "purity", "ari", "nmi"]
    labels = ["Silhouette", "Purity", "ARI", "NMI"]
    values = [metrics_dict.get(k, np.nan) for k in keys]

    valid_pairs = [
        (lbl, float(val)) for lbl, val in zip(labels, values) if val is not None and not np.isnan(val)
    ]
    if not valid_pairs:
        return None

    plot_labels, plot_vals = zip(*valid_pairs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(plot_labels, plot_vals, width=0.5)
    ax.set_ylim(0, max(1.0, max(plot_vals) * 1.15))
    ax.set_title("Clustering Evaluation Metrics")
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for bar, val in zip(bars, plot_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def plot_cluster_waveforms(X_raw, labels, save_path="figures/cluster_waveforms.png"):
    _ensure_dir(save_path)
    X_arr = np.asarray(X_raw)
    labels_arr = np.asarray(labels)
    unique_clusters = np.unique(labels_arr)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c in unique_clusters:
        mask = labels_arr == c
        mean_beat = np.mean(X_arr[mask], axis=0)
        std_beat = np.std(X_arr[mask], axis=0)
        t = np.arange(len(mean_beat))
        ax.plot(t, mean_beat, linewidth=2, label=f"Cluster {c} Mean (n={np.sum(mask)})")
        ax.fill_between(t, mean_beat - std_beat, mean_beat + std_beat, alpha=0.15)

    ax.set_title("Mean ECG Waveform per Cluster")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path