import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ingest_pattaya import ROOT


def plot_results(hourly: pd.DataFrame, results_df: pd.DataFrame, tuning_df: pd.DataFrame, dist_df: pd.DataFrame, matrices: dict):
    fig_dir = ROOT / "knn_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for exp_name, grp in tuning_df.groupby("experiment"):
        ax.plot(grp["k"], grp["validation_macro_f1"] * 100, marker="o", label=exp_name)
    ax.set_xlabel("K")
    ax.set_ylabel("Validation Macro F1 (%)")
    ax.set_title("ML-04-KNN - K Selection")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "k_curve.png", dpi=150)
    plt.close(fig)

    names = list(matrices.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.2))
    if len(names) == 1:
        axes = [axes]
    mesh = None
    for ax, name in zip(axes, names):
        classes, cm = matrices[name]
        cm_f = cm.astype(float)
        sums = cm_f.sum(axis=1, keepdims=True)
        pct = np.divide(cm_f, sums, out=np.zeros_like(cm_f), where=sums != 0) * 100.0
        mesh = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}\nRow-normalized (%)")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, f"{pct[r, c]:.1f}%", ha="center", va="center", fontsize=8)
    if mesh is not None:
        fig.colorbar(mesh, ax=axes, shrink=0.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "cm_pct.png", dpi=150)
    plt.close(fig)


def plot_flowchart():
    fig_dir = ROOT / "knn_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    steps = [
        "Open-Meteo / Fallback",
        "Time Split (60/20/20)",
        "Median + StandardScaler",
        "KNN K=3..21 (Val F1)",
        "Test Eval + Outputs",
    ]
    fig, ax = plt.subplots(figsize=(9, 2.2))
    ax.axis("off")
    xs = np.linspace(0.08, 0.92, len(steps))
    for i, (x, text) in enumerate(zip(xs, steps)):
        ax.text(
            x,
            0.5,
            text,
            ha="center",
            va="center",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef4ff", edgecolor="#3b6ea5"),
        )
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.085, 0.5),
                xytext=(x + 0.085, 0.5),
                arrowprops=dict(arrowstyle="->", lw=1.5),
            )
    fig.tight_layout()
    fig.savefig(fig_dir / "pipeline_flow.png", dpi=150)
    plt.close(fig)