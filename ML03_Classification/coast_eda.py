import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shore_ingest import BASE_DIR, DATA_FILE, main as ingest_main
from tide_prep import FEATURES, TARGET_COL

PLOT_DIR = os.path.join(BASE_DIR, "tide_plots")


def main() -> None:
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else ingest_main()

    counts = df[TARGET_COL].value_counts()
    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar(counts.index.astype(str), counts.values, color="#2b8cbe")
    plt.bar_label(bars, fmt="%d", fontsize=9)
    plt.title("Real Data Class Distribution")
    plt.ylabel("Samples")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "tide_02_class_bar.png"), dpi=150)
    plt.close()

    corr = df[FEATURES].apply(pd.to_numeric, errors="coerce").corr()
    plt.figure(figsize=(7.5, 5.5))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(FEATURES)), FEATURES, rotation=30, ha="right")
    plt.yticks(range(len(FEATURES)), FEATURES)
    plt.colorbar(im, label="Correlation")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "tide_02_feature_corr.png"), dpi=150)
    plt.close()
    print("Saved EDA plots to", PLOT_DIR)


if __name__ == "__main__":
    main()