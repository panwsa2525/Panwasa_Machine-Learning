import os
import pandas as pd
from sklearn.model_selection import train_test_split
from shore_ingest import CSV_DIR, DATA_FILE, RANDOM_STATE, main as ingest_main

TARGET_COL = "mood_class"
FEATURES = [
    "tide_level_m",
    "swell_period_s",
    "wind_gust_kmh",
    "foot_traffic_idx",
    "hour_of_day",
    "cloud_cover_pct",
]
TRAIN_FILE = os.path.join(CSV_DIR, "shore_train.csv")
TEST_FILE = os.path.join(CSV_DIR, "shore_test.csv")


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else ingest_main()

    missing = [c for c in FEATURES + [TARGET_COL] if c not in df.columns]
    if missing:
        raise KeyError(f"ขาดคอลัมน์ในข้อมูลจริง: {missing}")

    df = df[FEATURES + [TARGET_COL]].drop_duplicates().dropna(subset=[TARGET_COL]).copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    class_df = df[TARGET_COL].value_counts().rename_axis(TARGET_COL).reset_index(name="count")
    class_df["ratio"] = (class_df["count"] / len(df)).round(4)
    class_df.to_csv(os.path.join(CSV_DIR, "shore_03_classes.csv"), index=False)

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df[TARGET_COL]
    )
    medians = train_df[FEATURES].median(numeric_only=True)
    train_df[FEATURES] = train_df[FEATURES].fillna(medians)
    test_df[FEATURES] = test_df[FEATURES].fillna(medians)

    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)
    print("Saved train/test:", train_df.shape, test_df.shape)
    return train_df, test_df


def load_train_test():
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        train_df, test_df = main()
    else:
        train_df = pd.read_csv(TRAIN_FILE)
        test_df = pd.read_csv(TEST_FILE)
    return train_df[FEATURES], test_df[FEATURES], train_df[TARGET_COL], test_df[TARGET_COL]


if __name__ == "__main__":
    main()