import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "shore_data")
CSV_DIR = os.path.join(BASE_DIR, "metrics_csv")
DATA_FILE = os.path.join(DATA_DIR, "tide_mood_records.csv")
RANDOM_STATE = 42


def main() -> pd.DataFrame:
    os.makedirs(CSV_DIR, exist_ok=True)
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูลจริงที่ {DATA_FILE} กรุณารัน fetch_open_meteo_shore.py ก่อน")

    df = pd.read_csv(DATA_FILE)
    if df.empty:
        raise ValueError("ไฟล์ข้อมูลจริงว่างเปล่า")

    df.head(10).to_csv(os.path.join(CSV_DIR, "shore_01_head.csv"), index=False)
    df.describe(include="all").to_csv(os.path.join(CSV_DIR, "shore_01_summary.csv"))
    print("Loaded real dataset:", DATA_FILE, df.shape)
    return df


if __name__ == "__main__":
    main()