import os
import numpy as np
import pandas as pd


def load_ptb_dataset(data_dir="ECG-Dataset"):
    normal_path = os.path.join(data_dir, "ptbdb_normal.csv")
    abnormal_path = os.path.join(data_dir, "ptbdb_abnormal.csv")

    if not os.path.exists(normal_path) or not os.path.exists(abnormal_path):
        raise FileNotFoundError(
            f"ไม่พบไฟล์ ptbdb_normal.csv หรือ ptbdb_abnormal.csv ในโฟลเดอร์ '{data_dir}'"
        )

    df_normal = pd.read_csv(normal_path, header=None)
    df_abnormal = pd.read_csv(abnormal_path, header=None)

    # ชุดข้อมูล PTB ใน Kaggle มักมี 188 คอลัมน์ (187 ฟีเจอร์ + 1 คอลัมน์ label ท้ายสุด)
    X_normal = df_normal.iloc[:, :-1].values.astype(np.float64)
    y_normal = np.zeros(len(df_normal), dtype=int)

    X_abnormal = df_abnormal.iloc[:, :-1].values.astype(np.float64)
    y_abnormal = np.ones(len(df_abnormal), dtype=int)

    X = np.vstack([X_normal, X_abnormal])
    y = np.concatenate([y_normal, y_abnormal])

    return X, y


def load_ecg_data(mode="ptb", data_dir="ECG-Dataset"):
    mode = mode.lower()
    if mode == "ptb":
        return load_ptb_dataset(data_dir=data_dir)
    else:
        raise ValueError(f"ไม่รองรับโหมด '{mode}' (รองรับเฉพาะ 'ptb')")