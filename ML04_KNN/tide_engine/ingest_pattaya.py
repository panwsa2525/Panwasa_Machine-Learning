from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
LAT = 12.9236
LON = 100.8825

FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_gusts_10m",
    "hour_sin",
    "hour_cos",
]


def _fallback_hourly(rows: int = 720, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=rows, freq="h")
    hr = idx.hour.values
    wind = np.clip(10.0 + 6.5 * np.sin((hr - 6) * np.pi / 12) + rng.normal(0, 6.0, rows), 1.0, 45.0)
    gust = np.clip(wind + rng.uniform(2.0, 12.0, rows), 2.0, 60.0)
    df = pd.DataFrame(
        {
            "temperature_2m": np.round(29.0 + 3.0 * np.sin((hr - 8) * np.pi / 12) + rng.normal(0, 1.5, rows), 2),
            "relative_humidity_2m": np.round(np.clip(rng.normal(76.0, 10.0, rows), 35.0, 100.0), 2),
            "surface_pressure": np.round(rng.normal(1010.0, 4.5, rows), 2),
            "wind_speed_10m": np.round(wind, 2),
            "wind_gusts_10m": np.round(gust, 2),
        },
        index=idx,
    )
    df.index.name = "timestamp"
    return df


def _fetch_open_meteo(days: int = 30) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
            "wind_speed_10m",
            "wind_gusts_10m",
        ],
        "past_days": days,
        "forecast_days": 1,
        "timezone": "Asia/Bangkok",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    df = pd.DataFrame(hourly)
    if df.empty:
        raise ValueError("Empty Open-Meteo payload")
    df["timestamp"] = pd.to_datetime(df["time"])
    df = df.drop(columns=["time"]).set_index("timestamp")
    return df.apply(pd.to_numeric, errors="coerce")


def prepare_data() -> pd.DataFrame:
    cache_dir = ROOT / "shore_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        raw = _fetch_open_meteo(days=30)
        source_tag = "open_meteo_api"
    except Exception:
        raw = _fallback_hourly(rows=720, seed=42)
        source_tag = "fallback_synthesis"

    raw_rows = len(raw)
    raw.to_csv(cache_dir / "raw_pattaya.csv")

    raw = raw.loc[raw.index.notna()].sort_index()
    duplicates = int(raw.index.duplicated().sum())
    raw = raw.loc[~raw.index.duplicated()]

    hourly = raw.resample("h").mean().dropna(subset=["wind_speed_10m", "wind_gusts_10m"]).copy()
    hourly["wave_proxy"] = 0.55 * hourly["wind_speed_10m"] + 0.45 * hourly["wind_gusts_10m"]
    hr = hourly.index.hour
    hourly["hour_sin"] = np.sin(2 * np.pi * hr / 24.0)
    hourly["hour_cos"] = np.cos(2 * np.pi * hr / 24.0)

    n = len(hourly)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    hourly["split"] = "test"
    hourly.iloc[:train_end, hourly.columns.get_loc("split")] = "train"
    hourly.iloc[train_end:val_end, hourly.columns.get_loc("split")] = "validation"

    hourly.to_csv(ROOT / "run_logs" / "hourly_pattaya.csv")

    quality = pd.Series(
        {
            "source_tag": source_tag,
            "raw_rows": raw_rows,
            "duplicate_timestamps": duplicates,
            "hourly_rows": len(hourly),
        },
        name="value",
    )
    quality.to_csv(ROOT / "knn_scores" / "ingest_quality.csv")

    splits = hourly.groupby("split").apply(
        lambda part: pd.Series({"rows": len(part), "start": part.index.min(), "end": part.index.max()}),
        include_groups=False,
    )
    splits.to_csv(ROOT / "knn_scores" / "split_summary.csv")
    return hourly