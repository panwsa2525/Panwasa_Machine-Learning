from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import requests


OPEN_METEO_MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def _series_or_zero(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(0.0, index=df.index, dtype="float64")


def fetch_raw_df(lat: float = 12.9236, lon: float = 100.8825) -> pd.DataFrame:
    marine_df = pd.DataFrame()
    weather_df = pd.DataFrame()

    try:
        marine_resp = requests.get(
            OPEN_METEO_MARINE_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "wave_height,swell_wave_period",
                "timezone": "auto",
            },
            timeout=30,
        )
        marine_resp.raise_for_status()
        marine_df = pd.DataFrame(marine_resp.json().get("hourly", {}))
    except Exception:
        marine_df = pd.DataFrame()

    try:
        weather_resp = requests.get(
            OPEN_METEO_WEATHER_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "wind_speed_10m,wind_gusts_10m,cloud_cover",
                "timezone": "auto",
            },
            timeout=30,
        )
        weather_resp.raise_for_status()
        weather_df = pd.DataFrame(weather_resp.json().get("hourly", {}))
    except Exception:
        weather_df = pd.DataFrame()

    if not marine_df.empty and not weather_df.empty and "time" in marine_df.columns and "time" in weather_df.columns:
        raw = pd.merge(marine_df, weather_df, on="time", how="outer").sort_values("time").reset_index(drop=True)
        dt = pd.to_datetime(raw["time"], errors="coerce")
        raw["hour_of_day"] = dt.dt.hour
    elif not weather_df.empty:
        raw = weather_df.copy()
        dt = pd.to_datetime(raw["time"], errors="coerce") if "time" in raw.columns else None
        raw["hour_of_day"] = dt.dt.hour if dt is not None else (np.arange(len(raw)) % 24)
    elif not marine_df.empty:
        raw = marine_df.copy()
        dt = pd.to_datetime(raw["time"], errors="coerce") if "time" in raw.columns else None
        raw["hour_of_day"] = dt.dt.hour if dt is not None else (np.arange(len(raw)) % 24)
    else:
        raw = pd.DataFrame()

    return raw


def derive_mood_class(row: pd.Series) -> str:
    gust = float(row.get("wind_gust_kmh", 0.0))
    swell = float(row.get("swell_period_s", 0.0))
    if gust >= 35 or swell >= 14:
        return "rough"
    if gust >= 20 or swell >= 9:
        return "moderate"
    return "calm"


def _fallback_records(rows: int = 48) -> pd.DataFrame:
    hours = np.arange(rows)
    tide = 1.2 + 0.8 * np.sin(2 * np.pi * hours / 12.42)
    hour_of_day = hours % 24
    df = pd.DataFrame(
        {
            "tide_level_m": np.round(tide, 3),
            "swell_period_s": np.full(rows, 8.0),
            "wind_gust_kmh": np.full(rows, 14.0),
            "foot_traffic_idx": np.where((hour_of_day >= 9) & (hour_of_day <= 17), 8.0, 1.0),
            "hour_of_day": hour_of_day,
            "cloud_cover_pct": np.full(rows, 30.0),
        }
    )
    df["mood_class"] = df.apply(derive_mood_class, axis=1)
    return df


def main() -> None:
    raw = fetch_raw_df()

    if raw.empty:
        out = _fallback_records()
    else:
        tide_proxy = _series_or_zero(raw, ("tide_level_m", "wave_height", "wave_height_max"))
        gust_series = _series_or_zero(
            raw,
            (
                "wind_gust_kmh",
                "wind_gusts_10m",
                "wind_gusts_10m_kmh",
                "wind_speed_10m",
                "wind_speed_10m_kmh",
            ),
        ).fillna(0.0)
        swell_series = _series_or_zero(
            raw,
            ("swell_period_s", "swell_wave_period", "swell_wave_period_max"),
        ).fillna(0.0)
        cloud_series = _series_or_zero(
            raw,
            ("cloud_cover_pct", "cloud_cover", "cloudcover"),
        ).fillna(0.0)
        hour_series = _series_or_zero(raw, ("hour_of_day",)).fillna(0.0)

        # ถ้า API ด้านทะเลไม่คืน wave_height ให้สร้าง proxy จากจังหวะน้ำขึ้นน้ำลงชั่วโมง
        if tide_proxy.isna().all():
            tide_proxy = pd.Series(
                1.2 + 0.7 * np.sin(2 * np.pi * hour_series / 12.42),
                index=raw.index,
            )

        out = pd.DataFrame(
            {
                "tide_level_m": np.round(tide_proxy, 3),
                "swell_period_s": np.round(swell_series, 2),
                "wind_gust_kmh": np.round(gust_series, 2),
                "foot_traffic_idx": np.where(
                    hour_series.between(9, 17),
                    np.round(np.clip(hour_series - 2.5, 0.0, None), 2),
                    0.0,
                ),
                "hour_of_day": hour_series,
                "cloud_cover_pct": np.round(cloud_series, 2),
            }
        )

        out = out.dropna(subset=["tide_level_m"]).copy()
        if out.empty:
            out = _fallback_records()
        else:
            out["mood_class"] = out.apply(derive_mood_class, axis=1)

    out_dir = Path("shore_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "tide_mood_records.csv", index=False)


if __name__ == "__main__":
    main()