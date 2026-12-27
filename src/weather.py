"""天气数据：历史气温（训练用）+ 未来预报（预测用）。

数据源用 Open-Meteo，免密钥。默认坐标是华南农业大学（广州五山）。
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

LAT, LON = 23.16, 113.35
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = "temperature_2m_mean,temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean"
CACHE = Path("data/raw/weather.csv")


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read().decode())


def fetch_archive(start: str, end: str, cache: Path | str = CACHE) -> pd.DataFrame:
    """取历史日气温，带本地缓存；缓存覆盖范围不够时重新下载。"""
    cache = Path(cache)
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["date"])
        # 实况数据通常滞后几天，允许 6 天缺口，缺的用预报补
        if df["date"].min() <= pd.Timestamp(start) and df["date"].max() >= pd.Timestamp(end) - pd.Timedelta(days=6):
            return df[(df.date >= start) & (df.date <= end)].reset_index(drop=True)

    params = {
        "latitude": LAT, "longitude": LON,
        "start_date": start, "end_date": end,
        "daily": DAILY_VARS, "timezone": "Asia/Shanghai",
    }
    try:
        data = _get(f"{ARCHIVE}?{urllib.parse.urlencode(params)}")
    except Exception:
        if cache.exists():  # 网络失败时退回旧缓存，保证结果稳定
            df = pd.read_csv(cache, parse_dates=["date"])
            return df[(df.date >= start) & (df.date <= end)].reset_index(drop=True)
        raise
    d = data["daily"]
    df = pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "temp_mean": d["temperature_2m_mean"],
        "temp_max": d["temperature_2m_max"],
        "temp_min": d["temperature_2m_min"],
        "humidity": d.get("relative_humidity_2m_mean"),
    })
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    return df[(df.date >= start) & (df.date <= end)].reset_index(drop=True)


def fetch_forecast(days: int = 16) -> pd.DataFrame:
    """未来天气预报（预测时用）。"""
    params = {
        "latitude": LAT, "longitude": LON,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
        "forecast_days": days, "past_days": 16, "timezone": "Asia/Shanghai",
    }
    data = _get(f"{FORECAST}?{urllib.parse.urlencode(params)}")
    d = data["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "temp_mean": d["temperature_2m_mean"],
        "temp_max": d["temperature_2m_max"],
        "temp_min": d["temperature_2m_min"],
    })


def attach(daily: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """把气温合并到日用电表上。"""
    start = start or daily["date"].min().strftime("%Y-%m-%d")
    end = end or daily["date"].max().strftime("%Y-%m-%d")
    w = fetch_archive(start, end)
    out = daily.merge(w, on="date", how="left")
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    df = fetch_archive("2024-12-01", "2026-11-30")
    print(df.shape, df["date"].min().date(), df["date"].max().date())
    print(df.head().to_string(index=False))
