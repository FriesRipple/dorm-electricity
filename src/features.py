"""特征工程。

每条样本只用"目标日之前"的数据构造特征，天然避免未来信息泄漏：
预测 t 日用电量时，只能用 t-1 及更早的观测（气温用当天预报 / 历史实况，属于可提前获得的信息）。
训练和滚动预测复用同一个 _feature_row，保证线上线下一致。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_HISTORY = 30  # 至少 30 天历史才开始构造样本

# 简化节假日表：真实项目里可换成 chinesecalendar 库或国务院放假安排
HOLIDAYS = {f"10-{d:02d}" for d in range(1, 8)} | {"01-01", "05-01", "05-02", "05-03"}

FEATURES = [
    "lag1", "lag2", "lag3", "lag7", "lag14",
    "roll_mean_7", "roll_std_7", "roll_mean_14", "roll_mean_30",
    "room_mean", "trend_7_30",
    "dow_sin", "dow_cos", "is_weekend",
    "doy_sin", "doy_cos", "is_holiday",
    "temp", "cdd", "hdd",
]

# 没有天气数据时退回这组特征（用于消融对比）
FEATURES_NO_WEATHER = [f for f in FEATURES if f not in ("temp", "cdd", "hdd")]


def _temp_of(d, temp_map: dict | None, clim: float) -> float:
    if not temp_map:
        return clim
    t = temp_map.get(d.strftime("%Y-%m-%d"))
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return clim
    return float(t)


def _feature_row(
    usage: np.ndarray,
    dates: list,
    i: int,
    holidays: set[str],
    temp_map: dict | None = None,
    clim: float = 22.0,
) -> dict | None:
    """用 usage[:i] 构造预测第 i 天所需的特征。"""
    if i < MIN_HISTORY:
        return None
    d = dates[i]
    w = usage[max(0, i - 30):i]
    t = _temp_of(d, temp_map, clim)
    return {
        "lag1": usage[i - 1],
        "lag2": usage[i - 2],
        "lag3": usage[i - 3],
        "lag7": usage[i - 7],
        "lag14": usage[i - 14],
        "roll_mean_7": float(w[-7:].mean()),
        "roll_std_7": float(w[-7:].std(ddof=0)),
        "roll_mean_14": float(w[-14:].mean()),
        "roll_mean_30": float(w.mean()),
        "room_mean": float(np.mean(usage[:i])),
        "trend_7_30": float(w[-7:].mean() - w.mean()),
        "dow_sin": np.sin(2 * np.pi * d.weekday() / 7),
        "dow_cos": np.cos(2 * np.pi * d.weekday() / 7),
        "is_weekend": float(d.weekday() >= 5),
        "doy_sin": np.sin(2 * np.pi * d.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * d.dayofyear / 365.25),
        "is_holiday": float(d.strftime("%m-%d") in holidays),
        "temp": t if temp_map else 0.0,
        "cdd": max(t - 26.0, 0.0) if temp_map else 0.0,
        "hdd": max(12.0 - t, 0.0) if temp_map else 0.0,
    }


def build_dataset(
    daily: pd.DataFrame,
    holidays: set[str] | None = None,
    temp_map: dict | None = None,
    use_weather: bool = True,
) -> pd.DataFrame:
    holidays = holidays or HOLIDAYS
    if use_weather and temp_map is None and "temp_mean" in daily.columns:
        temp_map = dict(zip(daily["date"].dt.strftime("%Y-%m-%d"), daily["temp_mean"]))
    if not use_weather:
        temp_map = None
    clim = float(np.nanmean(list(temp_map.values()))) if temp_map else 22.0

    rows = []
    for room, g in daily.groupby("room_id", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        usage = g["usage"].to_numpy(dtype=float)
        dates = list(g["date"])
        for i in range(MIN_HISTORY, len(g)):
            feat = _feature_row(usage, dates, i, holidays, temp_map, clim)
            if feat is None:
                continue
            feat["y"] = usage[i]
            feat["date"] = dates[i]
            feat["room_id"] = room
            rows.append(feat)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from preprocess import build_daily, load_raw

    ds = build_dataset(build_daily(load_raw()))
    print(ds.shape)
    print(ds.head())
