"""对外接口：输入一个宿舍的历史日用电量和当前余额，输出"还能用几天"。

网页（app.py）、命令行、以后的接口服务都调用这里，保证逻辑只有一份。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import FEATURES, build_dataset
from forecast import recursive_forecast
from models import make_model
from remaining_days import simulate_days


def _prepare_weather(
    daily: pd.DataFrame, use_weather: bool
) -> tuple[pd.DataFrame, dict | None, float, dict]:
    """给日用电表补上历史气温与未来预报，返回 (数据, 日均温表, 气候均值, 最高/最低温表)。"""
    if not use_weather:
        return daily, None, 22.0, {}
    df = daily
    if "temp_mean" not in df.columns:
        try:
            from weather import attach

            df = attach(daily)
        except Exception:
            return daily, None, 22.0, {}
    temp_map = dict(zip(df["date"].dt.strftime("%Y-%m-%d"), df["temp_mean"]))
    wx = {}
    if "temp_max" in df.columns:
        for _, r in df.iterrows():
            wx[r["date"].strftime("%Y-%m-%d")] = (r["temp_max"], r["temp_min"])
    try:
        from weather import fetch_forecast

        fc = fetch_forecast(16)
        for _, r in fc.iterrows():
            k = r["date"].strftime("%Y-%m-%d")
            if k not in temp_map or pd.isna(temp_map[k]):
                temp_map[k] = r["temp_mean"]
            if k not in wx:
                wx[k] = (r["temp_max"], r["temp_min"])
    except Exception:
        pass
    clim = float(np.nanmean(list(temp_map.values()))) if temp_map else 22.0
    return df, temp_map, clim, wx


def estimate_days(
    daily: pd.DataFrame,
    room_id: str,
    balance: float,
    price: float = 0.65,
    model_name: str = "gbr",
    horizon: int = 45,
    sigma_rel: float = 0.15,
    n_sim: int = 2000,
    use_weather: bool = True,
) -> dict:
    """daily: date/room_id/usage 的整洁表；balance 单位与 price 一致（元）。

    返回：
      days_median / days_p10 / days_p90：中位、保守（90% 概率够用）、乐观
      forecast：未来每日预测（date, usage, cost）
      history：最近 30 天真实值，给网页画图
    """
    hist = daily[daily["room_id"] == room_id].sort_values("date")
    if len(hist) < 40:
        raise ValueError(f"宿舍 {room_id} 只有 {len(hist)} 天数据，至少需要 40 天")

    df, temp_map, clim, wx = _prepare_weather(daily, use_weather)
    # 只用这个宿舍自己的数据训练，保证结果不受其他宿舍影响
    room_df = df[df["room_id"] == room_id]
    dataset = build_dataset(room_df, temp_map=temp_map, use_weather=temp_map is not None)
    model = make_model(model_name).fit(dataset[FEATURES], dataset["y"])

    preds = recursive_forecast(
        model, hist["usage"].to_numpy(dtype=float), list(hist["date"]), horizon,
        temp_map=temp_map, clim=clim,
    )
    cost = preds * price  # 把"度"换成"元"，和余额同单位
    days = simulate_days(cost, balance, sigma_rel=sigma_rel, n_sim=n_sim)

    future_dates = pd.date_range(hist["date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon)
    forecast = pd.DataFrame({"date": future_dates, "usage": preds, "cost": cost})
    if temp_map:
        keys = [d.strftime("%Y-%m-%d") for d in future_dates]
        forecast["temp"] = [temp_map.get(k) for k in keys]
        forecast["temp_max"] = [wx.get(k, (np.nan, np.nan))[0] for k in keys]
        forecast["temp_min"] = [wx.get(k, (np.nan, np.nan))[1] for k in keys]

    return {
        "room_id": room_id,
        "days_median": float(np.median(days)),
        "days_p10": float(np.percentile(days, 10)),
        "days_p90": float(np.percentile(days, 90)),
        "avg_usage_7d": float(preds[:7].mean()),
        "forecast": forecast,
        "history": hist.tail(30)[["date", "usage"]].reset_index(drop=True),
        "used_weather": temp_map is not None,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocess import build_daily, load_raw

    root = Path(__file__).resolve().parents[1]
    daily = build_daily(load_raw(str(root / "data/raw/readings.csv")))
    r = estimate_days(daily, "D01", balance=50.0, price=0.65, use_weather=False)
    print({k: round(v, 2) for k, v in r.items() if isinstance(v, float)})
    print(r["forecast"].head().to_string(index=False))
