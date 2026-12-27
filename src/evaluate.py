"""评估：时间序列滚动原点（rolling origin）验证 + 指标计算。

不能随机划分训练/测试集——那会让模型"看到未来"，指标虚高。
这里每次只用到预测起点之前的数据训练，预测之后 7 天，逐日滚动。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import HOLIDAYS, MIN_HISTORY, build_dataset
from forecast import recursive_forecast
from models import make_model


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.abs(err) / np.maximum(denom, 1e-6)) * 100)
    nz = y_true > 0.5
    mape = float(np.mean(np.abs(err[nz]) / y_true[nz]) * 100) if nz.any() else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "sMAPE(%)": smape}


def rolling_eval(
    daily: pd.DataFrame,
    model_name: str,
    horizon: int = 7,
    n_origins: int = 4,
    step: int = 7,
    holidays: set[str] | None = None,
    use_weather: bool = True,
) -> pd.DataFrame:
    holidays = holidays or HOLIDAYS
    dataset = build_dataset(daily, holidays, use_weather=use_weather)
    temp_map = None
    if use_weather and "temp_mean" in daily.columns:
        temp_map = dict(zip(daily["date"].dt.strftime("%Y-%m-%d"), daily["temp_mean"]))
    clim = float(np.nanmean(list(temp_map.values()))) if temp_map else 22.0
    last = daily["date"].max()
    origins, o = [], last - pd.Timedelta(days=horizon - 1)
    while len(origins) < n_origins and o - pd.Timedelta(days=MIN_HISTORY + 7) > daily["date"].min():
        origins.append(o)
        o -= pd.Timedelta(days=step)
    origins.reverse()

    records = []
    for origin in origins:
        train = dataset[dataset["date"] < origin]
        if len(train) < 50:
            continue
        model = make_model(model_name).fit(train.drop(columns=["y", "date", "room_id"]), train["y"])
        for room, g in daily.groupby("room_id"):
            g = g.sort_values("date")
            hist = g[g["date"] < origin]
            if len(hist) < MIN_HISTORY:
                continue
            preds = recursive_forecast(
                model, hist["usage"].to_numpy(), list(hist["date"]), horizon, holidays, temp_map, clim
            )
            future = g[(g["date"] >= origin) & (g["date"] < origin + pd.Timedelta(days=horizon))]
            actual = future["usage"].to_numpy()
            n = min(len(preds), len(actual))
            for h in range(n):
                records.append({
                    "model": model_name, "origin": origin.date().isoformat(), "room_id": room,
                    "date": future["date"].iloc[h].date().isoformat(),
                    "h": h + 1, "y_true": actual[h], "y_pred": preds[h],
                })
    return pd.DataFrame(records)


def compare_models(daily: pd.DataFrame, model_names, horizon: int = 7, n_origins: int = 4, step: int = 7, use_weather: bool = True):
    all_rec = []
    for name in model_names:
        rec = rolling_eval(daily, name, horizon=horizon, n_origins=n_origins, step=step, use_weather=use_weather)
        if len(rec):
            all_rec.append(rec)
    detail = pd.concat(all_rec, ignore_index=True)

    rows = []
    for name, g in detail.groupby("model"):
        m = metrics(g["y_true"], g["y_pred"])
        m["model"] = name
        m["样本数"] = len(g)
        # 不同预测步长的误差，看模型会不会"越推越偏"
        for h in (1, 7):
            sub = g[g["h"] == h]
            m[f"MAE@{h}日"] = float(np.mean(np.abs(sub["y_pred"] - sub["y_true"]))) if len(sub) else np.nan
        rows.append(m)
    summary = pd.DataFrame(rows)[[
        "model", "MAE", "RMSE", "MAPE(%)", "sMAPE(%)", "MAE@1日", "MAE@7日", "样本数"
    ]].sort_values("MAE")
    return detail, summary
