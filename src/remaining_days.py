"""核心业务：把"未来每日用电量预测"换算成"还能用几天"。

思路（蒙特卡洛）：
1. 用模型递推预测未来每天的平均用电量；
2. 给每天的用电量叠加一个乘性随机扰动（模拟天气、临时大功率电器等不确定性）；
3. 模拟 N 条未来用电路径，累计到余额耗尽，得到"剩余天数"的分布；
4. 输出中位数（一般预期）和 10% 分位（保守估计：90% 的可能是这之前不会断）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import HOLIDAYS
from forecast import recursive_forecast
from models import make_model


def simulate_days(
    pred_usage: np.ndarray,
    balance: float,
    sigma_rel: float = 0.15,
    n_sim: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """返回每次模拟的"还能用几天"。"""
    rng = np.random.default_rng(seed)
    pred_usage = np.maximum(np.asarray(pred_usage, dtype=float), 0.05)
    horizon = len(pred_usage)
    paths = pred_usage[None, :] * np.exp(rng.normal(0.0, sigma_rel, size=(n_sim, horizon)))
    cum = np.cumsum(paths, axis=1)
    hit = cum >= balance
    days = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, horizon + 1)
    return days


def true_days(actual_usage: np.ndarray, balance: float) -> int:
    cum = np.cumsum(np.maximum(np.asarray(actual_usage, dtype=float), 0.0))
    hit = np.where(cum >= balance)[0]
    return int(hit[0] + 1) if len(hit) else 10 ** 6


def predict_room_days(
    model,
    history: pd.DataFrame,
    balance: float,
    horizon: int = 45,
    sigma_rel: float = 0.15,
    n_sim: int = 1500,
    seed: int = 0,
) -> dict:
    history = history.sort_values("date")
    preds = recursive_forecast(
        model, history["usage"].to_numpy(), list(history["date"]), horizon, HOLIDAYS
    )
    days = simulate_days(preds, balance, sigma_rel=sigma_rel, n_sim=n_sim, seed=seed)
    return {
        "预计天数_中位": float(np.median(days)),
        "保守天数_P10": float(np.percentile(days, 10)),
        "乐观天数_P90": float(np.percentile(days, 90)),
        "日均预测": float(np.mean(preds[:7])),
    }


def backtest_days(
    daily: pd.DataFrame,
    model_name: str = "ridge",
    n_origins: int = 4,
    step: int = 14,
    horizon: int = 45,
    sigma_rel: float = 0.15,
    seed: int = 0,
):
    """历史回溯：站在过去某一天，预测"还能用几天"，再和真实耗尽天数比较。"""
    last = daily["date"].max()
    origins, o = [], last - pd.Timedelta(days=horizon)
    while len(origins) < n_origins and o - pd.Timedelta(days=40) > daily["date"].min():
        origins.append(o)
        o -= pd.Timedelta(days=step)
    origins.reverse()

    from features import build_dataset

    dataset = build_dataset(daily)
    records = []
    for origin in origins:
        train = dataset[dataset["date"] < origin]
        model = make_model(model_name).fit(train.drop(columns=["y", "date", "room_id"]), train["y"])
        for room, g in daily.groupby("room_id"):
            g = g.sort_values("date")
            hist = g[g["date"] < origin]
            if len(hist) < 40:
                continue
            bal_row = hist.iloc[-1]
            balance = float(bal_row["balance"])
            actual_future = g[g["date"] >= origin]["usage"].to_numpy()
            if len(actual_future) < 10:
                continue
            td = true_days(actual_future, balance)
            if td > horizon:
                continue
            est = predict_room_days(model, hist, balance, horizon, sigma_rel, seed=seed)
            records.append({
                "origin": origin.date().isoformat(), "room_id": room,
                "balance": balance, "真实天数": td,
                "预测天数_中位": est["预计天数_中位"],
                "绝对误差": abs(est["预计天数_中位"] - td),
                "是否±1天内": int(abs(est["预计天数_中位"] - td) <= 1),
            })
    detail = pd.DataFrame(records)
    if len(detail) == 0:
        return detail, {"样本数": 0}
    summary = {
        "样本数": len(detail),
        "天数MAE": round(float(detail["绝对误差"].mean()), 2),
        "±1天命中率(%)": round(float(detail["是否±1天内"].mean() * 100), 1),
        "偏差(预测-真实)": round(float((detail["预测天数_中位"] - detail["真实天数"]).mean()), 2),
    }
    return detail, summary
