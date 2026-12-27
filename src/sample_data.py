"""生成模拟的宿舍日用电数据。

用途：在还没有拿到真实数据时，先把"采集 → 清洗 → 特征 → 建模 → 预测剩余天数"
整条流水线跑通，并作为报告中的"方法验证"部分。
真实数据接入后，只需把 data/raw/readings.csv 换成真实抓取结果即可。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_sample(
    out_csv: str,
    n_rooms: int = 8,
    days: int = 150,
    seed: int = 42,
    start: str = "2026-07-01",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=days, freq="D")
    doy = dates.dayofyear.to_numpy()
    dow = dates.dayofweek.to_numpy()
    md = [(d.month, d.day) for d in dates]
    # 国庆假期留校人数少，用电明显下降
    holiday = np.array([1 if (m == 10 and 1 <= d <= 7) else 0 for m, d in md])

    rows = []
    for r in range(n_rooms):
        base = rng.uniform(2.2, 5.0)
        # 季节性：夏季（空调）高、冬季次之
        seasonal = 1 + 0.30 * np.cos(2 * np.pi * (doy - 200) / 365.0)
        weekday = np.where(dow >= 5, 1.18, np.where(dow == 4, 1.05, 0.97))
        hol = np.where(holiday == 1, 0.45, 1.0)
        noise = rng.lognormal(mean=0.0, sigma=0.13, size=days)
        usage = base * seasonal * weekday * hol * noise
        # 偶发大功率电器（吹风机、电锅等）
        spike = rng.random(days) < 0.02
        usage[spike] *= rng.uniform(1.5, 2.2, spike.sum())
        # 偶发长期外出
        away = rng.random(days) < 0.01
        usage[away] *= rng.uniform(0.1, 0.3, away.sum())
        usage = np.round(usage, 2)

        balance = rng.uniform(80, 150)
        for i in range(days):
            recharge = 0.0
            if balance - usage[i] < 20:  # 快用完时充值
                recharge = float(rng.choice([50.0, 100.0]))
            balance = round(balance + recharge - usage[i], 2)
            rows.append((dates[i].date().isoformat(), f"D{r + 1:02d}", balance, recharge))

    df = pd.DataFrame(rows, columns=["date", "room_id", "balance", "recharge"])
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/readings.csv"
    generate_sample(path)
    print(f"已生成模拟数据: {path}")
