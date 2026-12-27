"""滚动预测：给定模型和历史序列，逐日递推预测未来 horizon 天。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import HOLIDAYS, _feature_row


def recursive_forecast(
    model,
    usage,
    dates,
    horizon: int = 7,
    holidays: set[str] | None = None,
    temp_map: dict | None = None,
    clim: float = 22.0,
):
    holidays = holidays or HOLIDAYS
    u = list(np.asarray(usage, dtype=float))
    ds = list(dates)
    preds = []
    for _ in range(horizon):
        new_date = ds[-1] + pd.Timedelta(days=1)
        row = _feature_row(np.asarray(u), ds + [new_date], len(u), holidays, temp_map, clim)
        if row is None:
            raise ValueError("历史长度不足，无法构造特征")
        x = pd.DataFrame([row])
        p = float(model.predict(x)[0])
        p = max(p, 0.0)  # 用电量不可能为负
        preds.append(p)
        u.append(p)
        ds.append(new_date)
    return np.asarray(preds)
