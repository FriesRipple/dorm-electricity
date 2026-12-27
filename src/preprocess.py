"""数据清洗：把原始读数变成每日用电量。

支持两种原始格式：
  A. 学校平台直接给"日用电量"（如华南农大电表平台的日用量查询）：
        date, room_id, usage, total
     直接用 usage，total（累计读数）只做校验。
  B. 只有每日余额：
        date, room_id, balance, recharge
     用差分还原：当日用电量 = 前一日余额 + 当日充值 - 当日余额。

再处理负值（记录错误）、极端值（抄表异常）和缺失（漏抓）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_RAW = "data/raw/readings.csv"


def load_raw(path: str = DEFAULT_RAW) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    if "recharge" not in df.columns:
        df["recharge"] = 0.0
    df["recharge"] = pd.to_numeric(df["recharge"], errors="coerce").fillna(0.0)
    if "balance" in df.columns:
        df["balance"] = pd.to_numeric(df["balance"], errors="coerce")
    if "usage" in df.columns:
        df["usage"] = pd.to_numeric(df["usage"], errors="coerce")
    return df


def _clean_usage(raw: pd.DataFrame) -> pd.DataFrame:
    """原始数据已经直接给"日用电量"时（如学校平台的日用量查询），只做清洗。"""
    parts = []
    for room, g in raw.groupby("room_id", sort=False):
        g = g.sort_values("date").copy()
        u = g["usage"].astype(float)
        u[u < 0] = np.nan
        med = u.median()
        q1, q3 = u.quantile([0.25, 0.75])
        upper = q3 + 3 * (q3 - q1)
        u[u > max(upper, med * 3)] = np.nan
        u = u.interpolate(limit_direction="both").fillna(0.0)
        g["usage"] = u.clip(lower=0.0)
        g["balance"] = np.nan
        g["recharge"] = 0.0
        parts.append(g)
    daily = pd.concat(parts).sort_values(["date", "room_id"]).reset_index(drop=True)
    return daily[["date", "room_id", "usage", "balance", "recharge"]]


def build_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """返回 date/room_id/usage/balance/recharge 的整洁表。

    支持两种原始格式：
      1) 有 balance（每日抄表余额）→ 用差分算用电量；
      2) 有 usage（平台直接给日用电量）→ 直接清洗。
    """
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")
    if "usage" in raw.columns and "balance" not in raw.columns:
        return _clean_usage(raw)

    raw = raw.sort_values(["room_id", "date"]).copy()
    parts = []
    for room, g in raw.groupby("room_id", sort=False):
        g = g.sort_values("date").copy()
        prev = g["balance"].shift(1)
        usage = (prev + g["recharge"] - g["balance"]).astype(float)
        if len(usage):
            usage.iloc[0] = np.nan

        # 负值：抄表/记录错误
        usage[usage < 0] = np.nan
        # 极端值：用 IQR 上界与中位数 3 倍中最宽的那个，避免误杀正常高峰
        med = usage.median()
        q1, q3 = usage.quantile([0.25, 0.75])
        upper = q3 + 3 * (q3 - q1)
        usage[usage > max(upper, med * 3)] = np.nan
        # 缺失插值（首尾按邻近值延展）
        usage = usage.interpolate(limit_direction="both")
        usage = usage.fillna(med if pd.notna(med) else 0.0)
        g["usage"] = usage.clip(lower=0.0)
        parts.append(g)

    daily = pd.concat(parts).sort_values(["date", "room_id"]).reset_index(drop=True)
    return daily[["date", "room_id", "usage", "balance", "recharge"]]


if __name__ == "__main__":
    build_daily(load_raw()).to_csv("data/processed/daily.csv", index=False, encoding="utf-8-sig")
    print("已生成 data/processed/daily.csv")
