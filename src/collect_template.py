"""数据采集模板（示意，需按学校实际接口修改）。

使用前提：
  * 只采集本人宿舍，或已明确同意的宿舍；
  * 每日最多 1~2 次，请求间隔 >= 1 秒；
  * 不绕过权限、不共享账号、不采集个人身份信息。

把下面三个地方改成你们学校的实际情况：
  1. API_URL / 请求参数
  2. 登录态获取方式（Cookie、token 或统一认证）
  3. 返回 JSON 的字段路径
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import time
from pathlib import Path

import requests

API_URL = "https://example.edu.cn/api/electricity"   # TODO: 改成真实接口
ROOMS = ["D05"]                                       # TODO: 授权宿舍
OUT = Path("data/raw/readings.csv")
COOKIE = os.environ.get("ELEC_COOKIE", "")            # 不要写死在代码里
HEADERS = {
    "User-Agent": "Mozilla/5.0 (course-project; contact: your-email@example.com)",
    "Cookie": COOKIE,
    "Accept": "application/json",
}


def fetch_balance(room: str) -> tuple[float, float]:
    """返回 (余额, 充值额)。充值额拿不到就返回 0。"""
    resp = requests.get(API_URL, params={"room": room}, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    data = resp.json()
    # TODO: 按真实返回结构调整
    balance = float(data["data"]["balance"])
    recharge = float(data["data"].get("todayRecharge", 0) or 0)
    return balance, recharge


def already_collected(day: str, room: str) -> bool:
    if not OUT.exists():
        return False
    with OUT.open("r", encoding="utf-8-sig", newline="") as f:
        return any(r["date"] == day and r["room_id"] == room for r in csv.DictReader(f))


def append(day: str, room: str, balance: float, recharge: float) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with OUT.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "room_id", "balance", "recharge"])
        w.writerow([day, room, balance, recharge])


def main() -> None:
    if not COOKIE:
        raise SystemExit("请先设置环境变量 ELEC_COOKIE（登录后的 Cookie）")
    day = dt.date.today().isoformat()
    for room in ROOMS:
        if already_collected(day, room):
            print(f"{day} {room} 已采集，跳过")
            continue
        for attempt in range(3):
            try:
                balance, recharge = fetch_balance(room)
                append(day, room, balance, recharge)
                print(f"{day} {room} 余额={balance} 充值={recharge}")
                break
            except Exception as exc:  # noqa: BLE001
                print(f"{day} {room} 第 {attempt + 1} 次失败: {exc}")
                time.sleep(5)
        time.sleep(1)  # 控制频率


if __name__ == "__main__":
    main()
