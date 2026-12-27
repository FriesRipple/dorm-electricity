"""每日自动抓取电表数据（token 模式，支持多个宿舍）。

原理：网页登录后平台发一个 token，脚本按平台规则签名调用 /api/zndb/getDBRYL。

合规：只抓本人宿舍和已明确同意的宿舍；每天 1 次；token 只存本地。

配置 config.local.json：
{
  "token": "...",
  "dorms": [
    {"roomid": 124678, "roomname": "泰山16#705", "label": "我的宿舍"},
    {"roomid": 124679, "roomname": "泰山16#706", "label": "隔壁宿舍"}
  ],
  "months": ["auto"]
}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "http://cz.scau.edu.cn/api/zndb/getDBRYL"
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.local.json"
OUT = ROOT / "data/raw/all_dorms.csv"
LEGACY = ROOT / "data/raw/real_usage.csv"
BALANCE = ROOT / "data/raw/balance.json"


def signed_post(payload: dict, token: str, api: str = API) -> dict:
    """复刻平台签名：sign = md5(token + md5(json) + 毫秒时间戳)。"""
    body = dict(payload)
    body["timeout"] = 30
    ts = str(int(time.time() * 1000))
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    sign = hashlib.md5((token + hashlib.md5(raw.encode("utf-8")).hexdigest() + ts).encode("utf-8")).hexdigest()
    resp = requests.post(
        api,
        data=raw.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "accesstoken": token,
            "timestamp": ts,
            "sign": sign,
            "Origin": "http://cz.scau.edu.cn",
            "Referer": "http://cz.scau.edu.cn/mobile/index.html",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
        },
        timeout=10,
    )
    return resp.json()


def fetch_balance(dbid, roomid, roomname, token: str) -> dict:
    """读取当前账户余额（元）与更新时间。"""
    data = signed_post(
        {"dbid": dbid, "roomid": str(roomid), "roomname": roomname},
        token,
        api="http://cz.scau.edu.cn/api/zndb/getDBYE",
    )
    if data.get("code") != 0:
        raise RuntimeError(data.get("msg") or "余额读取失败")
    return data.get("data") or {}


def months_to_fetch(cfg: dict) -> list[str]:
    months = cfg.get("months") or ["auto"]
    if "auto" in months:
        now = pd.Timestamp.today()
        return sorted({now.strftime("%Y-%m"), (now - pd.offsets.MonthBegin(1)).strftime("%Y-%m")})
    return months


def fetch_dorm(dorm: dict, months: list[str], token: str) -> pd.DataFrame:
    label = dorm.get("label") or dorm["roomname"]
    rows = []
    for ym in months:
        y, m = map(int, ym.split("-"))
        last = pd.Timestamp(year=y, month=m, day=1).days_in_month
        data = signed_post(
            {
                "roomid": dorm["roomid"],
                "roomname": dorm["roomname"],
                "starttime": f"{ym}-01",
                "endtime": f"{ym}-{last:02d}",
            },
            token,
        )
        if data.get("code") != 0:
            raise RuntimeError(f"{label} {ym} 抓取失败：{data.get('msg')}（code={data.get('code')}）")
        for x in (data.get("data") or {}).get("rows") or []:
            rows.append([x["date"], label, x["ryl"], x["totryl"]])
    df = pd.DataFrame(rows, columns=["date", "room_id", "usage", "total"])
    print(f"{label}: {len(df)} 天")
    return df


def load_existing() -> pd.DataFrame:
    if OUT.exists():
        df = pd.read_csv(OUT, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["date"], format="mixed")
        return df
    if LEGACY.exists():  # 兼容旧文件
        df = pd.read_csv(LEGACY, encoding="utf-8-sig")
        df["date"] = pd.to_datetime(df["date"], format="mixed")
        df["room_id"] = "我的宿舍"
        return df[["date", "room_id", "usage", "total"]]
    return pd.DataFrame(columns=["date", "room_id", "usage", "total"])


def main() -> None:
    if not CONFIG.exists():
        raise RuntimeError(f"缺少配置文件：{CONFIG}")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    token = cfg["token"]
    dorms = cfg.get("dorms") or []
    if not dorms:
        raise RuntimeError("config.local.json 里没有 dorms")
    months = months_to_fetch(cfg)

    frames = [fetch_dorm(d, months, token) for d in dorms]
    new = pd.concat(frames, ignore_index=True)
    old = load_existing()
    merged = pd.concat([old, new], ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"], format="mixed").dt.strftime("%Y-%m-%d")
    merged = merged.drop_duplicates(subset=["date", "room_id"], keep="last").sort_values(["room_id", "date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT, index=False, encoding="utf-8-sig")

    balances = {}
    try:
        dev = signed_post({}, token, api="http://cz.scau.edu.cn/api/zndb/getMyDevice")
        dbmap = {str(x["roomid"]): x["dbid"] for x in (dev.get("data") or {}).get("rows", [])}
    except Exception:  # noqa: BLE001
        dbmap = {}
    for d in dorms:
        label = d.get("label") or d["roomname"]
        dbid = dbmap.get(str(d["roomid"]))
        if dbid is None:
            print(f"{label} 余额跳过：账户未绑定该电表")
            continue
        try:
            b = fetch_balance(dbid, d["roomid"], d["roomname"], token)
            balances[label] = {
                "balance": round(float(b.get("dbye", 0)) / 100.0, 2),
                "online": b.get("online"),
                "time": b.get("cbtime"),
                "updated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            }
            print(f"{label} 余额：{balances[label]['balance']} 元")
        except Exception as exc:  # noqa: BLE001
            print(f"{label} 余额读取失败：{exc}")
    BALANCE.write_text(json.dumps(balances, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：本次新增 {len(new)} 条，文件共 {len(merged)} 条 / {merged['room_id'].nunique()} 个宿舍 -> {OUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] {exc}")
        sys.exit(1)
