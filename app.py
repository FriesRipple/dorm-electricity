"""网页版：选择宿舍 → 自动拉取该宿舍历史 → 结合天气算“还能用几天”。

运行：streamlit run app.py --server.address 0.0.0.0
手机：同一 Wi-Fi 下访问终端里显示的 Network URL（或侧边栏的地址）。
"""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict_api import estimate_days  # noqa: E402
from preprocess import build_daily  # noqa: E402

DATA = ROOT / "data/raw/all_dorms.csv"
LEGACY = ROOT / "data/raw/real_usage.csv"
SAMPLE = ROOT / "data/raw/usage_format_example.csv"
CONFIG = ROOT / "config.local.json"
BALANCE = ROOT / "data/raw/balance.json"
DEMO_MODE = not DATA.exists() and not CONFIG.exists()

st.set_page_config(page_title="宿舍电量还能用几天", page_icon="🔋", layout="wide")
st.title("🔋 宿舍电量还能用几天")
st.caption("选宿舍 → 自动拉取历史 → 结合天气预报，估算当前余额还能撑多久")


def online(host: str = "cz.scau.edu.cn", port: int = 80, timeout: float = 1.5) -> bool:
    """快速判断能不能连学校平台，断网时跳过自动更新，避免卡住。"""
    import socket

    try:
        socket.create_connection((host, port), timeout).close()
        return True
    except OSError:
        return False


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:  # noqa: BLE001
        return "127.0.0.1"


def load_config() -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    return {"token": "", "dorms": [], "months": ["auto"]}


def save_config(cfg: dict) -> None:
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def refresh_all() -> str:
    try:
        from fetch_daily import main as fetch_main

        fetch_main()
        return "ok"
    except BaseException as exc:  # noqa: BLE001
        return str(exc)


def add_dorm(roomid: int, roomname: str, label: str) -> str:
    """把新宿舍写进配置，并拉取两年历史。"""
    from fetch_daily import fetch_dorm

    cfg = load_config()
    if any(d.get("roomid") == roomid for d in cfg.get("dorms", [])):
        return "这个房间号已经添加过了"
    dorm = {"roomid": roomid, "roomname": roomname, "label": label or roomname}
    try:
        months = pd.period_range("2024-12", pd.Timestamp.today(), freq="M").strftime("%Y-%m").tolist()
        df = fetch_dorm(dorm, months, cfg["token"])
    except Exception as exc:  # noqa: BLE001
        return f"拉取失败：{exc}"

    old = pd.read_csv(DATA, encoding="utf-8-sig") if DATA.exists() else pd.DataFrame(
        columns=["date", "room_id", "usage", "total"]
    )
    merged = pd.concat([old, df], ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"], format="mixed").dt.strftime("%Y-%m-%d")
    merged = merged.drop_duplicates(subset=["date", "room_id"], keep="last")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(DATA, index=False, encoding="utf-8-sig")

    cfg.setdefault("dorms", []).append(dorm)
    save_config(cfg)
    return "ok"


def load_user_balance(tok: str, roomid, roomname: str, label: str):
    """用用户自己的 token 读取该宿舍余额，存入本次会话。"""
    from fetch_daily import fetch_balance, signed_post

    try:
        dev = signed_post({}, tok, api="http://cz.scau.edu.cn/api/zndb/getMyDevice")
        rows = (dev.get("data") or {}).get("rows") or []
        m = next((r for r in rows if str(r["roomid"]) == str(roomid)), None)
        if not m:
            return None
        b = fetch_balance(m["dbid"], m["roomid"], m["roomname"], tok)
        val = round(float(b.get("dbye", 0)) / 100.0, 2)
        st.session_state["u_balance"] = val
        st.session_state["u_balance_room"] = label
        st.session_state.pop(f"bal_{label}", None)
        return val
    except Exception:  # noqa: BLE001
        return None


def delete_dorm(label: str) -> None:
    """从配置和本地数据里删除一个宿舍（不影响平台账户）。"""
    cfg = load_config()
    cfg["dorms"] = [d for d in cfg.get("dorms", []) if (d.get("label") or d["roomname"]) != label]
    save_config(cfg)
    if DATA.exists():
        df = pd.read_csv(DATA, encoding="utf-8-sig")
        df = df[df["room_id"].astype(str) != label]
        df.to_csv(DATA, index=False, encoding="utf-8-sig")


if "last_refresh" not in st.session_state:
    if DEMO_MODE:
        st.session_state.last_refresh = "demo"
    else:
        st.session_state.last_refresh = refresh_all() if online() else "offline"

raw = None
if st.session_state.get("user_fetched") is not None:
    raw = st.session_state["user_fetched"]
elif DATA.exists():
    raw = pd.read_csv(DATA, encoding="utf-8-sig")
elif LEGACY.exists():
    raw = pd.read_csv(LEGACY, encoding="utf-8-sig")
    raw["room_id"] = "我的宿舍"
elif SAMPLE.exists():
    raw = pd.read_csv(SAMPLE, encoding="utf-8-sig")
    raw["date"] = pd.to_datetime(raw["date"])
    target = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    if raw["date"].max() < target:
        raw["date"] = raw["date"] + (target - raw["date"].max())
    if "room_id" in raw.columns:
        raw["room_id"] = "示例-" + raw["room_id"].astype(str)
    else:
        raw["room_id"] = "示例宿舍"

with st.sidebar:
    st.header("① 宿舍")
    if DEMO_MODE:
        st.caption("云端演示版：当前为示例数据（日期已对齐到最近一天）；可在下方上传 CSV，或输入平台 token 查询自己的宿舍。")
    with st.expander("用自己的数据（可选）"):
        up = st.file_uploader(
            "上传电表平台导出的 CSV（date, usage）", type=["csv"], key="user_csv"
        )
        if up is not None:
            try:
                raw = pd.read_csv(up, encoding="utf-8-sig")
                if "room_id" not in raw.columns:
                    raw["room_id"] = "上传的宿舍"
                raw["date"] = pd.to_datetime(raw["date"], format="mixed")
                st.caption(f"已载入 {len(raw)} 天")
            except Exception as exc:  # noqa: BLE001
                st.error(f"文件读不了：{exc}")

    if DEMO_MODE or not load_config().get("token"):
        with st.expander("查询我的宿舍（需登录学校平台）"):
            st.caption(
                '登录 cz.scau.edu.cn 后按 F12 → Console，输入 '
                'getCookies("scauelectric","token") 回车并复制结果；'
                '把 token 粘到下面，按回车后再点按钮。'
            )
            tok = st.text_input("平台 token（仅本次会话使用）", type="password", key="u_token")
            if st.button("读取我的宿舍", key="u_devices"):
                if not tok.strip():
                    st.warning("请先在平台 token 框粘贴 token（粘贴后按回车），再点按钮")
                else:
                    from fetch_daily import signed_post

                    try:
                        with st.spinner("正在读取账号绑定的宿舍…"):
                            resp = signed_post({}, tok.strip(), api="http://cz.scau.edu.cn/api/zndb/getMyDevice")
                        rows = (resp.get("data") or {}).get("rows") or []
                        if rows:
                            st.session_state["u_devices"] = rows
                            st.success(f"找到 {len(rows)} 个宿舍")
                        else:
                            st.session_state.pop("u_devices", None)
                            st.warning("这个账号还没有绑定电表，请先在学校平台绑定，或用下面的手动填写方式。")
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"读取失败：{exc}")

            rows = st.session_state.get("u_devices") or []
            if rows:
                names = [r["roomname"] for r in rows]
                sel = st.selectbox("选择我的宿舍", names, key="u_sel")
                sel_row = next(r for r in rows if r["roomname"] == sel)
                if st.button("拉取并加载", key="u_fetch", use_container_width=True):
                    from fetch_daily import fetch_dorm

                    months = pd.period_range("2024-12", pd.Timestamp.today(), freq="M").strftime("%Y-%m").tolist()
                    dorm = {"roomid": sel_row["roomid"], "roomname": sel_row["roomname"], "label": sel_row["roomname"]}
                    try:
                        with st.spinner("正在拉取近两年数据…"):
                            df = fetch_dorm(dorm, months, tok.strip())
                        df["date"] = pd.to_datetime(df["date"], format="mixed")
                        st.session_state["user_fetched"] = df
                        bal = load_user_balance(tok.strip(), dorm["roomid"], dorm["roomname"], dorm["label"])
                        extra = f"，余额 {bal:.2f} 元" if bal is not None else ""
                        st.success(f"已加载「{dorm['label']}」{len(df)} 天数据{extra}")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"拉取失败：{exc}")

            if st.checkbox("手动填写房间号（可选）", key="u_manual"):
                rid = st.text_input("房间号 NO.", placeholder="124678", key="u_rid")
                rname = st.text_input("房间名", placeholder="泰山16#705", key="u_rname")
                if st.button("手动拉取", key="u_fetch_manual"):
                    from fetch_daily import fetch_dorm

                    if not tok.strip():
                        st.warning("请先在平台 token 框粘贴 token（粘贴后按回车），再点手动拉取")
                    elif not rid.strip().isdigit():
                        st.warning("请填写房间号（页面 NO. 后面的数字）")
                    else:
                        months = pd.period_range("2024-12", pd.Timestamp.today(), freq="M").strftime("%Y-%m").tolist()
                        label = rname.strip() or f"宿舍{rid.strip()}"
                        dorm = {
                            "roomid": int(rid.strip()),
                            "roomname": rname.strip() or f"NO.{rid.strip()}",
                            "label": label,
                        }
                        try:
                            with st.spinner("正在拉取近两年数据…"):
                                df = fetch_dorm(dorm, months, tok.strip())
                            df["date"] = pd.to_datetime(df["date"], format="mixed")
                            st.session_state["user_fetched"] = df
                            bal = load_user_balance(tok.strip(), dorm["roomid"], dorm["roomname"], label)
                            extra = f"，余额 {bal:.2f} 元" if bal is not None else ""
                            st.success(f"已加载「{label}」{len(df)} 天数据{extra}")
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"拉取失败：{exc}")

            if st.session_state.get("user_fetched") is not None:
                if st.button("恢复示例数据", key="u_reset"):
                    st.session_state.pop("user_fetched", None)
                    st.rerun()

    if raw is None:
        st.error("还没有数据。请先运行 更新数据.bat，或在下面添加宿舍。")
        rooms = []
    else:
        rooms = sorted(raw["room_id"].astype(str).unique())
        room = st.selectbox("选择宿舍", rooms)
        info = raw[raw["room_id"].astype(str) == room]
        st.caption(f"{len(info)} 天，截至 {pd.to_datetime(info['date']).max().date()}")

        if not DEMO_MODE:
            with st.expander("管理宿舍"):
                sure = st.checkbox("确认删除当前选中的宿舍")
                if st.button("删除", disabled=not sure):
                    delete_dorm(room)
                    st.session_state.pop("daily_w", None)
                    st.session_state.pop("sig", None)
                    st.success(f"已删除「{room}」，正在刷新…")
                    st.rerun()

    if not DEMO_MODE:
        with st.expander("添加宿舍"):
            with st.form("add_dorm"):
                rid = st.text_input("房间号（NO. 后面那串数字）", placeholder="124679")
                rname = st.text_input("房间名", placeholder="泰山16#706")
                label = st.text_input("显示名称（可空）", placeholder="隔壁宿舍")
                ok = st.form_submit_button("拉取并添加")
            if ok:
                if not rid.strip().isdigit() or not rname.strip():
                    st.warning("房间号要填数字，房间名不能为空")
                else:
                    with st.spinner("正在拉取近两年数据…"):
                        msg = add_dorm(int(rid), rname.strip(), label.strip())
                    if msg == "ok":
                        st.success("添加成功，正在刷新…")
                        st.rerun()
                    else:
                        st.error(msg)

        if st.button("更新全部宿舍", use_container_width=True):
            st.session_state.last_refresh = refresh_all()
            st.rerun()

    if st.session_state.last_refresh not in ("ok", "demo"):
        st.warning(f"自动更新未成功（不影响查看）：{st.session_state.last_refresh}")

    if not DEMO_MODE:
        st.divider()
        st.caption(f"手机访问：http://{lan_ip()}:8501 （同一 Wi-Fi）")

if raw is None or not rooms:
    st.stop()

try:
    base = build_daily(raw)
except Exception as exc:  # noqa: BLE001
    st.error(f"数据读不了：{exc}")
    st.stop()

sig = (len(raw), str(pd.to_datetime(raw["date"]).max().date()))
if st.session_state.get("sig") != sig:
    with st.spinner("正在获取气象数据…"):
        try:
            from weather import attach

            base = attach(base)
            st.session_state.weather_ok = True
        except Exception as exc:  # noqa: BLE001
            st.session_state.weather_ok = False
            st.session_state.weather_err = str(exc)
    st.session_state.sig = sig
    st.session_state.daily_w = base

daily = st.session_state.daily_w
if not st.session_state.get("weather_ok", False):
    st.warning(f"气象数据获取失败，本次未使用天气：{st.session_state.get('weather_err', '')}")

balances = {}
if BALANCE.exists():
    try:
        balances = json.loads(BALANCE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        balances = {}

with st.sidebar:
    st.header("② 参数")
    bal_info = balances.get(room, {})
    default_bal = float(bal_info.get("balance", 30.0))
    if st.session_state.get("u_balance") is not None and st.session_state.get("u_balance_room") == room:
        default_bal = float(st.session_state["u_balance"])
    balance = st.number_input(
        "剩余金额（元）", min_value=0.0, value=default_bal, step=1.0, key=f"bal_{room}"
    )
    if st.session_state.get("u_balance") is not None and st.session_state.get("u_balance_room") == room:
        st.caption(f"自动读取：{default_bal:.2f} 元（来自本次会话）")
    elif bal_info:
        st.caption(f"自动读取：{default_bal:.2f} 元 · 更新于 {bal_info.get('time', '')}")
    price = st.number_input("电价（元/度）", min_value=0.1, value=0.61, step=0.01)
    go = st.button("算一算", type="primary", use_container_width=True)

if go:
    try:
        r = estimate_days(daily, room, balance=balance, price=price)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("预计还能用", f"{r['days_median']:.0f} 天")
    c2.metric("保守估计（90% 把握）", f"{r['days_p10']:.0f} 天")
    c3.metric("乐观估计", f"{r['days_p90']:.0f} 天")

    hist = r["history"].assign(类型="历史")
    fut = r["forecast"][["date", "usage"]].assign(类型="预测")
    chart_df = pd.concat([hist, fut])
    chart = (
        alt.Chart(chart_df)
        .mark_line(point=alt.OverlayMarkDef(size=26))
        .encode(
            x=alt.X("date:T", title="日期", axis=alt.Axis(format="%m/%d", labelAngle=-45, tickCount=12)),
            y=alt.Y("usage:Q", title="用电量（度）"),
            color=alt.Color(
                "类型:N",
                title="",
                scale=alt.Scale(domain=["历史", "预测"], range=["#1E2BFA", "#8FA0FF"]),
            ),
        )
        .properties(height=340)
    )
    st.altair_chart(chart, use_container_width=True)

    st.caption(
        f"未来 7 天日均预测 {r['avg_usage_7d']:.2f} 度，按 {price:.2f} 元/度折算"
        f"{'，已结合天气预报' if r.get('used_weather') else '，未使用天气'}"
    )
    fc = r["forecast"]
    if "temp_max" in fc.columns and fc["temp_max"].notna().any():
        parts = [
            f"{row.date:%m/%d} {row.temp_max:.0f}°/{row.temp_min:.0f}°"
            for _, row in fc.head(7).iterrows()
            if pd.notna(row.temp_max)
        ]
        st.caption("未来 7 天天气（最高/最低）：" + " · ".join(parts))

    with st.expander("未来 7 天明细"):
        show = fc.head(7).rename(
            columns={
                "date": "日期",
                "usage": "预测用电（度）",
                "cost": "费用（元）",
                "temp": "日均温（℃）",
                "temp_max": "最高温（℃）",
                "temp_min": "最低温（℃）",
            }
        )
        st.dataframe(show, use_container_width=True, hide_index=True)
else:
    st.info("左侧选宿舍、填余额，点「算一算」。")
