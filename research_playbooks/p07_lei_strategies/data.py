"""P07 独立 Yahoo 日线快照；只读公开来源，不写入正式行情库。"""

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

from research_playbooks.p01_trend_momentum.data import digest
from research_playbooks.questdb_source import QuestDBReader

ROOT = Path(__file__).resolve().parent
SYMBOLS = ["^NDX", "TQQQ", "QQQ", "SPY", "RSP", "IWY", "MOAT", "PFF", "VNQ", "SPMO", "SCHD", "QQQI"]
START, END = "2006-01-01", "2026-10-31"


def parse_chart(result, symbol):
    meta = result["meta"]
    if meta.get("symbol") != symbol or meta.get("currency") != "USD":
        raise ValueError(f"{symbol}: 证券身份或币种不符")
    expected_type = "INDEX" if symbol == "^NDX" else "ETF"
    if meta.get("instrumentType") != expected_type:
        raise ValueError(f"{symbol}: 资产类型不符")
    q = result["indicators"]["quote"][0]
    frame = pd.DataFrame(q)
    frame["date"] = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )
    frame["adj_close"] = result["indicators"]["adjclose"][0]["adjclose"]
    frame["symbol"] = symbol
    # Yahoo OHLC 已拆股调整，不能再乘拆股因子；这里只加分配调整因子。
    factor = frame.adj_close / frame.close
    for col in ["open", "high", "low"]:
        frame["adj_" + col] = frame[col] * factor
    frame["dividend"] = 0.0
    frame["split_factor"] = 1.0
    for kind, col in [("dividends", "dividend"), ("splits", "split_factor")]:
        for event in result.get("events", {}).get(kind, {}).values():
            day = (
                pd.Timestamp(event["date"], unit="s", tz="UTC")
                .tz_convert("America/New_York")
                .normalize()
                .tz_localize(None)
            )
            if not (pd.Timestamp(START) <= day < pd.Timestamp(END)):
                raise ValueError("来源包含请求区间外事件")
            mask = frame.date.eq(day)
            if mask.sum() != 1:
                raise ValueError(f"{symbol}: 公司行动缺少对应交易日")
            frame.loc[mask, col] = (
                event["amount"]
                if kind == "dividends"
                else event["numerator"] / event["denominator"]
            )
    return frame.sort_values("date").reset_index(drop=True)


def validate(frame):
    if set(frame.symbol) != set(SYMBOLS) or frame.duplicated(["symbol", "date"]).any():
        raise ValueError("资产集合或唯一键不符")
    if not frame.date.between(pd.Timestamp(START), pd.Timestamp(END), inclusive="left").all():
        raise ValueError("超出冻结历史范围")
    cal = xc.get_calendar("XNYS", start=START, end=END).sessions
    reports = []
    for symbol, part in frame.groupby("symbol", sort=False):
        part = part.sort_values("date")
        expected = cal[(cal >= part.date.min()) & (cal < END)]
        actual = pd.DatetimeIndex(part.date)
        missing, extra = expected.difference(actual), actual.difference(expected)
        if len(missing) or len(extra):
            raise ValueError(f"{symbol}: 缺 {len(missing)} 日，多 {len(extra)} 日；不前填")
        for prefix in ["", "adj_"]:
            p = part[[prefix + c for c in ["open", "high", "low", "close"]]]
            if not np.isfinite(p.to_numpy()).all() or (p <= 0).any().any():
                raise ValueError(f"{symbol}: 缺失/非正价格")
            o, h, low, c = (p.iloc[:, i] for i in range(4))
            if ((h + 1e-5 < np.maximum(o, c)) | (low - 1e-5 > np.minimum(o, c))).any():
                raise ValueError(f"{symbol}: OHLC 不变量失败")
        if not np.isfinite(part.volume).all() or (part.volume < 0).any():
            raise ValueError(f"{symbol}: 非法成交量")
        if not np.isfinite(part[["dividend", "split_factor"]].to_numpy()).all():
            raise ValueError("公司行动缺失")
        if (part.dividend < 0).any() or (part.split_factor <= 0).any():
            raise ValueError("公司行动值非法")
        factor = part.adj_close / part.close
        events = part.dividend.ne(0) | part.split_factor.ne(1)
        # float32 来源会留下微小舍入；这里报告公司行动之外的大幅因子跳变。
        suspicious = factor.pct_change().abs().gt(0.001) & ~events
        if suspicious.any():
            raise ValueError(f"{symbol}: 无公司行动解释的复权跳变")
        reports.append(
            dict(
                symbol=symbol,
                rows=len(part),
                start=str(actual.min().date()),
                end=str(actual.max().date()),
                missing=len(missing),
                extra=len(extra),
                zero_volume=int(part.volume.eq(0).sum()),
                dividends=int(part.dividend.ne(0).sum()),
                splits=int(part.split_factor.ne(1).sum()),
            )
        )
    return pd.DataFrame(reports)


def refresh(config=None):
    out = ROOT / "output" / "snapshots" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        created_utc=datetime.now(UTC).isoformat(),
        provider="YAHOO",
        start=START,
        end_exclusive=END,
        scope="historical_reconstruction",
        files={},
        quote_basis="split_adjusted",
        adjusted_basis="current_vintage_total_return",
    )
    if config:
        reader = QuestDBReader(config)
        sql = """select symbol,provider,count(),min(trade_date),max(trade_date)
            from us_equity_daily where symbol in
            ('TQQQ','RSP','IWY','MOAT','PFF','VNQ','SPMO','SCHD','QQQI','QQQ','SPY')
            and trade_date < '2024-01-01' group by symbol,provider"""
        audit = reader.query(sql)
        audit.to_csv(out / "questdb_inventory_pre2024.csv", index=False)
        manifest["questdb_audit_query"] = sql
    frames = []
    for symbol in SYMBOLS:
        query = urllib.parse.urlencode(
            dict(
                period1=int(pd.Timestamp(START, tz="UTC").timestamp()),
                period2=int(pd.Timestamp(END, tz="UTC").timestamp()),
                interval="1d",
                events="div,splits",
            )
        )
        url = (
            "https://query1.finance.yahoo.com/v8/finance/chart/"
            + urllib.parse.quote(symbol, safe="")
            + "?"
            + query
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"{symbol}: 公开行情读取失败 {type(exc).__name__}；未发布快照"
            ) from None
        if payload["chart"].get("error") or not payload["chart"].get("result"):
            raise ValueError(f"{symbol}: 无有效行情")
        result = payload["chart"]["result"][0]
        frames.append(parse_chart(result, symbol))
        # meta 会带请求区间外的最新报价，仅保留身份字段，不将它混入历史证据。
        result["meta"] = {
            k: result["meta"].get(k)
            for k in [
                "symbol",
                "currency",
                "instrumentType",
                "exchangeName",
                "longName",
                "exchangeTimezoneName",
            ]
        }
        file = out / (symbol.replace("^", "") + ".json")
        file.write_text(json.dumps(result))
        manifest["files"][file.name] = dict(sha256=digest(file), url=url)
        print(symbol, len(frames[-1]))
        time.sleep(0.25)
    frame = pd.concat(frames, ignore_index=True)
    quality = validate(frame)
    quality.to_csv(out / "quality.csv", index=False)
    frame.to_parquet(out / "daily.parquet", index=False)
    for file in out.iterdir():
        if file.name not in manifest["files"]:
            manifest["files"][file.name] = dict(sha256=digest(file))
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (out.parent / "latest.txt").write_text(out.name)
    print(quality.to_string(index=False))
    return out


def load_snapshot():
    parent = ROOT / "output" / "snapshots"
    path = (
        Path(os.environ["P07_SNAPSHOT"])
        if os.getenv("P07_SNAPSHOT")
        else parent / (parent / "latest.txt").read_text().strip()
    )
    manifest = json.loads((path / "manifest.json").read_text())
    for name, record in manifest["files"].items():
        if digest(path / name) != record["sha256"]:
            raise ValueError(f"快照哈希失败: {name}")
    frame = pd.read_parquet(path / "daily.parquet")
    # 从保存的来源响应重新映射，与标准化 Parquet 独立核对。
    replay = pd.concat(
        [
            parse_chart(json.loads((path / (s.replace("^", "") + ".json")).read_text()), s)
            for s in SYMBOLS
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(frame, replay)
    return path, frame, validate(frame), manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", required=True)
    args = parser.parse_args()
    refresh(Path(os.environ["QUESTDB_CONFIG"]) if os.getenv("QUESTDB_CONFIG") else None)
