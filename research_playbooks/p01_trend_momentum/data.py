"""P01 的有界开发期快照与质量门禁，不读取最终留出期行情。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd
import polars as pl

from research_playbooks.questdb_source import QuestDBReader
from utils.data_quality import check_ohlc_invariants

ROOT = Path(__file__).resolve().parent
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
END = "2024-01-01"
QUERIES = {
    "etf": """select trade_date, symbol, provider, currency, raw_price_basis,
        open, high, low, close, volume, adj_open, adj_high, adj_low, adj_close,
        adj_volume, dividend, split_factor from us_equity_daily
        where provider='TIINGO' and symbol in ('SPY','QQQ','IWM','TLT','GLD')
        and trade_date >= '2006-01-01' and trade_date < '2024-01-01'
        order by trade_date,symbol""",
    "btc": """select open_time, close_time, exchange, symbol, instrument,
        interval_minutes, open, high, low, close, volume from btc_spot_1d
        where exchange='BINANCE' and symbol='BTCUSDT' and instrument='SPOT'
        and interval_minutes=1440 and open_time >= '2020-01-01'
        and open_time < '2024-01-01' order by open_time""",
    "eth": """select ts, exchange, symbol, instrument, interval_minutes,
        open, high, low, close, volume from crypto_ohlcv
        where exchange='BINANCE' and symbol='ETHUSDT' and instrument='SPOT'
        and interval_minutes=1440 and ts >= '2021-10-01'
        and ts < '2024-01-01' order by ts""",
}
WAL_SQL = """select name,suspended,writerTxn,sequencerTxn from wal_tables()
    where name in ('us_equity_daily','btc_spot_1d','crypto_ohlcv')"""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_wal(frame: pd.DataFrame) -> None:
    if set(frame.name) != {"us_equity_daily", "btc_spot_1d", "crypto_ohlcv"}:
        raise ValueError("缺少预期 WAL 表状态")
    if frame.suspended.any() or (frame.writerTxn != frame.sequencerTxn).any():
        raise ValueError("WAL 未通过，只读研究不自动修复数据库")


def refresh(config: Path) -> Path:
    reader = QuestDBReader(config)
    before = reader.query(WAL_SQL)
    verify_wal(before)
    frames = {name: reader.query(sql) for name, sql in QUERIES.items()}
    after = reader.query(WAL_SQL)
    verify_wal(after)
    if (
        not before.sort_values("name")
        .reset_index(drop=True)
        .equals(after.sort_values("name").reset_index(drop=True))
    ):
        raise ValueError("读取期间表水位变化；本次快照未发布，请稍后重试")
    # 验收失败不发布 latest 指针，保留原有可复算快照。
    reports = [validate(frame, name)[1] for name, frame in frames.items()]
    now = datetime.now(UTC)
    dest = ROOT / "output" / "snapshots" / now.strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created_utc": now.isoformat(),
        "scope": "development_only",
        "holdout_start": END,
        "wal_before": before.to_dict("records"),
        "wal_after": after.to_dict("records"),
        "files": {},
        "queries": QUERIES,
    }
    for name, frame in frames.items():
        path = dest / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        manifest["files"][name] = {"sha256": digest(path), "rows": len(frame)}
    pd.concat(reports).to_csv(dest / "quality.csv", index=False)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (dest.parent / "latest.txt").write_text(dest.name, encoding="utf-8")
    return dest


def load_snapshot(path: Path | None = None):
    if path is None:
        base = ROOT / "output" / "snapshots"
        pointer = base / "latest.txt"
        if not pointer.exists():
            raise FileNotFoundError(
                "请先按 README 刷新 P01 开发期快照；Notebook 不会自动连接数据库"
            )
        path = base / pointer.read_text().strip()
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["scope"] != "development_only" or manifest["holdout_start"] != END:
        raise ValueError("快照不符合开发期边界")
    frames = {}
    for name in QUERIES:
        file = path / f"{name}.parquet"
        if digest(file) != manifest["files"][name]["sha256"]:
            raise ValueError(f"{name} 快照哈希不一致")
        frame = pd.read_parquet(file)
        if len(frame) != manifest["files"][name]["rows"]:
            raise ValueError(f"{name} 快照行数不一致")
        frames[name] = frame
    return path, frames, manifest


def validate(frame: pd.DataFrame, kind: str):
    """只标准化日期和排序；缺失/重复/价格错误均阻止回测，不前填、不删除。"""
    time_col = {"etf": "trade_date", "btc": "open_time", "eth": "ts"}[kind]
    data = frame.copy()
    dt = pd.to_datetime(data[time_col], utc=True)
    if dt.isna().any() or (dt != dt.dt.normalize()).any():
        raise ValueError(f"{kind}: 日期不是完整 UTC 零点标记")
    data["date"] = dt.dt.tz_localize(None)
    if (data.date >= pd.Timestamp(END)).any():
        raise ValueError("禁止读取留出期行情")
    if data.duplicated(["date", "symbol"]).any():
        raise ValueError(f"{kind}: 重复键")
    symbols = SYMBOLS if kind == "etf" else [{"btc": "BTCUSDT", "eth": "ETHUSDT"}[kind]]
    if set(data.symbol) != set(symbols):
        raise ValueError(f"{kind}: 资产集合不完整")
    if kind == "etf":
        if not (data.provider.eq("TIINGO").all() and data.currency.eq("USD").all()):
            raise ValueError("ETF 供应商或计价币不符合协议")
        expected = xc.get_calendar("XNYS", start="2006-01-01", end="2023-12-31").sessions
    else:
        if not (
            data.exchange.eq("BINANCE").all()
            and data.instrument.eq("SPOT").all()
            and data.interval_minutes.eq(1440).all()
        ):
            raise ValueError("加密市场标识不符合协议")
        start = "2020-01-01" if kind == "btc" else "2021-10-01"
        expected = pd.date_range(start, "2023-12-31")
        if kind == "btc":
            duration = pd.to_datetime(data.close_time, utc=True) - dt
            if not (
                duration.to_numpy(dtype="timedelta64[ns]") == np.timedelta64(86399999, "ms")
            ).all():
                raise ValueError("BTC 日线 close_time 与完整 UTC 日不符")
    prices = ["open", "high", "low", "close"]
    prefixes = ["", "adj_"] if kind == "etf" else [""]
    for prefix in prefixes:
        cols = [prefix + c for c in prices] + [prefix + "volume"]
        values = data[cols].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (data[[prefix + c for c in prices]] <= 0).any().any():
            raise ValueError(f"{kind}: 价格/成交量空值、非有限值或非正价格")
        checks = check_ohlc_invariants(
            pl.from_pandas(data[cols].rename(columns={c: c.removeprefix(prefix) for c in cols}))
        )
        if (checks["valid_pct"] < 100 - 1e-9).any():
            raise ValueError(f"{kind}: OHLC 或负成交量检查失败")
    if kind == "etf":
        actions = data[["dividend", "split_factor"]].to_numpy(float)
        if (
            not np.isfinite(actions).all()
            or (data.dividend < 0).any()
            or (data.split_factor <= 0).any()
        ):
            raise ValueError("公司行动字段不合法")
        factors = data[["adj_" + c for c in prices]].to_numpy() / data[prices].to_numpy()
        if not np.allclose(factors, factors[:, [3]], rtol=1e-6, atol=1e-10):
            raise ValueError("同日复权 OHLC 因子不一致")
    reports = []
    for symbol in symbols:
        part = data[data.symbol == symbol].sort_values("date")
        actual = pd.DatetimeIndex(part.date)
        missing, extra = expected.difference(actual), actual.difference(expected)
        if len(missing) or len(extra):
            raise ValueError(f"{symbol}: 缺 {len(missing)} 个预期日，多 {len(extra)} 个非预期日")
        reports.append(
            {
                "market": kind,
                "symbol": symbol,
                "rows": len(part),
                "start": actual.min().date(),
                "end": actual.max().date(),
                "missing": len(missing),
                "extra": len(extra),
                "zero_volume": int(part.volume.eq(0).sum()),
                "large_moves_gt20pct": int(part.close.pct_change().abs().gt(0.2).sum()),
                "dividends": int(part.dividend.ne(0).sum()) if kind == "etf" else 0,
                "splits": int(part.split_factor.ne(1).sum()) if kind == "etf" else 0,
            }
        )
    return data.sort_values(["date", "symbol"]).reset_index(drop=True), pd.DataFrame(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", required=True)
    args = parser.parse_args()
    config_path = os.environ.get("QUESTDB_CONFIG")
    if not config_path:
        parser.error("先设置 QUESTDB_CONFIG，指向采集项目 config/application.yml")
    print(refresh(Path(config_path)).relative_to(ROOT.parent))
