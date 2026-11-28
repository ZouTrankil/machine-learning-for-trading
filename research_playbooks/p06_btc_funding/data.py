"""BTC 小时线/真实资金费的有界只读快照；缺行情显式报告，不补造。"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from research_playbooks.p01_trend_momentum.data import digest
from research_playbooks.questdb_source import QuestDBReader
from utils.data_quality import check_ohlc_invariants

ROOT = Path(__file__).resolve().parent
TABLES = ["btc_spot_1h", "btc_perp_1h", "btc_mark_1h", "btc_funding"]
WAL = """select name,suspended,writerTxn,sequencerTxn from wal_tables()
where name in ('btc_spot_1h','btc_perp_1h','btc_mark_1h','btc_funding','btc_index_1h')"""


def query_for(table):
    if table not in TABLES:
        raise ValueError("未授权的研究表")
    ts = "funding_time" if table == "btc_funding" else "open_time"
    cols = (
        f"{ts},exchange,symbol,instrument,funding_rate,funding_interval_hours"
        if table == "btc_funding"
        else "open_time,close_time,exchange,symbol,instrument,interval_minutes,open,high,low,close"
        + ("" if table == "btc_mark_1h" else ",volume")
    )
    return f"select {cols} from {table} where exchange='BINANCE' and symbol='BTCUSDT' and {ts} >= '2020-01-01' and {ts} < '2024-01-01' order by {ts}"


def refresh(config):
    reader = QuestDBReader(config)
    before = reader.query(WAL)
    if (
        set(before.name) != set(TABLES + ["btc_index_1h"])
        or before.suspended.any()
        or not before.writerTxn.eq(before.sequencerTxn).all()
    ):
        raise ValueError("WAL 不满足稳定读取条件")
    raw = {t: reader.query(query_for(t)) for t in TABLES}
    after = reader.query(WAL)
    if (
        not before.sort_values("name")
        .reset_index(drop=True)
        .equals(after.sort_values("name").reset_index(drop=True))
    ):
        raise ValueError("读取期间 WAL 发生变化，未发布快照")
    validate(raw)
    path = ROOT / "output" / "snapshots" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path.mkdir(parents=True)
    for name, frame in raw.items():
        frame.to_parquet(path / f"{name}.parquet", index=False)
    manifest = {
        "scope": "development_only",
        "holdout_start": "2024-01-01",
        "created_utc": datetime.now(UTC).isoformat(),
        "queries": {t: query_for(t) for t in TABLES},
        "wal_before": before.to_dict("records"),
        "wal_after": after.to_dict("records"),
        "files": {
            t: {"rows": len(raw[t]), "sha256": digest(path / f"{t}.parquet")} for t in TABLES
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (path.parent / "latest.txt").write_text(path.name)
    return path


def load():
    base = ROOT / "output" / "snapshots"
    path = (
        Path(os.environ["P06_SNAPSHOT"])
        if os.getenv("P06_SNAPSHOT")
        else base / (base / "latest.txt").read_text().strip()
    )
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["scope"] != "development_only" or manifest["holdout_start"] != "2024-01-01":
        raise ValueError("快照边界错误")
    raw = {}
    for t in TABLES:
        file = path / f"{t}.parquet"
        if digest(file) != manifest["files"][t]["sha256"]:
            raise ValueError("快照哈希不一致")
        raw[t] = pd.read_parquet(file)
    clean, quality, gaps = validate(raw)
    return clean, quality, gaps, path, manifest


def validate(raw):
    clean, rows, gaps = {}, [], []
    expected = pd.date_range("2020-01-01", "2023-12-31 23:00", freq="h")
    for table, frame in raw.items():
        d = frame.copy()
        ts = "funding_time" if table == "btc_funding" else "open_time"
        stamp = pd.to_datetime(d[ts], utc=True).dt.tz_localize(None)
        if (
            stamp.isna().any()
            or stamp.duplicated().any()
            or not stamp.is_monotonic_increasing
            or stamp.max() >= pd.Timestamp("2024-01-01")
        ):
            raise ValueError(f"{table}: 时间键/留出边界不合格")
        instrument = "SPOT" if table == "btc_spot_1h" else "USDT_PERPETUAL"
        if not (
            d.exchange.eq("BINANCE") & d.symbol.eq("BTCUSDT") & d.instrument.eq(instrument)
        ).all():
            raise ValueError("市场身份混合")
        d["timestamp"] = stamp
        d = d.set_index("timestamp")
        if table == "btc_funding":
            rate = d.funding_rate.to_numpy(float)
            if not np.isfinite(rate).all() or not d.funding_interval_hours.eq(8).all():
                raise ValueError("本历史窗口的费率/周期改变，需重审协议，不能填零")
            nominal = d.index.floor("h")
            offset = (d.index - nominal).total_seconds()
            if (offset < 0).any() or (offset > 1).any() or nominal.duplicated().any():
                raise ValueError("结算时间偏移无法按当前证据解释")
            # 8 小时仅为这段实际元数据的校验，不是永久固定交易所周期。
            expected_events = pd.date_range("2020-01-01", "2023-12-31 16:00", freq="8h")
            if not expected_events.equals(nominal):
                raise ValueError("资金费事件缺失或多出，不能以零补齐")
            missing = pd.DatetimeIndex([])
            d["nominal_hour"] = nominal
        else:
            if not d.interval_minutes.eq(60).all() or not d.index.equals(d.index.floor("h")):
                raise ValueError("不是整 UTC 小时线")
            duration = pd.to_datetime(d.close_time, utc=True).dt.tz_localize(None) - d.index
            elapsed = duration.to_numpy(dtype="timedelta64[ns]")
            if (elapsed <= np.timedelta64(0, "ms")).any() or (
                elapsed > np.timedelta64(3599999, "ms")
            ).any():
                raise ValueError("小时线结束时间越界")
            d["complete_hour"] = elapsed == np.timedelta64(3599999, "ms")
            d["eligible_price"] = d.complete_hour & (d.volume.gt(0) if "volume" in d else True)
            if table != "btc_spot_1h" and not d.eligible_price.all():
                raise ValueError("永续/标记价格代理存在不可用小时")
            columns = ["open", "high", "low", "close"] + (["volume"] if "volume" in d else [])
            if (
                not np.isfinite(d[columns].to_numpy(float)).all()
                or (d[["open", "high", "low", "close"]] <= 0).any().any()
            ):
                raise ValueError("价格/量不合格")
            checks = check_ohlc_invariants(pl.from_pandas(d[columns]))
            if (checks["valid_pct"] < 100 - 1e-9).any():
                raise ValueError("OHLC 检查失败")
            missing = expected.difference(d.index)
            if len(d.index.difference(expected)):
                raise ValueError("非预期小时")
            if table == "btc_perp_1h" and len(missing):
                raise ValueError("结算价格代理的永续小时线缺失")
            gaps.extend({"table": table, "timestamp": t, "reason": "missing"} for t in missing)
            gaps.extend(
                {"table": table, "timestamp": t, "reason": "shortened_or_zero_volume"}
                for t in d.index[~d.eligible_price]
            )
        clean[table] = d
        rows.append(
            {
                "table": table,
                "rows": len(d),
                "start": d.index.min(),
                "end": d.index.max(),
                "missing_hours": len(missing),
                "duplicate": 0,
                "price_fill": 0,
                "shortened_bars": int((~d.complete_hour).sum()) if "complete_hour" in d else 0,
                "zero_volume": int(d.volume.eq(0).sum()) if "volume" in d else 0,
            }
        )
    return clean, pd.DataFrame(rows), pd.DataFrame(gaps, columns=["table", "timestamp", "reason"])


if __name__ == "__main__":
    value = os.getenv("QUESTDB_CONFIG")
    if not value:
        raise SystemExit("请设置 QUESTDB_CONFIG 后运行该模块，读取开发期快照")
    print(refresh(Path(value)).relative_to(ROOT.parent))
