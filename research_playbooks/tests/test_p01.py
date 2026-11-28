"""针对时间可见性、成本账本、输入污染的定向测试；夹具不是实库验收。"""

import json

import numpy as np
import pandas as pd
import pytest

from research_playbooks.p01_trend_momentum.data import (
    QUERIES,
    SYMBOLS,
    digest,
    load_snapshot,
    validate,
)
from research_playbooks.p01_trend_momentum.strategy import executable_weights, run
from research_playbooks.questdb_source import QuestDBReader


@pytest.mark.parametrize("rule", ["momentum", "risk_adjusted", "filtered", "sma"])
def test_future_closes_cannot_change_current_open_target(rule):
    index = pd.date_range("2020-01-01", periods=400)
    rng = np.random.default_rng(27)
    prices = pd.DataFrame(
        100 * np.exp(rng.normal(0, 0.02, (400, 5)).cumsum(axis=0)), index=index, columns=SYMBOLS
    )
    changed = prices.copy()
    changed.iloc[300:, 0] *= 10
    expected = executable_weights(prices, rule)
    actual = executable_weights(changed, rule)
    pd.testing.assert_frame_equal(expected.iloc[:301], actual.iloc[:301])


def test_next_open_and_terminal_costs_match_manual_cash_ledger():
    index = pd.date_range("2020-01-01", periods=203)
    prices = pd.DataFrame({"BTCUSDT": 100.0}, index=index)
    opens = prices.copy()
    opens.iloc[200, 0] = 110
    opens.iloc[-1, 0] = 120
    result, trades, weights, cash = run(prices, opens, "hold", index[200], 10)
    units = 100_000 / (110 * 1.001)
    assert result.equity.iloc[0] == pytest.approx(units * 100)
    assert result.equity.iloc[-1] == pytest.approx(units * 120 * 0.999)
    assert result.returns.iloc[0] == pytest.approx(units * 100 / 100_000 - 1)
    assert len(trades) == 2
    assert (trades.signal_date < trades.date).all()
    assert weights.iloc[-1].sum() == 0
    assert cash.min() >= -1e-6


def test_etf_trades_only_month_start_except_initial_and_terminal():
    index = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(21)
    prices = pd.DataFrame(
        100 * np.exp(rng.normal(0, 0.01, (300, 5)).cumsum(axis=0)), index=index, columns=SYMBOLS
    )
    _, trades, _, _ = run(prices, prices, "momentum", index[210], 10)
    for row in trades.itertuples():
        if row.date not in [index[210], index[-1]]:
            assert row.date.month != row.signal_date.month


def btc_fixture():
    index = pd.date_range("2020-01-01", "2023-12-31", tz="UTC")
    return pd.DataFrame(
        {
            "open_time": index,
            "close_time": index + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1),
            "exchange": "BINANCE",
            "symbol": "BTCUSDT",
            "instrument": "SPOT",
            "interval_minutes": 1440,
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 1.0,
        }
    )


@pytest.mark.parametrize(
    "failure", ["missing", "duplicate", "holdout", "ohlc", "nan", "wrong_market"]
)
def test_bad_source_is_blocked_not_filled(failure):
    frame = btc_fixture()
    if failure == "missing":
        frame = frame.drop(500)
    elif failure == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]])
    elif failure == "holdout":
        frame.loc[0, "open_time"] = pd.Timestamp("2024-01-01", tz="UTC")
    elif failure == "ohlc":
        frame.loc[0, "high"] = 98
    elif failure == "nan":
        frame.loc[0, "open"] = np.nan
    else:
        frame.loc[0, "instrument"] = "USDT_PERPETUAL"
    with pytest.raises(ValueError):
        validate(frame, "btc")


def test_complete_fixture_is_not_mistaken_for_missing_data():
    clean, quality = validate(btc_fixture(), "btc")
    assert len(clean) == 1461
    assert quality.missing.sum() == 0


def test_tampered_snapshot_is_rejected(tmp_path):
    manifest = {"scope": "development_only", "holdout_start": "2024-01-01", "files": {}}
    for name in QUERIES:
        path = tmp_path / f"{name}.parquet"
        pd.DataFrame({"a": [1]}).to_parquet(path)
        manifest["files"][name] = {"sha256": digest(path), "rows": 1}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "etf.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="哈希"):
        load_snapshot(tmp_path)


def test_sql_mutations_are_rejected_before_network():
    reader = QuestDBReader.__new__(QuestDBReader)
    for sql in ["insert into t values (1)", "drop table t", "select 1; drop table t"]:
        with pytest.raises(ValueError, match="SELECT"):
            reader.query(sql)


def test_holdout_cannot_be_run_by_changing_only_input():
    index = pd.date_range("2023-01-01", "2024-01-01")
    prices = pd.DataFrame({"BTCUSDT": 100.0}, index=index)
    with pytest.raises(ValueError, match="留出"):
        run(prices, prices, "hold", "2023-10-01", 15)
