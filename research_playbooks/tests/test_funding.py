from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from research_playbooks.p06_btc_funding.data import validate
from research_playbooks.p06_btc_funding.strategy import (
    FundingSettlementLedger,
    carry,
    funding_signal,
)


def test_signed_funding_and_millisecond_idempotence():
    time = datetime(2021, 1, 1, 8, 0, 0, 2000, tzinfo=UTC)
    ledger = FundingSettlementLedger(
        pl.DataFrame({"timestamp": [time], "symbol": ["BTCUSDT"], "funding_rate": [0.0001]})
    )
    broker = SimpleNamespace(
        cash=100.0, positions={"BTCUSDT": SimpleNamespace(quantity=-2.0, multiplier=1.0)}
    )
    broker.get_mark_price = lambda symbol, quantity=None: 30_000.0
    assert ledger.settle(time.replace(microsecond=0), broker) == 0
    assert ledger.settle(time, broker) == pytest.approx(6)
    assert ledger.settle(time, broker) == 0
    assert broker.cash == pytest.approx(106)
    assert ledger.metrics()["funding_settlements"] == 1


def test_funding_visibility_requires_one_hour_buffer():
    rates = pd.DataFrame(
        {"funding_rate": [0.0001, 0.003, -0.002]},
        index=pd.to_datetime(
            ["2020-12-31 16:00:00.002", "2021-01-01 00:00:00.002", "2021-01-01 16:00:00.002"]
        ),
    )
    prices = pd.DataFrame(
        {"BTCUSDT": [30000.0, 31000.0]}, index=pd.date_range("2021-01-01", periods=2)
    )
    _, known = funding_signal(prices, rates)
    assert known.known_funding.iloc[0] == 0.0001
    assert known.known_funding.iloc[1] == -0.002
    assert (known.observed_at <= known.index - pd.Timedelta(hours=1)).all()


@pytest.fixture(scope="module")
def constant_carry_inputs():
    idx = pd.date_range("2021-01-01", "2023-12-31 23:00", freq="h")
    spot = pd.DataFrame(
        {"open": 100.0, "close": 100.0, "high": 100.0, "low": 100.0, "eligible_price": True},
        index=idx,
    )
    funding_idx = pd.date_range("2021-01-01", "2023-12-31 16:00", freq="8h") + pd.Timedelta(
        milliseconds=2
    )
    rates = pd.DataFrame({"funding_rate": 0.0001}, index=funding_idx)
    return {
        "btc_spot_1h": spot,
        "btc_perp_1h": spot.copy(),
        "btc_mark_1h": spot.copy(),
        "btc_funding": rates,
    }


def test_two_leg_capital_and_fee_identity(constant_carry_inputs):
    r, h, e, coverage = carry(constant_carry_inputs)
    expected_funding = 400 * 100 * 0.0001 * 3284
    expected_cost = 2 * 400 * 100 * (0.0015 + 0.0009)
    assert r.metrics["funding_pnl"] == pytest.approx(expected_funding)
    assert r.metrics["cost_dollars"] == pytest.approx(expected_cost)
    assert r.account.equity.iloc[-1] == pytest.approx(100000 + expected_funding - expected_cost)
    assert r.account.cash.iloc[-1] == r.account.equity.iloc[-1]
    assert r.weights.iloc[-1].abs().sum() == 0
    assert coverage["funding_settlements"] == 3284


def test_missing_daily_valuation_cannot_be_silently_dropped(constant_carry_inputs):
    changed = {k: v.copy() for k, v in constant_carry_inputs.items()}
    changed["btc_spot_1h"] = changed["btc_spot_1h"].drop(pd.Timestamp("2021-02-01 23:00"))
    with pytest.raises(ValueError, match="日终估值"):
        carry(changed)


def test_shortened_source_bar_is_preserved_but_not_tradeable():
    idx = pd.date_range("2020-01-01", "2023-12-31 23:00", freq="h", tz="UTC")
    raw = pd.DataFrame(
        {
            "open_time": idx,
            "close_time": idx + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1),
            "exchange": "BINANCE",
            "symbol": "BTCUSDT",
            "instrument": "SPOT",
            "interval_minutes": 60,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1.0,
        }
    )
    raw.loc[100, "close_time"] = idx[100] + pd.Timedelta(minutes=30)
    clean, quality, gaps = validate({"btc_spot_1h": raw})
    assert len(clean["btc_spot_1h"]) == len(raw)
    assert not clean["btc_spot_1h"].eligible_price.iloc[100]
    assert quality.shortened_bars.iloc[0] == 1
    assert len(gaps) == 1


def test_missing_funding_event_is_not_zero_filled():
    idx = pd.date_range("2020-01-01", "2023-12-31 16:00", freq="8h", tz="UTC")
    raw = pd.DataFrame(
        {
            "funding_time": idx,
            "exchange": "BINANCE",
            "symbol": "BTCUSDT",
            "instrument": "USDT_PERPETUAL",
            "funding_rate": 0.0001,
            "funding_interval_hours": 8,
        }
    ).drop(100)
    with pytest.raises(ValueError, match="资金费事件缺失"):
        validate({"btc_funding": raw})
