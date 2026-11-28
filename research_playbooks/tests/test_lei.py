import numpy as np
import pandas as pd
import pytest

from research_playbooks.execution import simulate
from research_playbooks.p07_lei_strategies.data import parse_chart
from research_playbooks.p07_lei_strategies.strategy import (
    NEW,
    OLD,
    lrs_targets,
    simulate_hi5,
)


def flat(start="2020-01-01", periods=300):
    idx = pd.bdate_range(start, periods=periods)
    columns = list(dict.fromkeys(OLD + NEW + ["SPY", "QQQ", "QQQI"]))
    return pd.DataFrame(100.0, index=idx, columns=columns)


def test_lrs_uses_underlying_and_previous_close():
    idx = pd.bdate_range("2010-01-01", periods=250)
    ndx = pd.Series(np.arange(250) + 100.0, index=idx)
    a, _ = lrs_targets(ndx, idx[200:], "TQQQ")
    ndx.iloc[220:] = 1.0
    b, _ = lrs_targets(ndx, idx[200:], "TQQQ")
    pd.testing.assert_frame_equal(a.iloc[:21], b.iloc[:21])
    assert a.iloc[21, 0] == 1 and b.iloc[21, 0] == 0
    with pytest.raises(ValueError, match="预热"):
        lrs_targets(ndx, idx[199:], "TQQQ")


def test_contributions_do_not_create_returns():
    px = flat()
    r = simulate_hi5(px, px, start=px.index[0], basket="old", cost_bp=0)
    assert r.metrics["paid_in"] > 100000
    assert r.metrics["investment_profit"] == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(r.account.unit_nav, 1, atol=1e-12)
    assert r.metrics["xirr"] == pytest.approx(0, abs=1e-10)


def test_subscription_at_open_preserves_overnight_return():
    idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04"])
    px = pd.DataFrame({"SPY": [100.0, 100, 200, 200]}, index=idx)
    r = simulate_hi5(px, px, start=idx[0], basket="SPY", cost_bp=0)
    assert r.account.unit_nav.iloc[-1] == pytest.approx(2)
    assert r.account.equity.iloc[-1] == pytest.approx(201000)


def test_costs_and_terminal_cash():
    px = flat(periods=40)
    r = simulate_hi5(px, px, start=px.index[0], basket="old", monthly=0, cost_bp=10)
    assert r.account.equity.iloc[-1] == pytest.approx(100000 / 1.001 * 0.999)
    assert r.metrics["investment_profit"] == pytest.approx(-r.metrics["cost_dollars"])
    assert r.weights.iloc[-1].sum() == 0


def test_annual_rebalance_and_cash_matching():
    px = flat()
    px["IWY"] = np.linspace(100, 170, len(px))
    r = simulate_hi5(px, px, start=px.index[0], basket="old", cost_bp=0)
    days = r.decisions.loc[r.decisions.annual_rebalance, "date"]
    np.testing.assert_allclose(r.weights.loc[days, OLD], 0.2, atol=1e-12)
    matched = simulate_hi5(
        px, px, start=px.index[0], basket="SPY", cost_bp=0, external_flows=r.account.external_flow
    )
    pd.testing.assert_series_equal(r.account.external_flow, matched.account.external_flow)


def test_splice_never_holds_qqqi_before_listing():
    px = flat("2024-01-02", 60)
    px.loc[px.index < "2024-01-30", "QQQI"] = np.nan
    r = simulate_hi5(px, px, start=px.index[0], basket="new_splice", cost_bp=10)
    assert r.weights.loc[:"2024-01-29", "QQQI"].eq(0).all()
    switch = r.trades[r.trades.reason.eq("slot_switch")]
    assert set(switch.symbol) == {"QQQ", "QQQI"}
    assert switch.date.eq(pd.Timestamp("2024-01-30")).all()
    assert r.weights.loc["2024-01-30", "QQQ"] == pytest.approx(0)


def test_missing_active_price_and_bad_flows_rejected():
    px = flat(periods=40)
    broken = px.copy()
    broken.iloc[10, broken.columns.get_loc("RSP")] = np.nan
    with pytest.raises(ValueError, match="价格缺失"):
        simulate_hi5(broken, px, start=px.index[0], basket="old")
    with pytest.raises(ValueError, match="匹配入金"):
        simulate_hi5(px, px, start=px.index[0], basket="old", external_flows=pd.Series([1.0]))


def test_dip_rule_next_day_and_max_two_per_signal_month():
    px = flat("2019-12-01", 90)
    rsp = pd.Series(100.0, index=px.index)
    rsp.loc["2020-01-09":] = 98.0
    rsp.loc["2020-01-10":] = 94.0
    r = simulate_hi5(px, px, start="2020-01-01", basket="old", dip_rule=True, raw_rsp=rsp)
    flows = r.account.external_flow[r.account.external_flow.gt(0)]
    assert flows.index[:2].tolist() == list(pd.to_datetime(["2020-01-10", "2020-01-13"]))
    assert len(flows.loc["2020-01"]) == 2


def test_prior_playbooks_keep_default_time_boundary():
    px = flat("2024-01-02", 5)[["SPY"]]
    target = px * 0 + 1
    with pytest.raises(ValueError, match="时间边界"):
        simulate(px, px, target, start=px.index[0])
    r = simulate(px, px, target, start=px.index[0], end_exclusive="2026-10-31")
    assert len(r.account) == 5


def test_yahoo_split_adjusted_prices_are_not_split_twice():
    timestamp = int(pd.Timestamp("2020-01-02 14:30", tz="UTC").timestamp())
    source = {
        "meta": {"symbol": "TQQQ", "currency": "USD", "instrumentType": "ETF"},
        "timestamp": [timestamp],
        "indicators": {
            "quote": [
                {"open": [50.0], "high": [52.0], "low": [49.0], "close": [51.0], "volume": [1000]}
            ],
            "adjclose": [{"adjclose": [25.5]}],
        },
        "events": {"splits": {"event": {"date": timestamp, "numerator": 2, "denominator": 1}}},
    }
    parsed = parse_chart(source, "TQQQ").iloc[0]
    assert parsed.date == pd.Timestamp("2020-01-02")
    assert parsed.open == 50 and parsed.adj_open == 25 and parsed.split_factor == 2
    with pytest.raises(ValueError, match="身份"):
        parse_chart(source, "QQQ")


def test_future_changes_cannot_change_earlier_cashflows_or_holdings():
    px = flat("2019-12-01", 100)
    rsp = pd.Series(100.0, index=px.index)
    a = simulate_hi5(px, px, start="2020-01-01", basket="old", dip_rule=True, raw_rsp=rsp)
    changed, changed_rsp = px.copy(), rsp.copy()
    changed.iloc[70:] *= 2
    changed_rsp.iloc[70:] *= 0.5
    b = simulate_hi5(
        changed, changed, start="2020-01-01", basket="old", dip_rule=True, raw_rsp=changed_rsp
    )
    pd.testing.assert_frame_equal(a.account.loc[: px.index[69]], b.account.loc[: px.index[69]])
    pd.testing.assert_frame_equal(a.weights.loc[: px.index[69]], b.weights.loc[: px.index[69]])
