import numpy as np
import pandas as pd
import pytest

from research_playbooks.execution import INITIAL_CASH, schedule, simulate
from research_playbooks.p01_trend_momentum.strategy import baseline
from research_playbooks.p04_portfolio_diversification.strategy import allocations, hrp_portfolio
from research_playbooks.p05_reversal_trend_filter.strategy import rsi, targets


def panel(periods=330):
    index = pd.bdate_range("2006-01-03", periods=periods)
    rng = np.random.default_rng(31)
    px = pd.DataFrame(
        100 * np.exp(rng.normal(0.0003, 0.01, (periods, 5)).cumsum(axis=0)),
        index=index,
        columns=["SPY", "QQQ", "IWM", "TLT", "GLD"],
    )
    op = px * (1 + rng.normal(0, 0.002, px.shape))
    return px, op


@pytest.mark.parametrize("fee", [0, 10, 20])
def test_execution_parity_with_chapter16(fee):
    px, op = panel()
    w = pd.DataFrame(0.2, index=px.index, columns=px.columns)
    w.iloc[-1] = 0
    r = simulate(px, op, w, start=px.index[0], cost_bp=fee)
    p = baseline.Panel(px, op, pd.Series(0.0, index=px.index))
    old = baseline.simulate(p, w, fees=fee / 10000, rebalance_dates=schedule(px.index, "monthly"))
    np.testing.assert_allclose(r.account.equity, old.equity, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(r.account.turnover_dollars, old.trades_dollar, atol=1e-7)


def test_threshold_skips_small_drift_but_terminal_sells():
    px = pd.DataFrame(
        {"X": [100.0, 101.0, 102.0, 103.0]}, index=pd.date_range("2020-01-01", periods=4)
    )
    target = pd.DataFrame(0.5, index=px.index, columns=px.columns)
    r = simulate(px, px, target, start=px.index[0], cadence="daily", threshold=0.05, cost_bp=0)
    assert len(r.trades) == 2
    assert len(r.decisions[~r.decisions.executed]) == 2
    assert r.account.equity.iloc[-1] == pytest.approx(INITIAL_CASH * 0.5 + 500 * 103)
    assert r.weights.iloc[-1].sum() == 0


def test_threshold_portfolio_all_or_none():
    px = pd.DataFrame(
        {"A": [100.0, 100.0, 100.0], "B": [100.0, 100.0, 100.0]},
        index=pd.date_range("2020-01-01", periods=3),
    )
    target = pd.DataFrame(
        [[0.5, 0.5], [0.57, 0.43], [0.57, 0.43]], index=px.index, columns=px.columns
    )
    r = simulate(px, px, target, start=px.index[0], cadence="daily", threshold=0.05, cost_bp=0)
    assert len(r.trades[r.trades.date == px.index[1]]) == 2


def test_hrp_weights_sum_and_permutation_equivariance():
    px, _ = panel()
    returns = px.pct_change().dropna()
    w = hrp_portfolio(returns)
    perm = [4, 2, 0, 3, 1]
    other = hrp_portfolio(returns.iloc[:, perm])
    back = np.empty(5)
    back[perm] = other
    np.testing.assert_allclose(w, back, rtol=1e-10)
    assert (w > 0).all() and w.sum() == pytest.approx(1)


def test_hrp_cannot_read_same_day_or_future():
    px, _ = panel(600)
    a, _, _ = allocations(px)
    day = pd.Timestamp("2007-05-01")
    changed = px.copy()
    changed.loc[day:, "SPY"] *= 4
    b, _, _ = allocations(changed)
    for name in a:
        pd.testing.assert_frame_equal(a[name].loc[:day], b[name].loc[:day])


def test_rsi_limits_and_warmup():
    up = pd.Series(np.arange(40, dtype=float))
    down = -up
    flat = up * 0
    assert rsi(up).iloc[:14].isna().all()
    assert rsi(up).iloc[-1] == 100 and rsi(down).iloc[-1] == 0 and rsi(flat).iloc[-1] == 50


def test_rsi_targets_are_causal_and_binary():
    index = pd.date_range("2020-01-01", periods=800)
    rng = np.random.default_rng(9)
    px = pd.DataFrame({"BTCUSDT": 100 * np.exp(rng.normal(0, 0.03, 800).cumsum())}, index=index)
    a, _ = targets(px, "2021-01-01")
    changed = px.copy()
    changed.iloc[600:] *= 4
    b, _ = targets(changed, "2021-01-01")
    for name in a:
        pd.testing.assert_frame_equal(a[name].iloc[:601], b[name].iloc[:601])
        assert np.isin(a[name].to_numpy(), [0, 1]).all()
