"""P01 固定规则；成交与指标复用第 16 章，不引入其宏观和前填逻辑。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_path = Path(__file__).resolve().parents[2] / "16_strategy_simulation" / "_etf_baseline.py"
_spec = importlib.util.spec_from_file_location("p01_chapter16_baseline", _path)
baseline = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = baseline
_spec.loader.exec_module(baseline)

PROTOCOL = {
    "version": "p01-v1-development",
    "initial_cash": 100_000,
    "momentum_days": 126,
    "sma_days": 200,
    "top_n": 2,
    "etf_start": "2007-01-03",
    "btc_start": "2021-01-01",
    "extension_start": "2022-06-01",
    "end_exclusive": "2024-01-01",
    "etf_cost_bp": 10,
    "crypto_cost_bp": 15,
    "cost_multipliers": [0, 1, 2],
    "cash_yield": 0,
    "terminal": "last_development_day_open_liquidation",
    "primary_goal": "lower_max_drawdown_with_cagr_loss_at_most_2pp",
    "secondary_goal": "higher_sharpe_zero_risk_free",
    "holdout": "sealed_until_all_six_protocols_frozen",
}


def features(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "momentum": prices.pct_change(PROTOCOL["momentum_days"], fill_method=None),
        "risk_adjusted": baseline.momentum_score(prices, PROTOCOL["momentum_days"]),
        "sma": prices.rolling(PROTOCOL["sma_days"]).mean(),
    }


def executable_weights(prices: pd.DataFrame, rule: str):
    """当日开盘目标只读前日收盘；ETF 仅月初、BTC 仅资格变化时成交。"""
    values = features(prices)
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    if rule == "equal":
        weights[:] = 1 / prices.shape[1]
    elif rule == "spy":
        weights["SPY"] = 1.0
    elif rule == "hold":
        weights[:] = 1.0
    elif rule == "sma":
        weights = (prices > values["sma"]).astype(float)
    elif rule in {"momentum", "risk_adjusted", "filtered"}:
        score = values["risk_adjusted" if rule == "risk_adjusted" else "momentum"]
        # 平分时按固定列顺序决定，保证恰好两只且不依赖未来。
        weights = score.rank(axis=1, method="first", ascending=False).le(2).astype(float) / 2
        if rule == "filtered":
            weights *= (prices > values["sma"]).astype(float)
    else:
        raise ValueError(f"未知规则 {rule}")
    return weights.shift(1).fillna(0.0)


def run(prices, opens, rule, start, cost_bp):
    if not prices.index.equals(opens.index) or not prices.columns.equals(opens.columns):
        raise ValueError("开收盘坐标必须相同")
    if prices.isna().any().any() or opens.isna().any().any():
        raise ValueError("不允许通过模拟器前填价格")
    if prices.index.max() >= pd.Timestamp(PROTOCOL["end_exclusive"]):
        raise ValueError("P01 当前入口不运行留出期")
    weights = executable_weights(prices, rule)
    scored = prices.index[prices.index >= pd.Timestamp(start)]
    if len(scored) < 2 or prices.index.get_loc(scored[0]) < PROTOCOL["sma_days"]:
        raise ValueError("评分期过短或没有 200 个前置预热日")
    closes, opens, weights = prices.loc[scored], opens.loc[scored], weights.loc[scored].copy()
    if rule in {"spy", "hold"}:
        schedule = scored[[0, -1]]
    elif rule == "sma":
        changed = weights.ne(weights.shift(1)).any(axis=1)
        schedule = scored[changed].union(scored[[-1]])
    else:
        # 第一日开仓是预先规定的初始建仓；其余在新月份的首个交易日执行。
        schedule = scored[np.r_[True, scored[1:].to_period("M") != scored[:-1].to_period("M")]]
        schedule = schedule.union(scored[[-1]])
    weights.loc[scored[-1]] = 0.0
    panel = baseline.Panel(closes, opens, pd.Series(0.0, index=scored))
    result = baseline.simulate(
        panel,
        weights,
        initial_cash=PROTOCOL["initial_cash"],
        fees=cost_bp / 10000,
        rebalance_dates=schedule,
    )
    # 从模拟器持仓价值还原合成份额，逐日独立核对成交金额、现金与收盘权益。
    units = result.holdings_value / closes
    changes = units.diff()
    changes.iloc[0] = units.iloc[0]
    changes = changes.where(changes.abs() > 1e-9, 0.0)
    signed_notional = changes * opens
    costs = signed_notional.abs() * cost_bp / 10000
    cash = PROTOCOL["initial_cash"] - (signed_notional.sum(axis=1) + costs.sum(axis=1)).cumsum()
    np.testing.assert_allclose(signed_notional.abs().sum(axis=1), result.trades_dollar, atol=1e-6)
    np.testing.assert_allclose(cash + result.holdings_value.sum(axis=1), result.equity, atol=1e-6)
    if cash.min() < -1e-6 or units.iloc[-1].abs().max() > 1e-7:
        raise AssertionError("现金透支或期末清仓失败")
    rows = []
    for day in schedule:
        for symbol in prices.columns:
            if changes.loc[day, symbol] == 0:
                continue
            rows.append(
                {
                    "date": day,
                    "signal_date": prices.index[prices.index.get_loc(day) - 1],
                    "terminal": day == scored[-1],
                    "symbol": symbol,
                    "synthetic_units_delta": changes.loc[day, symbol],
                    "open_price": opens.loc[day, symbol],
                    "signed_notional": signed_notional.loc[day, symbol],
                    "cost": costs.loc[day, symbol],
                    "cash_after_day": cash.loc[day],
                    "equity_close": result.equity.loc[day],
                }
            )
    trades = pd.DataFrame(rows)
    actual_weights = result.holdings_value.div(result.equity, axis=0)
    return result, trades, actual_weights, cash


def summarize(result, trades, actual_weights, annualization):
    metrics = baseline.metrics(result, periods_per_year=annualization)
    metrics.update(
        {
            "annual_turnover_two_sided": baseline.annualized_turnover(result, annualization),
            "trade_legs": len(trades),
            "cost_dollars": float(trades.cost.sum()) if len(trades) else 0,
            "mean_exposure": float(actual_weights.sum(axis=1).mean()),
            "mean_cash": float(1 - actual_weights.sum(axis=1).mean()),
        }
    )
    return metrics
