"""费率可见性、事件研究与固定双腿账本；精确交易所清算不在本模型内。"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl

from research_playbooks.execution import Result
from research_playbooks.p01_trend_momentum.strategy import baseline, executable_weights

PROTOCOL = {
    "version": "p06-v1",
    "a_start": "2021-01-01",
    "end_exclusive": "2024-01-01",
    "funding_crowded_threshold": 0.0001,
    "information_latency_hours": 1,
    "event_horizon_hours": 8,
    "b_entry": "2021-01-01 01:00",
    "b_exit": "2023-12-31 23:00",
    "initial_cash": 100000,
    "spot_budget_fraction": 0.4,
    "initial_margin_fraction": 0.4,
    "reserve_fraction": 0.2,
    "btc_step_assumption": 0.001,
    "minimum_notional_assumption": 10,
    "spot_cost_bp": 15,
    "perp_cost_bp": 9,
    "maintenance_fraction_assumption": 0.01,
    "cost_multipliers": [0, 1, 2],
    "funding_price": "perp hour-open proxy; mixed mark sensitivity",
    "cash_yield": 0,
    "claim": "approximate funding carry, no exact margin/liquidation claim",
    "holdout": "sealed",
}
SOURCE = "case_studies/crypto_perps_funding/funding_backtest.py"
path = Path(__file__).resolve().parents[2] / SOURCE
spec = importlib.util.spec_from_file_location("p06_existing_funding_ledger", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
FundingSettlementLedger = module.FundingSettlementLedger


def funding_signal(prices, funding):
    cutoff = prices.index - pd.Timedelta(hours=1)
    positions = funding.index.searchsorted(cutoff, side="right") - 1
    if (positions < 0).any():
        # 预热起点前没有费率时保持不可用，不伪造零；评分期必须已有历史事件。
        valid = positions >= 0
    else:
        valid = np.ones(len(positions), dtype=bool)
    known = pd.Series(np.nan, index=prices.index, name="known_funding")
    known.iloc[np.flatnonzero(valid)] = funding.funding_rate.iloc[positions[valid]].to_numpy()
    observed = pd.Series(pd.NaT, index=prices.index, name="observed_at")
    observed.iloc[np.flatnonzero(valid)] = funding.index[positions[valid]]
    if known.loc[PROTOCOL["a_start"] :].isna().any():
        raise ValueError("评分期缺已知资金费")
    trend = executable_weights(prices, "sma")
    overlay = trend.mul(known.le(0.0001).astype(float), axis=0)
    return {
        "现货持有": executable_weights(prices, "hold"),
        "现货趋势": trend,
        "趋势加已结算费率过滤": overlay,
    }, pd.concat([known, observed], axis=1)


def event_study(clean):
    funding = clean["btc_funding"].loc["2021":"2023"]
    entry = funding.index.floor("h") + pd.Timedelta(hours=1)
    exit_ = entry + pd.Timedelta(hours=8)
    spot = clean["btc_spot_1h"].open.where(clean["btc_spot_1h"].eligible_price)
    x = pd.DataFrame(
        {
            "event_time": funding.index,
            "funding_rate": funding.funding_rate.to_numpy(),
            "entry": entry,
            "exit": exit_,
            "entry_price": spot.reindex(entry).to_numpy(),
            "exit_price": spot.reindex(exit_).to_numpy(),
        }
    )
    x["valid"] = (
        x.entry_price.notna() & x.exit_price.notna() & (x.exit < pd.Timestamp("2024-01-01"))
    )
    # 按质量而非收益筛选：九个端点/中间小时都必须有可用价格。
    for offset in range(1, 8):
        x["valid"] &= spot.reindex(entry + pd.Timedelta(hours=offset)).notna().to_numpy()
    x["future_8h_return"] = x.exit_price / x.entry_price - 1
    x["bucket"] = np.select(
        [x.funding_rate <= 0, x.funding_rate <= 0.0001], ["非正费率", "0至1bp"], default="高于1bp"
    )
    x["year"] = x.event_time.dt.year
    valid = x[x.valid]
    if (valid.entry.to_numpy()[1:] < valid.exit.to_numpy()[:-1]).any():
        raise AssertionError("事件标签窗口重叠")
    return x


def carry(clean, *, cost_multiplier=1, include_funding=True, use_available_mark=False):
    entry, exit_ = pd.Timestamp(PROTOCOL["b_entry"]), pd.Timestamp(PROTOCOL["b_exit"])
    spot, perp, mark = [clean[t] for t in ["btc_spot_1h", "btc_perp_1h", "btc_mark_1h"]]
    s0, p0 = float(spot.loc[entry, "open"]), float(perp.loc[entry, "open"])
    q = np.floor(40000 / s0 / 0.001) * 0.001
    if min(q * s0, q * p0) < 10:
        raise ValueError("假定最小名义金额不满足")
    times = pd.date_range(entry, exit_, freq="h")
    rates = clean["btc_funding"]
    rates = rates[(rates.index > entry) & (rates.index < exit_)]
    ledger = FundingSettlementLedger(
        pl.from_pandas(
            pd.DataFrame(
                {
                    "timestamp": pd.DatetimeIndex(rates.index).tz_localize("UTC"),
                    "symbol": ["BTCUSDT"] * len(rates),
                    "funding_rate": rates.funding_rate.to_numpy(),
                }
            )
        )
    )
    broker = SimpleNamespace(
        cash=0.0, positions={"BTCUSDT": SimpleNamespace(quantity=-q, multiplier=1.0)}, mark=0.0
    )
    broker.get_mark_price = lambda symbol, quantity=None: broker.mark
    settlements = []
    for time, row in rates.iterrows():
        hour = time.floor("h")
        source = "perp_open_proxy"
        price = float(perp.loc[hour, "open"])
        if use_available_mark and hour in mark.index:
            price = float(mark.loc[hour, "open"])
            source = "mark_hour_open_proxy"
        broker.mark = price
        received = ledger.settle(time.tz_localize("UTC").to_pydatetime(), broker)
        np.testing.assert_allclose(received, q * price * row.funding_rate, atol=1e-9)
        settlements.append(
            {
                "event_time": time,
                "hour": hour,
                "rate": row.funding_rate,
                "short_qty": -q,
                "settlement_price_proxy": price,
                "price_source": source,
                "actual_cashflow": received,
                "included_cashflow": received if include_funding else 0.0,
            }
        )
    coverage = ledger.metrics()
    events = pd.DataFrame(settlements)
    flows = events.groupby("hour").included_cashflow.sum().reindex(times, fill_value=0)
    cumulative = flows.cumsum()
    sc = spot.close.where(spot.eligible_price).reindex(times).copy()
    pc = perp.close.reindex(times).copy()
    sc.iloc[-1] = spot.loc[exit_, "open"]
    pc.iloc[-1] = perp.loc[exit_, "open"]
    sf, pf = 0.0015 * cost_multiplier, 0.0009 * cost_multiplier
    entry_cost = q * s0 * sf + q * p0 * pf
    fees = pd.Series(0.0, index=times)
    fees.iloc[0] = entry_cost
    fees.iloc[-1] = q * sc.iloc[-1] * sf + q * pc.iloc[-1] * pf
    spot_pnl = q * (sc - s0)
    perp_pnl = -q * (pc - p0)
    equity = 100000 + spot_pnl + perp_pnl + cumulative - fees.cumsum()
    collateral = 100000 - q * s0 + perp_pnl + cumulative - fees.cumsum()
    # 只作保守的单小时最高价压力诊断，不替代交易所历史维持保证金/清算引擎。
    prior_funding = cumulative - flows
    stress = 100000 - q * s0 - q * (perp.high.reindex(times) - p0) + prior_funding - fees.cumsum()
    headroom = stress - 0.01 * q * perp.high.reindex(times)
    # 最后一个时间点已在开盘退出，该小时之后的最高价不属于持仓压力窗口。
    headroom.iloc[-1] = np.nan
    hourly = pd.DataFrame(
        {
            "equity": equity,
            "spot_pnl": spot_pnl,
            "perp_pnl": perp_pnl,
            "funding_pnl": cumulative,
            "cost_cumulative": fees.cumsum(),
            "spot_value": q * sc,
            "perp_unrealized": perp_pnl,
            "liquid_collateral_including_reserve": collateral,
            "stress_margin_headroom": headroom,
            "delta_units": 0.0,
            "dollar_residual": q * (sc - pc),
            "spot_price_missing": sc.isna(),
        }
    )
    hourly.loc[exit_, ["spot_value", "delta_units", "dollar_residual"]] = 0
    hourly.loc[exit_, "perp_unrealized"] = 0
    hourly.loc[exit_, "liquid_collateral_including_reserve"] = equity.iloc[-1]
    hourly.loc[exit_, "stress_margin_headroom"] = np.nan
    # 现货缺失小时保留 NaN；每个 UTC 日末实际有两腿价格才计算日收益。
    daily = hourly[hourly.index.hour == 23].copy()
    expected = pd.date_range(entry.normalize(), exit_.normalize())
    daily.index = daily.index.normalize()
    if not daily.index.equals(expected) or daily.equity.isna().any():
        raise ValueError("日终估值缺失，不能跳过未知损益")
    account = pd.DataFrame(index=expected)
    account["equity"] = daily.equity
    account["return"] = account.equity.pct_change()
    account.iloc[0, 1] = account.equity.iloc[0] / 100000 - 1
    account["drawdown"] = account.equity / account.equity.cummax().clip(lower=100000) - 1
    account["cost"] = fees.groupby(fees.index.normalize()).sum()
    account["cash"] = daily.liquid_collateral_including_reserve
    account["exposure"] = daily.spot_value / account.equity
    turnover = pd.Series(0.0, index=expected)
    turnover.iloc[0] = q * (s0 + p0)
    turnover.iloc[-1] = q * (sc.iloc[-1] + pc.iloc[-1])
    account["turnover_dollars"] = turnover
    holding = pd.DataFrame(
        {
            "spot": daily.spot_value,
            "short_notional": -q * pc[pc.index.hour == 23].set_axis(expected),
        }
    )
    holding.iloc[-1] = 0
    result_obj = baseline.SimResult(account.equity, account["return"], turnover, holding)
    metrics = baseline.metrics(result_obj, 365)
    metrics.update(
        {
            "spot_pnl": float(spot_pnl.iloc[-1]),
            "perp_pnl": float(perp_pnl.iloc[-1]),
            "funding_pnl": float(cumulative.iloc[-1]),
            "cost_dollars": float(fees.sum()),
            "net_profit": float(equity.iloc[-1] - 100000),
            "btc_quantity": float(q),
            "funding_events": len(events),
            "price_proxy_mark_events": int(events.price_source.eq("mark_hour_open_proxy").sum()),
            "missing_hourly_spot_marks": int(sc.isna().sum()),
            "min_stress_headroom": float(headroom.min()),
            "stress_breaches": int(headroom.lt(0).sum()),
            "annual_turnover": baseline.annualized_turnover(result_obj, 365),
            "mean_exposure": float(account.exposure.mean()),
            "trade_legs": 4,
        }
    )
    np.testing.assert_allclose(
        metrics["net_profit"],
        metrics["spot_pnl"]
        + metrics["perp_pnl"]
        + metrics["funding_pnl"]
        - metrics["cost_dollars"],
        atol=1e-6,
    )
    trades = pd.DataFrame(
        [
            {
                "date": t,
                "symbol": s,
                "units_delta": quantity,
                "open": price,
                "cost": abs(quantity) * price * fee,
            }
            for t, s, quantity, price, fee in [
                (entry, "spot", q, s0, sf),
                (entry, "perp", -q, p0, pf),
                (exit_, "spot", -q, sc.iloc[-1], sf),
                (exit_, "perp", q, pc.iloc[-1], pf),
            ]
        ]
    )
    result = Result(account, holding.div(account.equity, axis=0), trades, pd.DataFrame(), metrics)
    return result, hourly, events, coverage
