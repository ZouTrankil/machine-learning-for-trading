"""日频研究的成交账本；沿用第 16 章的先卖后买，增加阈值决策记录。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research_playbooks.p01_trend_momentum.strategy import baseline

INITIAL_CASH = 100_000.0
HOLDOUT_START = pd.Timestamp("2024-01-01")


@dataclass
class Result:
    account: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame
    metrics: dict


def schedule(index, cadence):
    if cadence == "hold":
        return index[[0, -1]]
    if cadence == "daily":
        return index
    period = index.to_period({"monthly": "M", "weekly": "W-FRI"}[cadence])
    return index[np.r_[True, period[1:] != period[:-1]]].union(index[[-1]])


def simulate(
    prices,
    opens,
    targets,
    *,
    start,
    annualization=252,
    cost_bp=10,
    cadence="monthly",
    threshold=0.0,
    end_exclusive=HOLDOUT_START,
):
    """targets 已滞后一日；阈值是全组合 max(abs(目标-开盘实际))，达标全部调仓。"""
    if not prices.index.equals(opens.index) or not prices.columns.equals(opens.columns):
        raise ValueError("开收盘坐标不一致")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("行情索引必须有序唯一")
    if prices.index.max() >= pd.Timestamp(end_exclusive):
        raise ValueError("行情越过本次实验的显式时间边界")
    idx = prices.index[prices.index >= pd.Timestamp(start)]
    if len(idx) < 2:
        raise ValueError("评分样本不足")
    closes = prices.loc[idx].to_numpy(float)
    opening = opens.loc[idx].to_numpy(float)
    target = targets.reindex(index=idx, columns=prices.columns).to_numpy(float).copy()
    if not all(np.isfinite(a).all() for a in [closes, opening, target]):
        raise ValueError("价格和目标不得包含缺失，不自动前填")
    if (
        (closes <= 0).any()
        or (opening <= 0).any()
        or (target < -1e-12).any()
        or (target.sum(axis=1) > 1 + 1e-10).any()
    ):
        raise ValueError("价格必须正数，目标必须为无杠杆多头")
    if cost_bp < 0 or threshold < 0:
        raise ValueError("费用和阈值必须非负")
    target[-1] = 0
    scheduled = set(schedule(idx, cadence))
    holdings = np.zeros(prices.shape[1])
    cash = INITIAL_CASH
    accounts, weight_rows, trades, decisions = [], [], [], []
    fee = cost_bp / 10_000
    for i, day in enumerate(idx):
        open_values = holdings * opening[i]
        open_equity = cash + open_values.sum()
        actual = open_values / open_equity
        gap = np.max(np.abs(target[i] - actual))
        traded, charge = 0.0, 0.0
        if day in scheduled:
            forced = i in (0, len(idx) - 1)
            execute = forced or gap >= threshold
            for j, symbol in enumerate(prices.columns):
                decisions.append(
                    {
                        "date": day,
                        "symbol": symbol,
                        "target": target[i, j],
                        "actual_open_weight": actual[j],
                        "max_gap": gap,
                        "executed": execute,
                        "forced": forced,
                        "proposed_dollars": (target[i, j] - actual[j]) * open_equity,
                    }
                )
            if execute:
                target_values = target[i] * open_equity
                sells = np.maximum(open_values - target_values, 0)
                holdings = np.maximum(holdings - sells / opening[i], 0)
                cash += sells.sum() * (1 - fee)
                requested = np.maximum(target_values - holdings * opening[i], 0)
                required = requested.sum() * (1 + fee)
                buys = requested * (min(1.0, cash / required) if required > 0 else 0)
                holdings += buys / opening[i]
                cash -= buys.sum() * (1 + fee)
                traded = float((sells + buys).sum())
                charge = traded * fee
                for j, symbol in enumerate(prices.columns):
                    signed = buys[j] - sells[j]
                    if abs(signed) > 1e-7:
                        pos = prices.index.get_loc(day)
                        trades.append(
                            {
                                "date": day,
                                "signal_date": prices.index[pos - 1] if pos else pd.NaT,
                                "symbol": symbol,
                                "units_delta": signed / opening[i, j],
                                "open": opening[i, j],
                                "signed_notional": signed,
                                "cost": abs(signed) * fee,
                                "terminal": i == len(idx) - 1,
                            }
                        )
        if cash < -1e-6:
            raise AssertionError("现金透支")
        cash = max(cash, 0.0)
        values = holdings * closes[i]
        equity = float(cash + values.sum())
        accounts.append((equity, cash, traded, charge, float(values.sum() / equity), float(gap)))
        weight_rows.append(values / equity)
    account = pd.DataFrame(
        accounts,
        index=idx,
        columns=["equity", "cash", "turnover_dollars", "cost", "exposure", "target_gap_open"],
    )
    account["return"] = account.equity.pct_change()
    account.iloc[0, account.columns.get_loc("return")] = account.equity.iloc[0] / INITIAL_CASH - 1
    account["drawdown"] = account.equity / account.equity.cummax().clip(lower=INITIAL_CASH) - 1
    weights = pd.DataFrame(weight_rows, index=idx, columns=prices.columns)
    trade_frame = pd.DataFrame(
        trades,
        columns=[
            "date",
            "signal_date",
            "symbol",
            "units_delta",
            "open",
            "signed_notional",
            "cost",
            "terminal",
        ],
    )
    # 与成交路径独立的总资本核对，防止成本或本金重复记账。
    signed = trade_frame.groupby("date").signed_notional.sum().reindex(idx, fill_value=0)
    reconstructed = INITIAL_CASH - (signed + account.cost).cumsum()
    np.testing.assert_allclose(account.cash, reconstructed, atol=1e-6)
    np.testing.assert_allclose(weights.iloc[-1], 0, atol=1e-10)
    obj = baseline.SimResult(
        account.equity,
        account["return"],
        account.turnover_dollars,
        weights.mul(account.equity, axis=0),
    )
    metrics = baseline.metrics(obj, periods_per_year=annualization)
    metrics.update(
        {
            "annual_turnover": baseline.annualized_turnover(obj, annualization),
            "trade_legs": len(trade_frame),
            "cost_dollars": float(account.cost.sum()),
            "mean_exposure": float(account.exposure.mean()),
            "mean_cash": float(1 - account.exposure.mean()),
            "rebalance_days": int(account.turnover_dollars.gt(1e-7).sum()),
        }
    )
    return Result(account, weights, trade_frame, pd.DataFrame(decisions), metrics)


def round_trips(result, prices):
    """单资产全仓/空仓策略的完整交易，含两端成本；不把逐笔胜率当资金收益。"""
    entries, rows = None, []
    for row in result.trades.itertuples():
        if row.signed_notional > 0:
            if entries is not None:
                raise ValueError("仅支持无加减仓的单资产交易配对")
            entries = row
        elif entries is not None:
            invested = entries.signed_notional + entries.cost
            proceeds = -row.signed_notional - row.cost
            # 出场日开盘结束；不把出场之后的当日收盘算进持仓路径。
            path = (
                prices.loc[(prices.index >= entries.date) & (prices.index < row.date)].iloc[:, 0]
                / entries.open
                - 1
            )
            path = pd.concat([path, pd.Series([row.open / entries.open - 1])])
            rows.append(
                {
                    "entry": entries.date,
                    "exit": row.date,
                    "net_return": proceeds / invested - 1,
                    "pnl": proceeds - invested,
                    "days": (row.date - entries.date).days,
                    "close_mfe": float(path.max()),
                    "close_mae": float(path.min()),
                    "terminal": row.terminal,
                }
            )
            entries = None
    return pd.DataFrame(
        rows,
        columns=[
            "entry",
            "exit",
            "net_return",
            "pnl",
            "days",
            "close_mfe",
            "close_mae",
            "terminal",
        ],
    )
