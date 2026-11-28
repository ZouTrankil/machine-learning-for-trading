"""冻结规则：日频 LRS 与含外部入金的 Hi5 账本。"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from research_playbooks.execution import INITIAL_CASH, Result
from research_playbooks.p01_trend_momentum.strategy import baseline

OLD = ["RSP", "IWY", "MOAT", "PFF", "VNQ"]
NEW = ["SPMO", "SCHD", "RSP", "VNQ"]
END = "2026-10-31"
SWITCH = pd.Timestamp("2024-01-30")
PROTOCOL = {
    "scope": "historical_reconstruction_not_independent_validation",
    "end_exclusive": END,
    "lrs": "2011-01-03 起；前日 NDX 收盘 > SMA200，次日开盘持有 TQQQ，否则现金零息；相等为空仓",
    "hi5_original": "2013-01-02 起；100000 USD；次月起每月首个交易日入金1000；每年1月首日等权",
    "hi5_updated": "2018-01-02 起回溯当前名单，排除SPMO早期零量阶段；每年8月首日等权；QQQ全程或2024-01-30起换QQQI",
    "common_comparison": "2024-02-01 起相同区间、相同现金流；只改变第五只 QQQ/QQQI",
    "updated_buy_rule": "RSP前日收盘跌至少1%触发首笔，第三个周五对应交易日收盘兜底；次日开盘买。首笔后月跌至少5%触发第二笔；第三笔主观规则不复现",
    "cash_matching": "先按拼接方案10bp生成每笔前日市值1%的外部入金，再冻结供QQQ对照及0/10/20bp共用",
    "cost_bp": [0, 10, 20],
    "pricing": "Yahoo拆股调整OHLC；adj_close/close构造总收益合成开盘价；分红不重复计入",
    "liquidation": "最后交易日开盘清仓并计成本；均不持有最后一日的盘中收益",
    "unknown_rules": "主观趋势、期货对冲、期权结构、人性之极、熊市额外买入均不捏造",
}


def lrs_targets(index_close, traded_index, symbol):
    ma = index_close.rolling(200, min_periods=200).mean()
    known = (index_close > ma).where(ma.notna()).shift(1).reindex(traded_index)
    if known.isna().any():
        raise ValueError("LRS 缺少200日预热或前一日指数，不前填")
    target = pd.DataFrame({symbol: known.astype(float)}, index=traded_index)
    diagnostics = pd.DataFrame(
        {
            "ndx_close": index_close,
            "sma200": ma,
            "next_open_risk_on": (index_close > ma).where(ma.notna()),
        }
    )
    return target, diagnostics


def money_weighted_return(dates, amounts):
    years = (pd.DatetimeIndex(dates) - pd.Timestamp(dates[0])).days.to_numpy() / 365.25
    amounts = np.asarray(amounts, dtype=float)
    # 本专题只有入金及期末退出，符号只变一次，IRR 唯一。
    duration = years[-1]
    if duration <= 0:
        raise ValueError("XIRR 需要正的持有期间")
    fractions = years / duration
    root = brentq(
        lambda total_log: float(np.dot(amounts, np.exp(-total_log * fractions))), -100, 100
    )
    return float(np.expm1(root / duration))


def simulate_hi5(
    prices,
    opens,
    *,
    start,
    basket,
    monthly=1000.0,
    annual_month=1,
    cost_bp=10.0,
    external_flows=None,
    dip_rule=False,
    raw_rsp=None,
):
    """基金份额法剔除外部入金；交易在开盘，收盘做净值与下一日决策。

    basket='old'/'SPY'/'new_qqq'/'new_splice'/'new_qqqi'。
    分红已经包含在复权价里，不再发现金。该账本是合成份额，不是税务/支付日账户。
    """
    if not prices.index.equals(opens.index) or not prices.columns.equals(opens.columns):
        raise ValueError("开收盘坐标不一致")
    if (
        prices.index.max() >= pd.Timestamp(END)
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
    ):
        raise ValueError("行情日期越界/重复/乱序")
    if cost_bp < 0 or monthly < 0 or (dip_rule and external_flows is not None):
        raise ValueError("费用/入金或模式不合法")
    idx = prices.index[prices.index >= pd.Timestamp(start)]
    if len(idx) < 2:
        raise ValueError("评分样本不足")
    if external_flows is not None:
        if (
            not external_flows.index.equals(idx)
            or not np.isfinite(external_flows).all()
            or (external_flows < 0).any()
        ):
            raise ValueError("匹配入金必须完整、非负且与评分日期一致")
        if external_flows.iloc[[0, -1]].ne(0).any():
            raise ValueError("初末日不允许追加入金")
    if dip_rule and (raw_rsp is None or not raw_rsp.index.equals(prices.index)):
        raise ValueError("逢跌规则缺少同日历RSP拆股调整收盘")
    holdings = pd.Series(0.0, index=prices.columns)
    cash, fund_units = INITIAL_CASH, INITIAL_CASH
    fee = cost_bp / 10000
    rows, weight_rows, trades, decisions = [], [], [], []
    last_basket = None
    bought = {}

    def members(day):
        if basket == "old":
            return OLD
        if basket == "SPY":
            return ["SPY"]
        if basket not in ["new_qqq", "new_splice", "new_qqqi"]:
            raise ValueError("未知组合")
        slot = (
            "QQQI" if basket == "new_qqqi" or (basket == "new_splice" and day >= SWITCH) else "QQQ"
        )
        return NEW + [slot]

    for i, day in enumerate(idx):
        p = prices.index.get_loc(day)
        op, close = opens.loc[day], prices.loc[day]
        active = members(day)
        needed = list(set(active) | set(holdings.index[holdings.gt(1e-12)]))
        if (
            not np.isfinite(op[needed]).all()
            or not np.isfinite(close[needed]).all()
            or (op[needed] <= 0).any()
            or (close[needed] <= 0).any()
        ):
            raise ValueError(f"{day.date()}: 当前持有或交易资产价格缺失")
        values = holdings * op.fillna(0)
        before_flow = cash + values.sum()
        is_month = i == 0 or day.to_period("M") != idx[i - 1].to_period("M")
        flow, reason = 0.0, ""
        if i not in (0, len(idx) - 1):
            if external_flows is not None:
                flow, reason = float(external_flows.loc[day]), "matched_external_flow"
            elif dip_rule:
                signal = prices.index[p - 1]
                period = signal.to_period("M")
                count = bought.get(period, 0)
                prior = raw_rsp.iloc[p - 1]
                daily_drop = prior / raw_rsp.iloc[p - 2] - 1
                earlier = raw_rsp.loc[raw_rsp.index < period.start_time]
                if not len(earlier) or p < 2:
                    raise ValueError("逢跌规则缺少上月末或前两日价格")
                mtd = prior / earlier.iloc[-1] - 1
                first = period.start_time
                third_friday = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
                deadline = prices.index[
                    (prices.index >= first) & (prices.index <= third_friday)
                ].max()
                if count == 0 and (daily_drop <= -0.01 or signal >= deadline):
                    reason = "first_drop_1pct" if daily_drop <= -0.01 else "third_friday_fallback"
                elif count == 1 and mtd <= -0.05:
                    reason = "second_mtd_5pct"
                if reason:
                    flow = rows[-1]["equity"] * 0.01
                    bought[period] = count + 1
            elif is_month:
                flow, reason = monthly, "fixed_monthly"
        # 新份额按入金发生前的开盘净值申购，保留旧持仓隔夜收益。
        fund_units += flow / (before_flow / fund_units)
        cash += flow
        traded, cost = 0.0, 0.0

        def trade(symbol, notional, label, op=op, day=day, p=p, i=i):
            nonlocal cash, traded, cost
            if abs(notional) <= 1e-8:
                return
            charge = abs(notional) * fee
            holdings[symbol] += notional / op[symbol]
            cash -= notional + charge
            traded += abs(notional)
            cost += charge
            trades.append(
                dict(
                    date=day,
                    signal_date=prices.index[p - 1] if p else pd.NaT,
                    symbol=symbol,
                    units_delta=notional / op[symbol],
                    open=op[symbol],
                    signed_notional=notional,
                    cost=charge,
                    terminal=i == len(idx) - 1,
                    reason=label,
                )
            )

        rebalance = i == 0 or (is_month and day.month == annual_month)
        if i == len(idx) - 1:
            for symbol in holdings.index[holdings.gt(1e-12)]:
                trade(symbol, -holdings[symbol] * op[symbol], "terminal")
        elif rebalance:
            w = pd.Series(0.0, index=prices.columns)
            w.loc[active] = 1 / len(active)
            pre = before_flow + flow
            # 解出扣费后的目标资本，使再平衡后的权重精确等权且现金不透支。
            net = brentq(
                lambda e, w=w, values=values, pre=pre: e + fee * (w * e - values).abs().sum() - pre,
                0,
                pre,
            )
            delta = w * net - values
            for symbol in delta.sort_values().index:
                trade(symbol, delta[symbol], "initial" if i == 0 else "annual")
        else:
            if last_basket != active:
                # 只更换第五槽位，其他四只不额外再平衡；含两腿费用。
                removed = [s for s in last_basket if s not in active]
                added = [s for s in active if s not in last_basket]
                proceeds = sum(holdings[s] * op[s] * (1 - fee) for s in removed)
                for s in removed:
                    trade(s, -holdings[s] * op[s], "slot_switch")
                for s in added:
                    trade(s, proceeds / len(added) / (1 + fee), "slot_switch")
            if flow:
                for s in active:
                    trade(s, flow / len(active) / (1 + fee), reason)
        if cash < -1e-6 or (holdings < -1e-8).any():
            raise AssertionError("现金透支或负持仓")
        cash = max(cash, 0.0)
        value = holdings * close.fillna(0)
        equity = float(cash + value.sum())
        rows.append(
            dict(
                equity=equity,
                cash=cash,
                external_flow=flow,
                unit_nav=equity / fund_units,
                fund_units=fund_units,
                turnover_dollars=traded,
                cost=cost,
                exposure=float(value.sum() / equity),
            )
        )
        weight_rows.append(value / equity)
        decisions.append(
            dict(
                date=day,
                basket=",".join(active),
                external_flow=flow,
                flow_reason=reason,
                annual_rebalance=rebalance,
            )
        )
        last_basket = active
    account = pd.DataFrame(rows, index=idx)
    account["return"] = account.unit_nav.pct_change()
    account.iloc[0, account.columns.get_loc("return")] = account.unit_nav.iloc[0] - 1
    account["drawdown"] = account.unit_nav / account.unit_nav.cummax().clip(lower=1) - 1
    account["paid_in"] = INITIAL_CASH + account.external_flow.cumsum()
    account["investment_profit"] = account.equity - account.paid_in
    weights = pd.DataFrame(weight_rows, index=idx)
    transactions = pd.DataFrame(trades)
    signed = transactions.groupby("date").signed_notional.sum().reindex(idx, fill_value=0)
    np.testing.assert_allclose(
        account.cash,
        INITIAL_CASH + (account.external_flow - signed - account.cost).cumsum(),
        atol=1e-6,
    )
    np.testing.assert_allclose(weights.iloc[-1], 0, atol=1e-10)
    unit_equity = account.unit_nav * INITIAL_CASH
    obj = baseline.SimResult(
        unit_equity, account["return"], account.turnover_dollars, weights.mul(unit_equity, axis=0)
    )
    metrics = baseline.metrics(obj, periods_per_year=252)
    flows = account.external_flow[account.external_flow > 0]
    metrics.update(
        final_equity=float(account.equity.iloc[-1]),
        paid_in=float(account.paid_in.iloc[-1]),
        investment_profit=float(account.investment_profit.iloc[-1]),
        xirr=money_weighted_return(
            [idx[0], *flows.index, idx[-1]],
            [-INITIAL_CASH, *(-flows.values), account.equity.iloc[-1]],
        ),
        cost_dollars=float(account.cost.sum()),
        trade_legs=len(transactions),
        contribution_count=len(flows),
        mean_exposure=float(account.exposure.mean()),
    )
    return Result(account, weights, transactions, pd.DataFrame(decisions), metrics)
