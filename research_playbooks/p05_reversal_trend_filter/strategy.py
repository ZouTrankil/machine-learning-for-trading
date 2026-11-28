"""沿用第 16 章默认简单均值 RSI，显式管理反转持仓状态。"""

import numpy as np
import pandas as pd

PROTOCOL = {
    "version": "p05-v1",
    "rsi_days": 14,
    "rsi_method": "simple_mean_not_Wilder",
    "entry_below": 30,
    "exit_above": 70,
    "sma_days": 200,
    "filtered_exit": "RSI > 70 OR close <= SMA200; exit wins",
    "initial_state": "flat; evaluate first signal at day before scoring",
    "btc_start": "2021-01-01",
    "extension_start": "2022-06-01",
    "end_exclusive": "2024-01-01",
    "cost_bp": 15,
    "cost_multipliers": [0, 1, 2],
    "cash_yield": 0,
    "terminal": "last_day_open",
    "minimum_round_trips_for_evidence": 20,
    "primary_goal": "net_CAGR_and_risk_vs_reversal_and_direct_trend; sample_size",
    "holdout": "sealed",
}


def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    value = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    value = value.mask((loss == 0) & (gain > 0), 100).mask((gain == 0) & (loss == 0), 50)
    return value


def targets(prices, start):
    close = prices.iloc[:, 0]
    value = rsi(close)
    sma = close.rolling(200).mean()
    eligible = close > sma
    first = prices.index.searchsorted(pd.Timestamp(start)) - 1
    if first < 199:
        raise ValueError("趋势预热不足")
    output = {
        "持有": pd.DataFrame(1.0, index=prices.index, columns=prices.columns),
        "直接趋势": eligible.astype(float).shift(1).fillna(0).to_frame(),
    }
    for filtered, name in [(False, "RSI反转"), (True, "RSI加趋势条件")]:
        state = False
        values = pd.Series(0.0, index=prices.index)
        for i in range(first, len(prices)):
            if state and (value.iloc[i] > 70 or (filtered and not eligible.iloc[i])):
                state = False
            elif not state and value.iloc[i] < 30 and (not filtered or eligible.iloc[i]):
                state = True
            values.iloc[i] = float(state)
        output[name] = values.shift(1).fillna(0).to_frame(name=prices.columns[0])
    return output, pd.DataFrame(
        {"close": close, "RSI14": value, "SMA200": sma, "trend_eligible": eligible}
    )
