"""只改仓位大小，不改变 P01 的入选资产或趋势资格。"""

import numpy as np

from research_playbooks.p01_trend_momentum.strategy import executable_weights

PROTOCOL = {
    "version": "p02-v1",
    "etf_vol_days": 63,
    "btc_vol_days": 30,
    "btc_target_vol": 0.40,
    "max_exposure": 1.0,
    "etf_single_asset_cap": 0.75,
    "etf_start": "2007-01-03",
    "btc_start": "2021-01-01",
    "end_exclusive": "2024-01-01",
    "etf_cost_bp": 10,
    "btc_cost_bp": 15,
    "cost_multipliers": [0, 1, 2],
    "static_calibration": "2020 only; SMA eligible dates with valid vol",
    "primary_goal": "reduce_drawdown_cagr_cost_le_2pp; compare_static_exposure",
    "cash_yield": 0,
    "terminal": "last_day_open",
    "holdout": "sealed",
}


def targets(prices):
    etf, btc = prices["etf"], prices["btc"]
    selected = executable_weights(etf, "momentum")
    vol_etf = etf.pct_change(fill_method=None).rolling(63).std().shift(1) * np.sqrt(252)
    inverse = (1 / vol_etf.where(vol_etf > 1e-8)).where(selected > 0, 0)
    inverse = inverse.div(inverse.sum(axis=1), axis=0).fillna(0)
    # 恰好两只资格，最大 75%、另一只至少 25%；不把权重移给未入选资产。
    inverse = inverse.where(selected.eq(0), inverse.clip(0.25, 0.75))
    trend = executable_weights(btc, "sma")
    btc_vol = btc.pct_change(fill_method=None).rolling(30).std().shift(1) * np.sqrt(365)
    scale = (0.40 / btc_vol.where(btc_vol > 1e-8)).clip(upper=1).fillna(0)
    calibration = scale.loc[:"2020-12-31"].where(trend.loc[:"2020-12-31"] > 0).stack()
    if len(calibration) < 30:
        raise ValueError("静态对照的事前校准不足 30 天")
    alpha = float(calibration.mean())
    weights = {
        "ETF/入选两只等权": selected,
        "ETF/入选两只倒数波动": inverse,
        "BTC/趋势全仓": trend,
        "BTC/趋势固定50%": trend * 0.5,
        "BTC/趋势事前匹配静态": trend * alpha,
        "BTC/趋势目标波动40%": trend * scale,
    }
    return weights, vol_etf, btc_vol, alpha
