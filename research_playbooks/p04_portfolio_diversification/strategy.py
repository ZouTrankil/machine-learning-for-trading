"""复用第 17 章 HRP 纯函数，避免运行其训练及示例顶层代码。"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from research_playbooks.execution import schedule

PROTOCOL = {
    "version": "p04-v1",
    "lookback": 126,
    "stock_group_cap": 0.40,
    "stock_symbols": ["SPY", "QQQ", "IWM"],
    "hrp_linkage": "ward",
    "start": "2007-01-03",
    "end_exclusive": "2024-01-01",
    "cadence": "monthly",
    "cost_bp": 10,
    "cost_multipliers": [0, 1, 2],
    "cash_yield": 0,
    "terminal": "last_day_open",
    "primary_goal": "lower_drawdown_cagr_loss_le_2pp; risk_concentration",
    "holdout": "sealed",
}
SOURCE = "17_portfolio_construction/06_hierarchical_risk_parity.py"
_path = Path(__file__).resolve().parents[2] / SOURCE
_names = {
    "correlation_distance",
    "cluster_assets",
    "get_quasi_diagonal_order",
    "cluster_variance",
    "recursive_bisection",
    "hrp_portfolio",
}
_tree = ast.parse(_path.read_text())
_nodes = [node for node in _tree.body if isinstance(node, ast.FunctionDef) and node.name in _names]
if {n.name for n in _nodes} != _names:
    raise RuntimeError("上游 HRP 函数接口改变")
_namespace = {
    "np": np,
    "pd": pd,
    "linkage": linkage,
    "leaves_list": leaves_list,
    "squareform": squareform,
}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), str(_path), "exec"), _namespace)
hrp_portfolio = _namespace["hrp_portfolio"]
cluster_assets = _namespace["cluster_assets"]


def allocations(prices):
    returns = prices.pct_change(fill_method=None)
    scored = prices.index[prices.index >= PROTOCOL["start"]]
    dates = schedule(scored, "monthly")
    templates = {
        name: pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        for name in ["全池等权", "股票组40%", "波动率倒数", "HRP"]
    }
    diagnostics = []
    for day in dates:
        i = prices.index.get_loc(day)
        window = returns.iloc[i - 126 : i]
        if len(window) != 126 or window.isna().any().any():
            raise ValueError("协方差预热不足")
        cov = window.cov().to_numpy()
        inv = 1 / window.std().to_numpy()
        inv /= inv.sum()
        cap = np.array([0.4 / 3 if s in PROTOCOL["stock_symbols"] else 0.3 for s in prices.columns])
        candidates = {
            "全池等权": np.repeat(0.2, 5),
            "股票组40%": cap,
            "波动率倒数": inv,
            "HRP": hrp_portfolio(window),
        }
        for name, w in candidates.items():
            templates[name].loc[day] = w
            variance = float(w @ cov @ w)
            rc = w * (cov @ w) / variance
            diagnostics.append(
                {
                    "date": day,
                    "rule": name,
                    "portfolio_vol": np.sqrt(variance * 252),
                    "stock_weight": float(w[:3].sum()),
                    "stock_risk_contribution": float(rc[:3].sum()),
                    "risk_concentration_hhi": float((rc**2).sum()),
                    **{f"weight_{s}": v for s, v in zip(prices.columns, w, strict=True)},
                    **{f"risk_{s}": v for s, v in zip(prices.columns, rc, strict=True)},
                }
            )
    # 只前向持有已经计算的目标，不填价格；新月份首日读取上一交易日结束的窗口。
    for name, w in templates.items():
        templates[name] = w.loc[dates].reindex(prices.index).ffill().fillna(0)
    return templates, pd.DataFrame(diagnostics), returns
