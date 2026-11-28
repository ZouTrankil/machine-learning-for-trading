"""同一每日动量信号，仅改变候选调仓日和偏离阈值。"""

PROTOCOL = {
    "version": "p03-v1",
    "momentum_days": 126,
    "top_n": 2,
    "start": "2007-01-03",
    "end_exclusive": "2024-01-01",
    "matrix": {
        "每月无阈值": ["monthly", 0],
        "每月5pp阈值": ["monthly", 0.05],
        "每周无阈值": ["weekly", 0],
        "每周5pp阈值": ["weekly", 0.05],
    },
    "threshold_logic": "max absolute target minus open actual >= 0.05; all-or-none",
    "cost_bp": 10,
    "cost_multipliers": [0, 1, 2],
    "minimum_fee": 0,
    "fractional_units": True,
    "cash_yield": 0,
    "terminal": "last_day_open; bypass_threshold",
    "primary_goal": "net_CAGR_loss_le_0.5pp_and_turnover_reduction_ge_20pct",
    "holdout": "sealed",
}
