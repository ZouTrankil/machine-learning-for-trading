# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: ML4T Playbooks (Python 3.14)
#     language: python
#     name: ml4t-playbooks
# ---

# %% [markdown]
# # P02：波动率仓位控制
# 问题：风险高时少买，是否比一直少买更有效？ETF 不改动量入选的两只，只改分配；
# BTC 不改 SMA200 资格，只改持仓比例。主要目标为降回撤且 CAGR 代价不超过 2 pp，
# 还必须与事前静态暴露对照。最终留出期保持封存，开发期改善不是有效性证明。

# %%
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "16_strategy_simulation").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from research_playbooks.execution import simulate
from research_playbooks.p02_volatility_sizing.strategy import PROTOCOL, targets
from research_playbooks.reporting import (
    begin,
    comparison,
    curves,
    daily_inputs,
    figure,
    finish,
    save_results,
)

OUT = begin("p02_volatility_sizing", PROTOCOL)

# %% [markdown]
# ## 1. 数据、质量与准备
# 复用 P01 五 ETF 2006—2023、BTC 2020—2023 日线快照；本任务不增加原始数据。
# 每次校验哈希、交易日/UTC 日、重复键、OHLC 与复权因子，展示原始到准备后的行数。
# ETF 复权开收盘为总收益合成份额，分红不再重复添加；除息日开盘现金分配仍是近似。
# 不前填价格、不删除极端行情。BTC 为现货 USDT，次日开盘是假设的零延迟日界成交。

# %%
prices, opens, clean, inputs = daily_inputs(OUT)
weights, etf_vol, btc_vol, static_alpha = targets(prices)
display(
    Markdown(
        f"**静态暴露校准：**只使用 2020 年有效且有趋势资格的日期，得到 {static_alpha:.2%}。不按 2021—2023 年事后波动反推仓位。"
    )
)
display(
    pd.DataFrame(
        {
            "BTC收盘": prices["btc"].iloc[:, 0],
            "开盘前可见年化波动": btc_vol.iloc[:, 0],
            "趋势全仓": weights["BTC/趋势全仓"].iloc[:, 0],
            "动态仓位": weights["BTC/趋势目标波动40%"].iloc[:, 0],
        }
    ).loc["2021-05-10":"2021-05-24"]
)

# %% [markdown]
# ## 2. 特征和时点
# 波动率 = 历史日收益样本标准差 × √年化天数，整体滞后一天。
# ETF 使用 63 个交易日，入选两只按波动率倒数分配，每只最多 75%，至少 25%。
# BTC 使用 30 日，仓位 = 趋势资格 × min(1, 40% / 历史年化波动)。低波动不加杠杆。
# ETF 每月调仓；BTC 四组均每天允许恢复目标，保证比较只改仓位而不是调仓频率。
# 50% 静态对照帮助解释现金效应，事前匹配静态对照只用 2020 年校准；两者都不是事后匹配。

# %%
fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
btc = prices["btc"].iloc[:, 0]
axes[0].plot(btc.index, btc)
axes[0].set(ylabel="BTC / USDT", title="历史风险到次日仓位")
axes[1].plot(btc_vol.index, btc_vol.iloc[:, 0], label="30 日历史波动")
axes[1].axhline(0.4, color="red", ls="--", label="40% 目标")
axes[1].set(ylabel="年化波动")
axes[1].legend()
for name in ["BTC/趋势全仓", "BTC/趋势事前匹配静态", "BTC/趋势目标波动40%"]:
    axes[2].plot(weights[name].index, weights[name].iloc[:, 0], label=name)
axes[2].set(ylabel="开盘目标权重")
axes[2].legend(ncol=2)
figure(OUT, "01_volatility_position")
display(weights["ETF/入选两只倒数波动"].loc["2023-10-30":"2023-11-03"])

# %% [markdown]
# ## 3. 账户与成本
# 每组 100,000；现金零收益，无杠杆。ETF 2007-01-03 起、BTC 2021-01-01 起，至 2023 年末。
# ETF 单边 10 bp、BTC 15 bp，另跑零成本和双倍成本，共 18 次固定模拟。
# 先卖后买、费用不足时缩放买入；末日开盘清仓计成本。沿用 P01 的账户和年化口径。

# %%
results, records = {}, []
for name, target in weights.items():
    is_etf = name.startswith("ETF/")
    asset = "etf" if is_etf else "btc"
    for mult in [0, 1, 2]:
        r = simulate(
            prices[asset],
            opens[asset],
            target,
            start=PROTOCOL["etf_start" if is_etf else "btc_start"],
            annualization=252 if is_etf else 365,
            cost_bp=(10 if is_etf else 15) * mult,
            cadence="monthly" if is_etf else "daily",
        )
        records.append({"name": name, "cost_multiplier": mult, **r.metrics})
        if mult == 1:
            results[name] = r
metrics = pd.DataFrame(records)
display(metrics[metrics.cost_multiplier.eq(1)])
display(results["BTC/趋势目标波动40%"].trades.head(10))
display(results["BTC/趋势目标波动40%"].account.loc["2021-05-10":"2021-05-24"])
annual = save_results(OUT, results, metrics)

# %% [markdown]
# ## 4. 风险、收益与现金效应
# 下面将 ETF 和 BTC 分开作图。实现风险不必等于 40%：资格过滤、仓位上限、估计滞后和行情跳变都会产生偏离。
# 波动较低不是自动胜出，要同时看 CAGR、回撤、Sharpe、现金及额外交易成本。

# %%
for group in ["ETF", "BTC"]:
    subset = {k: v for k, v in results.items() if k.startswith(group + "/")}
    curves(OUT, subset, f"02_equity_{group}", f"{group}：固定资格下的仓位比较")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for name, r in results.items():
    if name.startswith("BTC/"):
        rolling = r.account["return"].rolling(90).std() * np.sqrt(365)
        axes[0].plot(rolling.index, rolling, label=name)
        axes[1].scatter(r.metrics["vol"], r.metrics["cagr"], label=name, s=60)
axes[0].axhline(0.4, color="black", ls="--")
axes[0].set(title="BTC 实现的 90 日年化波动", ylabel="年化波动")
axes[1].set(title="BTC 风险收益", xlabel="实现年化波动", ylabel="CAGR")
axes[1].legend(fontsize=8)
figure(OUT, "03_realized_risk")
display(annual)
display(metrics.pivot(index="name", columns="cost_multiplier", values="cagr"))

# %% [markdown]
# ## 5. 结论与边界
# 先比较动态规则与原基线，再比较 BTC 与事前静态暴露。只有相近暴露对照仍有增量，才有理由认为
# 历史风险调整本身有用。目标波动策略的总暴露仍可能与静态不同，不能当成严格因果识别。
# 不增加参数搜索；保留失败结果。最终结论为证据不足，待共同留出检验。

# %%
conclusion = comparison(
    metrics,
    [
        ("ETF/入选两只倒数波动", "ETF/入选两只等权"),
        ("BTC/趋势目标波动40%", "BTC/趋势全仓"),
        ("BTC/趋势目标波动40%", "BTC/趋势事前匹配静态"),
        ("BTC/趋势目标波动40%", "BTC/趋势固定50%"),
    ],
)
display(conclusion)
conclusion.to_csv(OUT / "conclusions.csv", index=False)
net = metrics[metrics.cost_multiplier.eq(1)].set_index("name")
a, b = net.loc["BTC/趋势目标波动40%"], net.loc["BTC/趋势事前匹配静态"]
display(
    Markdown(
        f"动态 BTC 相比事前静态：CAGR 差 {(a.cagr - b.cagr) * 100:+.2f} pp，Sharpe 差 {a.sharpe - b.sharpe:+.2f}；"
        f"平均暴露分别 {a.mean_exposure:.1%} / {b.mean_exposure:.1%}。这决定了能否把降回撤归因于动态调整，不能只看全仓对照。"
    )
)
for name, w in weights.items():
    w.to_parquet(OUT / (name.replace("/", "__") + "_targets.parquet"))
finish(
    OUT,
    PROTOCOL,
    inputs,
    len(records),
    [
        "research_playbooks/p02_volatility_sizing/playbook.py",
        "research_playbooks/p02_volatility_sizing/strategy.py",
    ],
)
