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
# # P04：组合分散与相关性控制
# 五只 ETF 等权意味着 60% 资金在股票，风险可能比 60% 更集中。
# 比较等权、股票组上限、波动率倒数、HRP：不挑动量赢家、不预测平均收益。
# 主要目标为降回撤且 CAGR 代价不超过 2 pp；额外看风险贡献、现金、换手和分阶段表现。
# 聚类树看起来合理不等于投资结果更好，最终留出期继续封存。

# %%
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "16_strategy_simulation").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from scipy.cluster.hierarchy import dendrogram

from research_playbooks.execution import simulate
from research_playbooks.p04_portfolio_diversification.strategy import (
    PROTOCOL,
    SOURCE,
    allocations,
    cluster_assets,
)
from research_playbooks.reporting import (
    begin,
    comparison,
    curves,
    daily_inputs,
    figure,
    finish,
    save_results,
)

OUT = begin("p04_portfolio_diversification", PROTOCOL)

# %% [markdown]
# ## 1. 数据、分类与准备
# 复用五 ETF 的同口径复权日线；SPY、QQQ、IWM 为股票，TLT 为长期国债，GLD 为黄金。
# 所有方法持有同一个资产池。哈希、日历、唯一键、OHLC 和复权检查每次重跑。
# 研究是总收益合成份额，分红不重复加，除息日开盘是近似；没有填补价格缺口。

# %%
prices, opens, clean, inputs = daily_inputs(OUT)
px = prices["etf"]
display(
    pd.DataFrame(
        {
            "ETF": px.columns,
            "资产组": ["美国股票"] * 3 + ["长期国债", "黄金"],
            "等权资金比例": [0.2] * 5,
            "简单约束资金比例": [0.4 / 3] * 3 + [0.3, 0.3],
        }
    )
)
targets, diagnostics, returns = allocations(px)
display(returns.loc["2023-10-25":"2023-11-03"])
display(diagnostics.head(8))
diagnostics.to_csv(OUT / "risk_diagnostics.csv", index=False)

# %% [markdown]
# ## 2. 从相关矩阵到配置
# 统一用上一交易日结束的 126 日收益估计风险。等权 20%×5；股票组 40% 平分三只、国债和黄金各 30%。
# 倒数波动按 1/标准差归一化。HRP 复用第 17 章的相关距离、Ward 聚类、叶序和递归风险分配纯函数，
# 不运行该章训练或顶层示例。距离为 √((1−相关)/2)，每次拆分按子簇逆方差组合的方差分配。
# 月初开盘使用前一交易日数据；不使用全样本相关性回填历史权重。

# %%
sample_day = pd.Timestamp("2023-11-01")
i = px.index.get_loc(sample_day)
window = returns.iloc[i - 126 : i]
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
im = axes[0].imshow(window.corr(), vmin=-1, vmax=1, cmap="RdBu_r")
axes[0].set_xticks(range(5), labels=px.columns)
axes[0].set_yticks(range(5), labels=px.columns)
axes[0].set(title="2023-11-01 开盘前可见的 126 日相关")
fig.colorbar(im, ax=axes[0])
dendrogram(cluster_assets(window), labels=list(px.columns), ax=axes[1])
axes[1].set(title="同一个历史窗口的 HRP 树", ylabel="Ward 合并距离")
figure(OUT, "01_correlation_tree")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
for ax, date in zip(axes, ["2008-10-01", "2020-04-01", "2023-11-01"], strict=True):
    stop = px.index.get_loc(pd.Timestamp(date))
    historical_corr = returns.iloc[stop - 126 : stop].corr()
    im = ax.imshow(historical_corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(5), labels=px.columns)
    ax.set_yticks(range(5), labels=px.columns)
    ax.set(title=f"{date} 前 126 个交易日")
fig.colorbar(im, ax=list(axes), label="历史相关系数")
figure(OUT, "01b_rolling_correlation_windows")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
sample = diagnostics[diagnostics.date.eq(sample_day)].set_index("rule")
sample[[f"weight_{s}" for s in px.columns]].rename(
    columns=lambda x: x.removeprefix("weight_")
).plot.bar(stacked=True, ax=axes[0])
sample[[f"risk_{s}" for s in px.columns]].rename(
    columns=lambda x: x.removeprefix("risk_")
).plot.bar(stacked=True, ax=axes[1])
axes[0].set(title="资金权重", xlabel="", ylabel="比例")
axes[1].set(title="对组合方差的有符号风险贡献", xlabel="", ylabel="贡献比例")
figure(OUT, "02_weights_risk")

# %% [markdown]
# ## 3. 同期成本后比较
# 统一 2007-01-03—2023-12-29、月度再平衡、初始 100,000 USD；0／10／20 bp 单边成本。
# 四组共 12 次模拟，先卖后买、现金不透支，末日开盘平仓含成本。
# 风险贡献 RC_i = w_i(Σw)_i/(w'Σw)，可能为负，表示对冲；不能把负贡献截断再声称风险更均匀。

# %%
results, records = {}, []
for name, target in targets.items():
    for mult in [0, 1, 2]:
        r = simulate(
            px, opens["etf"], target, start=PROTOCOL["start"], cost_bp=10 * mult, cadence="monthly"
        )
        records.append({"name": name, "cost_multiplier": mult, **r.metrics})
        if mult == 1:
            results[name] = r
metrics = pd.DataFrame(records)
display(metrics[metrics.cost_multiplier.eq(1)])
display(results["HRP"].trades.head(10))
annual = save_results(OUT, results, metrics)
curves(OUT, results, "03_equity", "同一五 ETF 资产池：配置方法比较")
display(annual)
display(metrics.pivot(index="name", columns="cost_multiplier", values="cagr"))

# %% [markdown]
# ## 4. 风险集中与阶段稳定性
# 先验风险估计与事后真实风险是不同对象。下面展示每个决策日的股票资金权重、风险贡献和集中度，
# 再看不同历史阶段的已实现收益与回撤。阶段固定为 2007—2012、2013—2018、2019—2023，不按结果切段。

# %%
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
for name, d in diagnostics.groupby("rule"):
    axes[0].plot(d.date, d.stock_weight, label=name)
    axes[1].plot(d.date, d.stock_risk_contribution, label=name)
axes[0].set(title="候选权重的股票组资金比例", ylabel="权重")
axes[0].legend(ncol=4)
axes[1].set(title="股票组对估计组合方差的贡献", ylabel="有符号风险贡献")
figure(OUT, "04_stock_concentration")
display(
    diagnostics.groupby("rule")[
        ["stock_weight", "stock_risk_contribution", "risk_concentration_hhi", "portfolio_vol"]
    ].mean()
)
stages = []
for label, start, end in [
    ("2007–2012", "2007", "2012"),
    ("2013–2018", "2013", "2018"),
    ("2019–2023", "2019", "2023"),
]:
    for name, r in results.items():
        ret = r.account.loc[start:end, "return"]
        growth = (1 + ret).cumprod()
        peak = growth.cummax().clip(lower=1)
        stages.append(
            {
                "阶段": label,
                "规则": name,
                "CAGR": growth.iloc[-1] ** (252 / len(ret)) - 1,
                "阶段内最大回撤": (growth / peak - 1).min(),
            }
        )
display(pd.DataFrame(stages))
pd.DataFrame(stages).to_csv(OUT / "stages.csv", index=False)

# %% [markdown]
# ## 5. 结论
# 分别对等权和简单股票类别约束做比较，判断 HRP 的复杂性有没有增加可观察价值。
# 小资产池、当前资产选择、协方差估计噪声和长期国债的利率风险仍在；收益较低但回撤较小不自动等于更好。

# %%
conclusion = comparison(
    metrics,
    [
        ("股票组40%", "全池等权"),
        ("波动率倒数", "全池等权"),
        ("HRP", "全池等权"),
        ("HRP", "股票组40%"),
    ],
)
display(conclusion)
conclusion.to_csv(OUT / "conclusions.csv", index=False)
for row in conclusion.to_dict("records"):
    display(
        Markdown(
            f"- **{row['方案']} vs {row['对照']}**：CAGR 差 {row['CAGR差_pp']:+.2f} pp，回撤改善 {row['回撤改善_pp']:+.2f} pp；{row['开发期判断']}。"
        )
    )
for name, target in targets.items():
    target.to_parquet(OUT / f"{name}_targets.parquet")
finish(
    OUT,
    PROTOCOL,
    inputs,
    len(records),
    [
        "research_playbooks/p04_portfolio_diversification/playbook.py",
        "research_playbooks/p04_portfolio_diversification/strategy.py",
        SOURCE,
    ],
)
