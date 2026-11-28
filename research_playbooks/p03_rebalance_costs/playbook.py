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
# # P03：调仓频率与交易阈值
# 同一半年动量信号，少交易究竟节省成本，还是错过行情？固定四格实验：周／月 × 无阈值／5 pp。
# 主要目标：相对同频率无阈值组，双边换手降低至少 20%，净 CAGR 代价不超过 0.5 pp。
# 周月比较单列，不能把每周读取更新信号带来的收益变化全部说成“成本效应”。

# %%
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "16_strategy_simulation").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from research_playbooks.execution import simulate
from research_playbooks.p01_trend_momentum.strategy import executable_weights
from research_playbooks.p03_rebalance_costs.strategy import PROTOCOL
from research_playbooks.reporting import begin, curves, daily_inputs, figure, finish, save_results

OUT = begin("p03_rebalance_costs", PROTOCOL)

# %% [markdown]
# ## 1. 输入与清洗
# 只使用 P01 验收的五只 ETF 原始／复权日线；检查哈希、交易日历、重复键、价格关系。
# 不改变资产、126 日窗口、前两名各 50% 的规则。准备仅映射日期、复权列和排序，没有前填价格。
# 复权合成份额与除息日近似继承 P01，现金零收益、允许小数份额，不声称真实价差或最低收费。

# %%
prices, opens, clean, inputs = daily_inputs(OUT)
target = executable_weights(prices["etf"], "momentum")
display(target.loc["2023-10-25":"2023-11-08"])
target.to_parquet(OUT / "daily_targets.parquet")

# %% [markdown]
# ## 2. 阈值如何作用
# 候选调仓日：新周或新月第一个交易日，读取上一交易日收盘信号。
# 用当前开盘价格估值后，计算各资产“目标权重−实际权重”；最大绝对偏离 ≥ 5 个百分点时，
# 全组合调仓，否则全部跳过。不是每只资产分别截断。跳过后保留原有份额，权重随价格漂移。
# 初始建仓和最后一天开盘清仓强制执行。金额阈值、最低费用均不叠加，避免不明 AND／OR 逻辑。

# %%
results, records = {}, []
for name, (cadence, threshold) in PROTOCOL["matrix"].items():
    for mult in [0, 1, 2]:
        r = simulate(
            prices["etf"],
            opens["etf"],
            target,
            start=PROTOCOL["start"],
            cost_bp=10 * mult,
            cadence=cadence,
            threshold=threshold,
        )
        records.append({"name": name, "cost_multiplier": mult, **r.metrics})
        if mult == 1:
            results[name] = r
metrics = pd.DataFrame(records)
display(metrics[metrics.cost_multiplier.eq(1)])
annual = save_results(OUT, results, metrics)
decision = results["每月5pp阈值"].decisions
skipped = decision[~decision.executed]
display(
    Markdown(
        f"月度阈值组跳过 {skipped.date.nunique()} 个候选调仓日。下表为实际被跳过的提案，不是假定节省。"
    )
)
display(skipped.head(15))
display(decision[decision.executed].head(10))
display(results["每月5pp阈值"].trades.head(10))

# %% [markdown]
# ## 3. 毛收益、净收益、费用和偏离
# 四组 × 零／基础／双倍成本，共 12 次模拟。基础为单边 10 bp，双倍为 20 bp。
# 毛净 CAGR 差不等于简单把累计费用除以本金：费用会改变后续可投资本金。
# 下面同时给直接扣款和毛净差，并展示候选日偏离。日期窗口统一为 2007-01-03—2023-12-29。

# %%
curves(OUT, results, "01_equity", "同一动量规则：频率与阈值")
fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
for name, r in results.items():
    axes[0].plot(r.account.index, r.account.cost.cumsum(), label=name)
    d = r.decisions.drop_duplicates("date")
    axes[1].plot(d.date, d.max_gap, label=name, alpha=0.6)
axes[0].set(title="实际累计扣款", ylabel="USD")
axes[0].legend(ncol=2)
axes[1].set(title="候选调仓日最大权重偏离", ylabel="权重差")
axes[1].axhline(0.05, color="black", ls="--")
figure(OUT, "02_costs_drift")
costs = metrics.pivot(index="name", columns="cost_multiplier", values="cagr")
display(costs.rename(columns={0: "毛CAGR", 1: "基础净CAGR", 2: "双倍成本净CAGR"}))
display(annual)
fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
net_plot = metrics[metrics.cost_multiplier.eq(1)].set_index("name")
net_plot.annual_turnover.plot.bar(ax=axes[0], rot=0)
net_plot.rebalance_days.plot.bar(ax=axes[1], rot=0, color="tab:orange")
axes[0].set(title="双边年化换手", ylabel="倍 / 年", xlabel="")
axes[1].set(title="实际发生调仓的日期数（全评分期）", ylabel="天", xlabel="方案")
figure(OUT, "03_turnover_rebalances")

# %% [markdown]
# ## 4. 是否值得少交易
# 先在同频率内比较阈值，然后比较周与月。若净值变好，要拆成策略毛收益变化和执行成本变化。
# 本实验只有两档非零费用，最多指出结论在哪档改变，不能精确推断市场真实盈亏平衡价差。

# %%
net = metrics[metrics.cost_multiplier.eq(1)].set_index("name")
rows = []
for candidate, reference in [
    ("每月5pp阈值", "每月无阈值"),
    ("每周5pp阈值", "每周无阈值"),
    ("每月无阈值", "每周无阈值"),
]:
    a, b = net.loc[candidate], net.loc[reference]
    reduction = 1 - a.annual_turnover / b.annual_turnover
    delta = a.cagr - b.cagr
    rows.append(
        {
            "方案": candidate,
            "对照": reference,
            "换手降低_pct": reduction * 100,
            "净CAGR差_pp": delta * 100,
            "毛CAGR差_pp": (costs.loc[candidate, 0] - costs.loc[reference, 0]) * 100,
            "双倍成本CAGR差_pp": (costs.loc[candidate, 2] - costs.loc[reference, 2]) * 100,
            "费用节省_USD": b.cost_dollars - a.cost_dollars,
            "开发期判断": "支持成本效率目标"
            if reduction >= 0.2 and delta >= -0.005
            else "不支持预定成本效率目标",
            "最终有效性": "证据不足：留出未开放",
        }
    )
conclusion = pd.DataFrame(rows)
display(conclusion)
conclusion.to_csv(OUT / "conclusions.csv", index=False)
for r in rows:
    display(
        Markdown(
            f"- **{r['方案']} vs {r['对照']}**：换手降低 {r['换手降低_pct']:.1f}%，净 CAGR 差 {r['净CAGR差_pp']:+.2f} pp；{r['开发期判断']}。"
        )
    )
finish(
    OUT,
    PROTOCOL,
    inputs,
    len(records),
    [
        "research_playbooks/p03_rebalance_costs/playbook.py",
        "research_playbooks/p03_rebalance_costs/strategy.py",
    ],
)
