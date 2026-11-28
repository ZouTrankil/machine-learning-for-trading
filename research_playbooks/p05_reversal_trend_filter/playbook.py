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
# # P05：短期反转与长期趋势条件
# “跌多了再买”是否比直接跟随趋势更好？用 BTC 现货比较持有、SMA200、RSI 反转、RSI＋趋势条件，
# ETH 在相同较短窗口单列扩展。不把永续收益冒充现货，也不从亏损交易中删异常。
# 最终结论必须兼顾净收益、回撤、暴露和交易数；少于 20 笔完整交易标记交易层面证据不足。

# %%
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "16_strategy_simulation").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from research_playbooks.execution import round_trips, simulate
from research_playbooks.p05_reversal_trend_filter.strategy import PROTOCOL, targets
from research_playbooks.reporting import (
    begin,
    comparison,
    curves,
    daily_inputs,
    figure,
    finish,
    save_results,
)

OUT = begin("p05_reversal_trend_filter", PROTOCOL)

# %% [markdown]
# ## 1. 数据与准备
# BTC 2020—2023 预热＋研究，主评分 2021—2023。BTC／ETH 扩展均为 2022-06-01—2023-12-31。
# 每组使用同一窗口、成本、初始资本。日期是完整 UTC 日起点，OHLCV 来自 BINANCE 现货。
# 质量检查与价格标准化如下，没有前填。日线开盘成交仍是连续市场的零延迟近似。

# %%
prices, opens, clean, inputs = daily_inputs(OUT)
display(clean["btc"][["date", "open", "high", "low", "close", "volume"]].head(5))
cases = [
    ("BTC", "btc", PROTOCOL["btc_start"]),
    ("BTC共同窗口", "btc", PROTOCOL["extension_start"]),
    ("ETH共同窗口", "eth", PROTOCOL["extension_start"]),
]
all_targets, features = {}, {}
for group, asset, start in cases:
    all_targets[group], features[group] = targets(prices[asset], start)
display(features["BTC"].loc["2021-05-10":"2021-05-25"])

# %% [markdown]
# ## 2. RSI、趋势和持仓状态
# 复用第 16 章 VectorBT 示例的默认简单移动均值约定：RSI = 100−100/(1+14 日平均上涨/平均下跌)。
# 本版不是 Wilder 平滑 RSI；两者不能混称同一指标。连续上涨取 100，全平取 50。
# 无条件版：RSI<30 入场，RSI>70 退出。条件版额外要求收盘>SMA200；跌回均线下方立即触发退出，
# 下一根开盘执行。退出优先，不能同一根先退出又入场。评分起点账户为空，不继承此前假想交易。

# %%
fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
d = features["BTC"].loc["2021":"2023"]
axes[0].plot(d.index, d.close, label="BTC")
axes[0].plot(d.index, d.SMA200, label="SMA200")
axes[0].legend()
axes[0].set(title="现货价格与长期趋势", ylabel="USDT")
axes[1].plot(d.index, d.RSI14)
axes[1].axhline(30, color="green", ls="--")
axes[1].axhline(70, color="red", ls="--")
axes[1].set(title="14 日简单均值 RSI", ylabel="RSI")
for name in ["直接趋势", "RSI反转", "RSI加趋势条件"]:
    w = all_targets["BTC"][name].loc[d.index].iloc[:, 0]
    axes[2].plot(w.index, w, label=name, alpha=0.6)
axes[2].legend(ncol=3)
axes[2].set(title="次日开盘可执行持仓资格", ylabel="仓位")
figure(OUT, "01_rsi_signals")

# %% [markdown]
# ## 3. 四种策略、同一账户口径
# 每组初始 100,000 USDT，现金收益零、无杠杆。单边成本假设 15 bp，另跑零和双倍。
# 3 个市场窗口 × 4 条规则 × 3 个成本 = 36 次固定模拟，不搜索 RSI 参数。
# 空仓／全仓状态没有每天恢复部分权重的额外交易；末日开盘强制退出并计费。

# %%
results, records, trips = {}, [], {}
for group, asset, start in cases:
    for rule, target in all_targets[group].items():
        name = f"{group}/{rule}"
        for mult in [0, 1, 2]:
            r = simulate(
                prices[asset],
                opens[asset],
                target,
                start=start,
                annualization=365,
                cost_bp=15 * mult,
                cadence="daily",
            )
            records.append({"name": name, "cost_multiplier": mult, **r.metrics})
            if mult == 1:
                results[name] = r
                trips[name] = round_trips(r, prices[asset])
metrics = pd.DataFrame(records)
display(metrics[metrics.cost_multiplier.eq(1)])
annual = save_results(OUT, results, metrics)
trade_stats = []
for name, t in trips.items():
    t.to_csv(OUT / (name.replace("/", "__") + "_round_trips.csv"), index=False)
    trade_stats.append(
        {
            "name": name,
            "完整交易": len(t),
            "胜率": t.net_return.gt(0).mean(),
            "平均单笔净收益": t.net_return.mean(),
            "平均持有天数": t.days.mean(),
            "最差单笔": t.net_return.min(),
            "证据量": "不足20笔" if len(t) < 20 else "仍需留出验证",
        }
    )
stats = pd.DataFrame(trade_stats)
display(stats)
stats.to_csv(OUT / "trade_statistics.csv", index=False)
display(results["BTC/RSI反转"].trades.head(10))
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
for ax, rule in zip(axes, ["RSI反转", "RSI加趋势条件"], strict=True):
    observed = prices["btc"].loc["2021":].iloc[:, 0]
    ax.plot(observed.index, observed, label="BTC 现货收盘", alpha=0.7)
    trades = results[f"BTC/{rule}"].trades
    for positive, marker, label in [(True, "^", "买入"), (False, "v", "卖出（含期末平仓）")]:
        selected = trades[trades.signed_notional.gt(0).eq(positive)]
        ax.scatter(selected.date, selected.open, marker=marker, s=32, label=label)
    ax.set(title=f"{rule}：真实模拟成交点", ylabel="USDT")
    ax.legend(ncol=3, fontsize=8)
figure(OUT, "01b_executed_trades")

# %% [markdown]
# ## 4. 成功与失败交易都保留
# 从真实交易中各取收益最好和最差的一笔，仅用于解释路径，不用于筛选或修改规则。
# 路径终点为卖出开盘，不把卖出后的收盘计入持仓；MAE/MFE 只看日收盘与退出开盘，
# 不是逐笔或日内高低点极值。交易数很少的条件组应直接报告不足。

# %%
trade = trips["BTC/RSI反转"]
if len(trade):
    examples = trade.loc[[trade.net_return.idxmax(), trade.net_return.idxmin()]].drop_duplicates()
    display(examples)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, (_, row) in zip(axes, examples.iterrows(), strict=False):
        px = prices["btc"].iloc[:, 0]
        part = px[(px.index >= row.entry) & (px.index < row.exit)]
        entry = opens["btc"].loc[row.entry].iloc[0]
        exit_price = opens["btc"].loc[row.exit].iloc[0]
        ax.plot(part.index, part / entry - 1)
        ax.scatter([row.exit], [exit_price / entry - 1], marker="v")
        ax.set(
            title=f"{row.entry.date()} → {row.exit.date()}，单笔净收益 {row.net_return:.1%}",
            ylabel="相对入场价",
            xlabel="日期",
        )
        locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    figure(OUT, "02_success_failure")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for rule in ["RSI反转", "RSI加趋势条件"]:
    t = trips[f"BTC/{rule}"]
    if len(t):
        axes[0].hist(t.net_return, bins=12, alpha=0.5, label=rule)
        axes[1].hist(t.days, bins=12, alpha=0.5, label=rule)
axes[0].set(title="BTC 反转完整交易收益分布", xlabel="单笔净收益")
axes[0].legend()
axes[1].set(title="BTC 反转持仓时长", xlabel="自然日")
axes[1].legend()
figure(OUT, "03_trade_distribution")

# %% [markdown]
# ## 5. 净值、踏空与结论
# 基准和策略同一窗口，以净收益、回撤、暴露和成本比较。空仓期间上涨就是可能的踏空代价，
# 高胜率也可能被少数大亏损抵消。ETH 的短样本独立展示，不与 BTC 长窗口直接排名。

# %%
for group, asset, start in cases:
    curves(
        OUT,
        {k.split("/")[1]: v for k, v in results.items() if k.startswith(group + "/")},
        f"04_{group}",
        f"{group}：等待回落是否划算",
    )
display(annual)
display(metrics.pivot(index="name", columns="cost_multiplier", values="cagr"))
pairs = []
for group, asset, start in cases:
    pairs.extend(
        [
            (f"{group}/RSI反转", f"{group}/持有"),
            (f"{group}/RSI加趋势条件", f"{group}/RSI反转"),
            (f"{group}/RSI加趋势条件", f"{group}/直接趋势"),
        ]
    )
conclusion = comparison(metrics, pairs)
conclusion["方案交易数"] = conclusion["方案"].map({k: len(v) for k, v in trips.items()})
conclusion["交易证据"] = conclusion["方案交易数"].map(
    lambda n: "证据不足：少于20笔" if n < 20 else "仍需独立验证"
)
display(conclusion)
conclusion.to_csv(OUT / "conclusions.csv", index=False)
display(
    Markdown(
        "**最终判断：证据不足。**即使某组开发期指标更好，也不能忽略极少交易、现金暴露、日界执行近似和未打开的留出期。"
    )
)
finish(
    OUT,
    PROTOCOL,
    inputs,
    len(records),
    [
        "research_playbooks/p05_reversal_trend_filter/playbook.py",
        "research_playbooks/p05_reversal_trend_filter/strategy.py",
        "16_strategy_simulation/03_single_asset_vectorbt.py",
    ],
)
