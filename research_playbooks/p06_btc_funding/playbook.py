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
# # P06：BTC 资金费率与现货—永续组合
# 两个独立问题：A，已经结算的费率能否改善未来的现货交易？B，现货多头＋等量永续空头，
# 收到的资金费能否覆盖两腿费用与基差损益？A 不收资金费，B 不预测价格，两者不能相互替代。
# 本笔记只用开发期。缺少精确结算价格与历史保证金参数，B 明确是近似账本，不是账户清算验收。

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
from research_playbooks.p06_btc_funding.data import load
from research_playbooks.p06_btc_funding.strategy import (
    PROTOCOL,
    SOURCE,
    carry,
    event_study,
    funding_signal,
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

OUT = begin("p06_btc_funding", PROTOCOL)

# %% [markdown]
# ## 1. 输入：两份快照、四张专项表
# 现货日线和 SMA200 复用 P01；专项快照包含 BINANCE BTCUSDT 的现货／永续／标记价小时线和实际资金费。
# 时间均为 UTC，小时线时间是起点。费率为小数，0.0001=0.01%=1 bp；正费率下空头收款。
# 保留真实毫秒结算时间，不向下取整后提前当作已知信号。每个快照只下载 2024 年之前数据。

# %%
prices, opens, daily_clean, inputs = daily_inputs(OUT)
data, quality, gaps, snapshot, manifest = load()
inputs.update({"funding_snapshot": snapshot.name, "funding_files": manifest["files"]})
display(quality)
display(pd.DataFrame(manifest["wal_after"]))
display(data["btc_funding"][["funding_rate", "funding_interval_hours", "nominal_hour"]].head(10))
quality.to_csv(OUT / "hourly_quality.csv", index=False)
gaps.to_csv(OUT / "hourly_gaps.csv", index=False)

# %% [markdown]
# ## 2. 缺口、短 K 线与连接范围
# 实查现货缺 32 小时、另有 7 根提前收盘记录（其中 2 根零量）；标记价缺 192 小时。
# 采集项目 `docs/btc-data.md` 已说明官方文件的提前收盘记录保留原时间，不表示整小时完整。
# 本研究保留原行，但把这些短记录排除出可用小时价格；没有前填、回填或改写数据库。
# 永续成交小时线完整，可作明确标注的估值代理；它不是官方结算标记价。
# 资金费 4,383 次在本窗口均为 8 小时间隔，毫秒偏移最高不足 1 秒；这里不将 8 小时当永久交易所规则。

# %%
display(gaps.head(16))
spot = data["btc_spot_1h"]
display(
    spot.loc[
        ~spot.eligible_price,
        ["open_time", "close_time", "open", "close", "volume", "complete_hour"],
    ]
)
fig, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
gap_counts = (
    gaps.assign(month=gaps.timestamp.dt.to_period("M").astype(str))
    .groupby(["month", "table"])
    .size()
    .unstack(fill_value=0)
)
gap_counts.plot.bar(ax=ax)
ax.set(title="缺失或不可用小时：不补价", ylabel="小时数", xlabel="月份")
figure(OUT, "01_missing_hours")

# 只在 24 根小时价格都有效的日期核对聚合，不用不完整日伪造日线。
eligible = spot[spot.eligible_price]
aggregate = eligible.groupby(eligible.index.normalize()).agg(
    count=("open", "size"),
    open=("open", "first"),
    high=("high", "max"),
    low=("low", "min"),
    close=("close", "last"),
    volume=("volume", "sum"),
)
reference = daily_clean["btc"].set_index("date")
joined = aggregate.join(reference[["open", "high", "low", "close", "volume"]], rsuffix="_daily")
complete = joined[joined["count"].eq(24)]
price_error = max(
    float((complete[c] / complete[c + "_daily"] - 1).abs().max())
    for c in ["open", "high", "low", "close"]
)
assert price_error < 1e-7, "完整小时聚合与日线价格不一致"
volume_diff = (complete.volume - complete.volume_daily).abs().gt(1e-6)
display(
    pd.DataFrame(
        [
            {
                "小时输入日期": len(joined),
                "完整24根日期": len(complete),
                "不完整日期": len(joined) - len(complete),
                "OHLC最大相对差": price_error,
                "成交量不一致日期": int(volume_diff.sum()),
            }
        ]
    )
)
display(complete.loc[volume_diff, ["volume", "volume_daily"]])

# %% [markdown]
# ## 3. A：已结算费率与之后的收益
# 每次事件后下一整点才开始测量，再持有 8 小时；窗口不重叠，九个小时端点/中间价格都必须可用。
# 高于 1 bp、0—1 bp、非正费率分组在读取结果前固定。异常窗口按数据质量排除，并展示数量。
# 分组均值只是关系，不是可交易优势；相邻事件仍有时间相关性，下面按年份展示稳定性，不做独立样本显著性宣称。

# %%
events = event_study(data)
events.to_csv(OUT / "event_study.csv", index=False)
valid = events[events.valid]
display(
    pd.DataFrame(
        [
            {
                "原始事件": len(events),
                "有效8小时窗口": len(valid),
                "数据缺口或越过留出边界": int((~events.valid).sum()),
            }
        ]
    )
)
event_summary = valid.groupby(["year", "bucket"]).future_8h_return.agg(
    ["count", "mean", "median", "std"]
)
display(event_summary)
event_summary.to_csv(OUT / "event_groups.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
rate = data["btc_funding"].loc["2021":"2023", "funding_rate"]
axes[0].hist(rate * 10000, bins=70)
axes[0].set(title="真实结算费率分布", xlabel="每次结算 bp", ylabel="事件数")
groups = ["非正费率", "0至1bp", "高于1bp"]
axes[1].boxplot(
    [valid.loc[valid.bucket.eq(g), "future_8h_return"] for g in groups],
    tick_labels=groups,
    showfliers=False,
)
axes[1].set(title="事件后一小时起算的 8 小时收益", ylabel="价格收益（未扣成本）")
figure(OUT, "02_funding_events")

# %% [markdown]
# ## 4. A：真正能下单的固定对照
# 原 SMA200 现货趋势不变，额外要求最近已结算费率 ≤1 bp。每日开盘前至少留 1 小时信息缓冲，
# 不使用恰好在开盘时结算的新费率。现货账户没有任何资金费收入；只把已知费率当信号。
# 主窗口 2021—2023，单边 15 bp，另跑零和双倍成本，三条规则共九次模拟。

# %%
targets, known = funding_signal(prices["btc"], data["btc_funding"])
display(known.loc["2021-01-01":"2021-01-10"])
assert (known.loc["2021":, "observed_at"] <= known.loc["2021":].index - pd.Timedelta(hours=1)).all()
known.to_csv(OUT / "visible_funding.csv")
a_results, a_records = {}, []
for name, target in targets.items():
    for mult in [0, 1, 2]:
        r = simulate(
            prices["btc"],
            opens["btc"],
            target,
            start="2021-01-01",
            annualization=365,
            cost_bp=15 * mult,
            cadence="daily",
        )
        a_records.append({"name": name, "cost_multiplier": mult, **r.metrics})
        if mult == 1:
            a_results[name] = r
a_metrics = pd.DataFrame(a_records)
display(a_metrics[a_metrics.cost_multiplier.eq(1)])
curves(OUT, a_results, "03_signal_equity", "A：费率是否改善固定现货趋势")

# %% [markdown]
# ## 5. B：双腿持仓、资本和结算账本
# 初始 100,000 USDT：最多 40% 买现货，40% 设为初始保证金预算，20% 预留资金。
# 按 0.001 BTC 的假定步长向下取整，做空同量 USDT 永续；最小名义金额假设 10 USDT。
# 这些是研究假设，未冒充历史交易所规则。两腿数量固定，不把价格中性说成无风险。
#
# 2021-01-01 01:00 入场，避开 00:00 结算边界；2023-12-31 23:00 开盘退出。
# 现货单边成本 15 bp，永续 9 bp，均包含假定滑点。资本收益分母是全部 100,000，不只除以保证金。
# 非现货的全部资金作为可调入的抵押与预留，小时高价下按 1% 假定维持保证金做压力诊断；
# 未模拟真实保证金阶梯、转账延迟、逐笔清算或 ADL，因此不能给账户安全结论。
#
# 每次资金费复用现有 `FundingSettlementLedger`：现金变化 = −合约数量 × 估值价格 × 费率。
# 空头数量为负，正费率收款；保存每次事件和覆盖计数，不能重复结算。
# 基础方案所有事件统一用永续该小时 open 作价格代理；敏感性方案有标记价时用该小时 mark open，
# 缺失时明确标记回退到永续 open。两者都不是精确的毫秒结算价。

# %%
b_results, b_records = {}, []
for enabled, name in [(True, "双腿含资金费"), (False, "双腿不计资金费")]:
    for mult in [0, 1, 2]:
        r, hourly, settlements, coverage = carry(
            data, cost_multiplier=mult, include_funding=enabled
        )
        b_records.append({"name": name, "cost_multiplier": mult, **r.metrics})
        if mult == 1:
            b_results[name] = r
            hourly.to_parquet(OUT / f"{name}_hourly.parquet")
            settlements.to_parquet(OUT / f"{name}_settlements.parquet", index=False)
            if enabled:
                base_hourly, base_settlements, base_coverage = hourly, settlements, coverage
mixed, mixed_hourly, mixed_settlements, mixed_coverage = carry(data, use_available_mark=True)
b_results["双腿标记价混合敏感性"] = mixed
b_records.append({"name": "双腿标记价混合敏感性", "cost_multiplier": 1, **mixed.metrics})
mixed_settlements.to_parquet(OUT / "mixed_price_settlements.parquet", index=False)
b_metrics = pd.DataFrame(b_records)
display(b_metrics[b_metrics.cost_multiplier.eq(1)])
display(pd.Series(base_coverage, name="原结算模块覆盖核对").to_frame())
display(base_settlements.head(8))
display(b_results["双腿含资金费"].trades)

# %% [markdown]
# ## 6. B：价格、资金费、成本和资金占用
# 缺失现货小时估值保留 NaN，持仓没有被抹去；资金费仍按全部真实事件记账。
# 每日 23 点的有效现货／永续估值完整，才计算日收益。最后一天在 23 点开盘平仓，其他日按 23 点小时收盘估值。
# 所以日终回撤可能漏掉小时内风险；小时压力诊断也不能替代逐笔清算。现金对照收益为零。

# %%
curves(OUT, b_results, "04_carry_equity", "B：含费与不含费双腿，全部资本收益")
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
daily = base_hourly[base_hourly.index.hour == 23]
for field in ["spot_pnl", "perp_pnl", "funding_pnl", "cost_cumulative"]:
    axes[0].plot(daily.index, daily[field], label=field)
axes[0].set(title="损益分解：大额方向损益互抵后才看资金费", ylabel="USDT")
axes[0].legend(ncol=2)
axes[1].plot(daily.index, daily.spot_pnl + daily.perp_pnl, label="两腿价格损益合计")
axes[1].plot(daily.index, daily.funding_pnl, label="资金费累计")
axes[1].plot(daily.index, daily.cost_cumulative, label="成本累计")
axes[1].set(ylabel="USDT")
axes[1].legend()
figure(OUT, "05_pnl_attribution")
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
axes[0].plot(base_hourly.index, base_hourly.dollar_residual)
axes[0].set(title="等量两腿的美元估值残差（来自基差）", ylabel="USDT")
axes[1].plot(base_hourly.index, base_hourly.stress_margin_headroom)
axes[1].axhline(0, color="red", ls="--")
axes[1].set(title="全部预留可调入假设下的小时高价保证金压力余量", ylabel="USDT")
figure(OUT, "06_exposure_collateral")
display(base_hourly[base_hourly.spot_price_missing].head(10))

# %% [markdown]
# ## 7. 两个问题分别下结论
# A 先看费率过滤相对同一趋势基线的净增量；分组相关不算收益证明。
# B 核对四项之和：现货损益＋永续损益＋资金费−全部成本＝账户净利润。
# 收款为正但资本收益很低、或抵押压力不通过，都不能包装成理想套利。
# 精确结算价和交易所历史保证金规则仍缺失，因此 B 只能是近似开发研究。

# %%
all_results = {
    **{"A/" + k: v for k, v in a_results.items()},
    **{"B/" + k: v for k, v in b_results.items()},
}
all_metrics = pd.concat(
    [a_metrics.assign(name="A/" + a_metrics.name), b_metrics.assign(name="B/" + b_metrics.name)],
    ignore_index=True,
)
annual = save_results(OUT, all_results, all_metrics)
display(annual)
display(a_metrics.pivot(index="name", columns="cost_multiplier", values="cagr"))
display(b_metrics.pivot(index="name", columns="cost_multiplier", values="cagr"))
a_conclusion = comparison(a_metrics, [("趋势加已结算费率过滤", "现货趋势")])
display(a_conclusion)
base = b_results["双腿含资金费"].metrics
neutral = b_results["双腿不计资金费"].metrics
display(
    Markdown(
        f"**B 近似账本：**资金费 {base['funding_pnl']:,.2f} USDT，价格损益合计 {base['spot_pnl'] + base['perp_pnl']:,.2f}，"
        f"全部成本 {base['cost_dollars']:,.2f}，净利润 {base['net_profit']:,.2f}；全资本 CAGR {base['cagr']:.2%}。"
        f"假定压力余量最低 {base['min_stress_headroom']:,.2f} USDT，触线小时 {base['stress_breaches']}。"
    )
)
display(
    Markdown(
        f"标记价混合代理相对统一永续代理的资金费差为 {mixed.metrics['funding_pnl'] - base['funding_pnl']:+.2f} USDT；"
        f"{mixed.metrics['price_proxy_mark_events']} 次用小时标记价，其余回退。该差值不是精确结算误差的上界。"
    )
)
conclusions = a_conclusion.assign(实验="A")
b_conclusion = pd.DataFrame(
    [
        {
            "实验": "B",
            "方案": "双腿含资金费",
            "对照": "现金0收益 / 双腿不计资金费",
            "CAGR差_pp": base["cagr"] * 100,
            "回撤改善_pp": np.nan,
            "Sharpe差": np.nan,
            "开发期判断": "近似模型内收入覆盖费用"
            if base["net_profit"] > 0 and base["stress_breaches"] == 0
            else "近似模型未通过收益或资本压力目标",
            "最终有效性": "证据不足：精确结算价/保证金规则及留出未验收",
        }
    ]
)
conclusions = pd.concat([conclusions, b_conclusion], ignore_index=True)
display(conclusions)
conclusions.to_csv(OUT / "conclusions.csv", index=False)
finish(
    OUT,
    PROTOCOL,
    inputs,
    len(a_records) + len(b_records),
    [
        "research_playbooks/p06_btc_funding/playbook.py",
        "research_playbooks/p06_btc_funding/data.py",
        "research_playbooks/p06_btc_funding/strategy.py",
        SOURCE,
    ],
)
