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
# # P07：老雷 LEI 的两个策略——TQQQ 趋势与 Hi5 长期配置
# 一个专题、两条主线：能否机械复现？扣成本后改善了什么，付出了什么？
# 作者规则来自用户提供的视频摘要；本笔记复现明确部分，不冒充作者账户业绩。
# 按用户追加要求，另比较新版 Hi5 的 QQQ 代理、QQQ→QQQI 拼接和 QQQI 上市后共同区间。
# **本专题查看到 2026-10-30，是历史重建；2024 年后不再属于完全未见的市场时期。**
# 2026 年名单向历史回溯存在事后选择，不称样本外策略，也不反向改变 P01—P06 的原结果。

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
from research_playbooks.p07_lei_strategies.data import load_snapshot
from research_playbooks.p07_lei_strategies.strategy import (
    END,
    NEW,
    OLD,
    PROTOCOL,
    lrs_targets,
    simulate_hi5,
)
from research_playbooks.reporting import begin, figure, finish, save_results

OUT = begin("p07_lei_strategies", PROTOCOL)
LABELS = {
    "TQQQ_hold": "TQQQ 持有",
    "TQQQ_ndx200": "NDX200 → TQQQ/现金",
    "QQQ_hold": "QQQ 持有",
    "QQQ_ndx200": "NDX200 → QQQ/现金",
    "old_annual_dca": "原版：年再平衡+定投",
    "old_no_rebalance_dca": "原版：不再平衡+定投",
    "old_annual_lump": "原版：年再平衡/仅本金",
    "spy_same_dca": "SPY 相同定投",
    "new_qqq_long": "新版：全程QQQ",
    "new_splice_long": "新版：QQQ→QQQI拼接",
    "new_qqq_common": "共同区间：第五只QQQ",
    "new_qqqi_common": "共同区间：第五只QQQI",
    "new_splice_dip": "拼接版两笔逢跌",
    "new_qqq_dip_matched": "QQQ版同日期同金额入金",
}
display(
    Markdown((Path(__file__).parent / "sources.md").read_text())
    if "__file__" in globals()
    else Markdown((ROOT / "research_playbooks/p07_lei_strategies/sources.md").read_text())
)

# %% [markdown]
# ## 1. 数据从哪里来，实际有哪些
# QuestDB 正式表缺少目标基金；本专题使用独立 Yahoo 公开日线，全部基金与 NDX 同一来源。
# 默认离线读取，不调用远端、不自动抓最新。每次重跑核对 SHA256，并从保存的来源响应重建 Parquet。
# 日期按 America/New_York 交易日解释；未前填、未拼造基金成立前价格。
# Yahoo OHLC 已调整拆股，Adj Close 另含分红/分配调整，不重复处理拆股与分红。
# Adj Open = Open × Adj Close / Close 是总收益合成开盘价：适合规则研究，不是历史真实股份现金账本。

# %%
snapshot, daily, quality, manifest = load_snapshot()
display(quality)
display(daily[["date", "symbol", "open", "close", "adj_close", "dividend", "split_factor"]].head(8))
display(
    pd.Series(
        {
            "快照行数": len(daily),
            "删除行数": 0,
            "前填行数": 0,
            "快照字节": sum(p.stat().st_size for p in snapshot.iterdir()),
        }
    ).to_frame("数量")
)
quality.to_csv(OUT / "quality.csv", index=False)
prices = daily.pivot(index="date", columns="symbol", values="adj_close")
opens = daily.pivot(index="date", columns="symbol", values="adj_open")
raw = daily.pivot(index="date", columns="symbol", values="close")
volume = daily.pivot(index="date", columns="symbol", values="volume")


def ready(symbols, start):
    """只验收实际评分窗口，不把基金上市前的空白或零量当可交易行情。"""
    window = prices.loc[start:, symbols]
    if window.isna().any().any() or (volume.loc[start:, symbols] <= 0).any().any():
        raise ValueError("研究窗口有缺价或零成交量，不能继续假定成交")


ready(["TQQQ", "QQQ"], "2011-01-03")
ready(OLD + ["SPY"], "2013-01-02")
ready(NEW + ["QQQ"], "2018-01-02")
ready(NEW + ["QQQI", "QQQ"], "2024-01-30")
display(
    Markdown(
        "SPMO 的零成交量阶段截至 2017-11-24；新版长窗口固定从 2018 年首个交易日开始。"
        "IWY 的早期零量均在 2010 年及以前，不进入原版 2013 年起评分。"
    )
)

# %% [markdown]
# ## 2. 先把作者规则和研究假设分开
# - LRS：用底层纳斯达克100指数 NDX 的200日均线，不用 TQQQ 自己的均线。
#   前日收盘严格高于均线，次日开盘持有；否则持有零利息现金。不开期货，不虚构期权对冲。
# - 原版 Hi5：RSP/IWY/MOAT/PFF/VNQ 各20%，初始10万美元，次月起每月1000美元。
#   摘要没有给定月内/年内日期，本实验固定月初入金、1月首日再平衡。分红通过总收益价再投资。
# - 新版 Hi5：SPMO/SCHD/RSP/VNQ + 第五槽位，每年8月首日再平衡。
#   固定1000美元月投先隔离基金差异；随后另测“1%市值、逢跌最多两笔”的可机械化部分。
# - 主观第三笔、熊市额外投入、作者期货期权头寸均未复现。
# - 全部初始10万美元，0/10/20bp单边成本；最后一日开盘清仓含成本。费率为假设，基金管理费已体现在价格中。
# - 现金收益零、无税、不限制整股；使用合成总收益份额，不能将本结果当实盘验收。

# %% [markdown]
# ## 3. TQQQ：趋势过滤有没有改善风险收益？
# 比较 TQQQ 持有、NDX200→TQQQ/现金；并用 QQQ 的持有/同一过滤器区分杠杆与择时。
# 2011—2026-10-30 均有真实基金价格，不用“QQQ长期收益乘3”，不回填1928年模拟产品。
# 研究期避开基金上市初期，但不包含2008年金融危机；这是覆盖限制。

# %%
all_results, rows = {}, []
groups = {}
lrs_names = []
ndx = raw["^NDX"]
for symbol in ["TQQQ", "QQQ"]:
    px, op = prices.loc["2011-01-03":, [symbol]], opens.loc["2011-01-03":, [symbol]]
    target, diagnostics = lrs_targets(ndx, px.index, symbol)
    for label, weights, cadence in [("hold", target * 0 + 1, "hold"), ("ndx200", target, "daily")]:
        name = symbol + "_" + label
        lrs_names.append(name)
        for mult in [0, 1, 2]:
            r = simulate(
                px,
                op,
                weights,
                start="2011-01-03",
                cost_bp=10 * mult,
                cadence=cadence,
                end_exclusive=END,
            )
            rows.append(dict(group="LRS", name=name, cost_multiplier=mult, **r.metrics))
            if mult == 1:
                all_results[name] = r
groups["LRS"] = lrs_names
diagnostics.to_csv(OUT / "lrs_signals.csv")
display(
    pd.DataFrame(rows).query("cost_multiplier == 1")[
        ["name", "cagr", "max_drawdown", "sharpe", "mean_exposure"]
    ]
)
display(all_results["TQQQ_ndx200"].trades.head(8))
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
diagnostics.loc["2019":"2023", ["ndx_close", "sma200"]].plot(ax=axes[0])
axes[1].step(target.loc["2019":"2023"].index, target.loc["2019":"2023"].iloc[:, 0], where="post")
axes[0].set(title="底层 NDX 与200日均线：先有收盘信号，后有开盘仓位")
axes[1].set(ylabel="次日目标仓位", title="均线附近仍会反复进出，无法保证避开跳空")
figure(OUT, "01_lrs_signal")

# %% [markdown]
# ## 4. 原版 Hi5：组合分散、定投和再平衡分别起什么作用？
# 比较年再平衡+定投、不再平衡+定投、仅初始本金，以及相同入金的 SPY。
# 定投不是收益：账户市值减累计投入才是美元利润；TWR 用份额净值剔除外部入金，XIRR 反映资金实际到达时间。
# 每次入金发生在开盘，按入金前开盘净值增发份额，保留旧资金隔夜损益。
# 不用“期末账户/初始10万”的 CAGR 冒充投资回报。


# %%
def run_hi(group, name, **kwargs):
    for mult in [0, 1, 2]:
        r = simulate_hi5(prices, opens, cost_bp=10 * mult, **kwargs)
        rows.append(dict(group=group, name=name, cost_multiplier=mult, **r.metrics))
        if mult == 1:
            all_results[name] = r
    groups.setdefault(group, []).append(name)


run_hi("original", "old_annual_dca", start="2013-01-02", basket="old")
run_hi("original", "old_no_rebalance_dca", start="2013-01-02", basket="old", annual_month=None)
run_hi("original", "old_annual_lump", start="2013-01-02", basket="old", monthly=0)
run_hi("original", "spy_same_dca", start="2013-01-02", basket="SPY")
columns = [
    "name",
    "cagr",
    "max_drawdown",
    "sharpe",
    "final_equity",
    "paid_in",
    "investment_profit",
    "xirr",
]
display(pd.DataFrame(rows).query("group == 'original' and cost_multiplier == 1")[columns])
display(all_results["old_annual_dca"].trades.head(10))
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
a = all_results["old_annual_dca"].account
a[["equity", "paid_in", "investment_profit"]].rename(
    columns={"equity": "账户市值", "paid_in": "累计本金", "investment_profit": "投资利润"}
).plot(ax=axes[0])
all_results["old_no_rebalance_dca"].weights[OLD].iloc[:-1].plot.area(ax=axes[1], linewidth=0)
axes[0].set(title="原版：市值、累计本金、投资利润", ylabel="USD")
axes[1].set(title="不卖出再平衡时，权重会漂移", ylabel="资金占比")
figure(OUT, "02_cashflows_weights")

# %% [markdown]
# ## 5. 新版 Hi5：QQQ 能否替代 QQQI？
# QQQI 是含期权策略的现金流产品，QQQ 是普通纳指100敞口，两者不是同一种回报来源。
# 做三个明确口径：全程QQQ；成立前QQQ/2024-01-30开盘换QQQI；成立后的真实QQQI共同区间。
# 拼接时只卖出第五槽位QQQ并买入QQQI，支付两腿成本；其他四只不额外再平衡。
# 2018 年开始的两组均按当前名单回溯，不能解释成作者当时可实现的历史业绩。
# 固定每月1000美元入金的目的，是避免不同账户市值触发不同金额，污染基金对照。

# %%
run_hi("updated_long", "new_qqq_long", start="2018-01-02", basket="new_qqq", annual_month=8)
run_hi("updated_long", "new_splice_long", start="2018-01-02", basket="new_splice", annual_month=8)
run_hi("updated_common", "new_qqq_common", start="2024-02-01", basket="new_qqq", annual_month=8)
run_hi("updated_common", "new_qqqi_common", start="2024-02-01", basket="new_qqqi", annual_month=8)
display(
    pd.DataFrame(rows).query(
        "group.str.startswith('updated') and cost_multiplier == 1", engine="python"
    )[columns]
)
display(all_results["new_splice_long"].trades.query("reason == 'slot_switch'"))
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
common = prices.loc["2024-02-01":, ["QQQ", "QQQI"]]
(common / common.iloc[0]).plot(ax=axes[0])
for name in groups["updated_common"]:
    all_results[name].account.unit_nav.plot(ax=axes[1], label=LABELS[name])
axes[0].set(title="两只基金的分红再投资总收益（不是分红率）", ylabel="收盘归一化")
axes[1].set(title="其他四只不变：共同区间组合净值", ylabel="TWR净值")
axes[1].legend()
figure(OUT, "03_qqq_qqqi")

# %% [markdown]
# ## 6. 新版的逢跌买入：先说明机械化差异
# 使用前一日 RSP 的拆股调整收盘判断：当月首个单日跌≥1%，下一日开盘投入前日组合市值的1%。
# 若未触发，以第三个周五（遇休市取此前交易日）收盘作兜底、下一交易日开盘买。
# 首笔之后另一个信号日，若相对上月末跌≥5%，再买1%；每个信号月份最多两笔。
# 月末信号可在次月首日执行，但归属原信号月份。连续多日低于-5%不会每天追投。
# 作者说的“周五收盘前”与本研究的“下一日开盘”不同：只有日线，不能假装有收盘前已知的最终跌幅。
# 第三笔“人性之极”未定义，禁用；这部分只能称“机械化两笔近似版”。
# 为公平比较QQQ/QQQI，先用拼接版10bp账本生成入金路径，再把金额日期冻结用于双方及所有成本组。
# QQQ对照的每笔不再恰好等于它自身市值1%；它回答相同新增资金下的基金差异。

# %%
anchor = simulate_hi5(
    prices,
    opens,
    start="2018-01-02",
    basket="new_splice",
    annual_month=8,
    dip_rule=True,
    raw_rsp=raw["RSP"],
    cost_bp=10,
)
matched_flows = anchor.account.external_flow
matched_flows.to_csv(OUT / "matched_dip_cashflows.csv")
anchor.decisions.to_csv(OUT / "dip_rule_decisions.csv", index=False)
run_hi(
    "dip_matched",
    "new_splice_dip",
    start="2018-01-02",
    basket="new_splice",
    annual_month=8,
    external_flows=matched_flows,
)
run_hi(
    "dip_matched",
    "new_qqq_dip_matched",
    start="2018-01-02",
    basket="new_qqq",
    annual_month=8,
    external_flows=matched_flows,
)
np.testing.assert_allclose(
    anchor.account.equity, all_results["new_splice_dip"].account.equity, atol=1e-6
)
display(anchor.decisions.loc[anchor.decisions.external_flow.gt(0)].head(10))
display(pd.DataFrame(rows).query("group == 'dip_matched' and cost_multiplier == 1")[columns])
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
anchor.account.external_flow.groupby(anchor.account.index.year).sum().plot.bar(ax=axes[0])
anchor.decisions.loc[anchor.decisions.external_flow.gt(0), "flow_reason"].value_counts().plot.bar(
    ax=axes[1]
)
axes[0].set(title="1%市值规则的外部现金需求（2026仅至10月）", ylabel="USD", xlabel="年")
axes[1].set(title="首笔下跌 / 第三周五兜底 / 第二笔", ylabel="次数", xlabel="")
axes[1].tick_params(axis="x", labelrotation=20)
figure(OUT, "04_dip_cash_need")

# %% [markdown]
# ## 7. 净值、回撤、逐年与交易成本
# 上排净值已剔除入金，不把市值更大视为策略更好；LRS无外部入金，直接除以初始本金。
# 每个子图只比较相同时间窗口；跨子图的年化不用于策略排名。
# 最大回撤来自日终净值，无法反映所有日内风险；分红支付日、税、实盘成交与市场冲击未模拟。

# %%
metrics = pd.DataFrame(rows)
annual = save_results(OUT, all_results, metrics)
for group, names in groups.items():
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
    for name in names:
        account = all_results[name].account
        nav = account.unit_nav if "unit_nav" in account else account.equity / 100000
        axes[0].plot(account.index, nav, label=LABELS[name])
        axes[1].plot(account.index, account.drawdown, label=LABELS[name])
    axes[0].set(title=f"{group}：成本后净值", ylabel="净值")
    if group == "LRS":
        axes[0].set(yscale="log", ylabel="净值（对数刻度）")
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].set(title="已剔除外部入金的回撤", ylabel="回撤")
    figure(OUT, "05_" + group)
display(annual)
display(metrics.pivot(index="name", columns="cost_multiplier", values="cagr"))

# %% [markdown]
# ## 8. 根据实际结果回答问题
# 先验判断：LRS若降低TQQQ回撤，且相对持有年化损失不超过2个百分点，记为满足本窗口风险收益目标。
# Hi5不预设跑赢SPY；同时看收益与回撤。QQQI判断的是总回报/回撤权衡，不以分配率作投资收益。
# 这里的结果是描述性历史比较，不是显著性检验，也不是作者公布的业绩认证。

# %%
base = metrics.query("cost_multiplier == 1").set_index("name")
pairs = [
    ("LRS", "TQQQ_ndx200", "TQQQ_hold"),
    ("原版对SPY", "old_annual_dca", "spy_same_dca"),
    ("原版年再平衡", "old_annual_dca", "old_no_rebalance_dca"),
    ("新版长期拼接", "new_splice_long", "new_qqq_long"),
    ("新版共同区间", "new_qqqi_common", "new_qqq_common"),
    ("新版逢跌同入金", "new_splice_dip", "new_qqq_dip_matched"),
]
conclusions = []
for question, a, b in pairs:
    x, y = base.loc[a], base.loc[b]
    delta, dd = (x.cagr - y.cagr) * 100, (x.max_drawdown - y.max_drawdown) * 100
    conclusions.append(
        dict(
            question=question,
            candidate=a,
            baseline=b,
            cagr_delta_pp=delta,
            drawdown_improvement_pp=dd,
            sharpe_delta=x.sharpe - y.sharpe,
            status="本窗口降回撤且年化代价≤2pp"
            if dd > 0 and delta >= -2
            else "本窗口未同时满足降回撤与年化代价≤2pp",
            validity="历史重建，非独立验证",
        )
    )
conclusions = pd.DataFrame(conclusions)
conclusions.to_csv(OUT / "conclusions.csv", index=False)
display(conclusions)
lines = []
for name in [
    "TQQQ_hold",
    "TQQQ_ndx200",
    "old_annual_dca",
    "spy_same_dca",
    "new_qqq_long",
    "new_splice_long",
    "new_qqq_common",
    "new_qqqi_common",
]:
    v = base.loc[name]
    lines.append(
        f"- **{LABELS[name]}**：净TWR年化 {v.cagr:.2%}，最大回撤 {v.max_drawdown:.2%}，Sharpe {v.sharpe:.2f}。"
    )
display(Markdown("\n".join(lines)))
x, y = base.loc["TQQQ_ndx200"], base.loc["TQQQ_hold"]
old, spy = base.loc["old_annual_dca"], base.loc["spy_same_dca"]
qi, q = base.loc["new_qqqi_common"], base.loc["new_qqq_common"]
display(
    Markdown(
        f"**实际解读：**LRS相对TQQQ持有的年化差为 {(x.cagr - y.cagr) * 100:+.2f} 个百分点，"
        f"最大回撤改善 {(x.max_drawdown - y.max_drawdown) * 100:+.2f} 个百分点；"
        "趋势过滤不是免跌机制，仍须承受图中深度回撤。\n\n"
        f"原版Hi5相对同入金SPY年化差 {(old.cagr - spy.cagr) * 100:+.2f} 个百分点，"
        f"回撤改善 {(old.max_drawdown - spy.max_drawdown) * 100:+.2f} 个百分点。"
        "分散基金名称与增加投入，都不能自动证明风险收益更好。\n\n"
        f"共同区间把第五只QQQ换成QQQI，组合年化差 {(qi.cagr - q.cagr) * 100:+.2f} 个百分点，"
        f"回撤改善 {(qi.max_drawdown - q.max_drawdown) * 100:+.2f} 个百分点。"
        "长窗口最大回撤若相同，可能发生在QQQI成立前，不能据此说两基金风险相同。\n\n"
        f"原版定投累计本金 {old.paid_in:,.0f} 美元、期末市值 {old.final_equity:,.0f} 美元；"
        f"两笔1%市值方案累计本金 {base.loc['new_splice_dip', 'paid_in']:,.0f} 美元。"
        "后者资金需求会随账户扩大，不能把其更大市值直接解释为择时增益。"
    )
)
display(
    Markdown(
        "**不能复现的部分仍然没有答案：**作者主观判断、期货对冲和期权；"
        "1928年起的杠杆合成回测；第三笔主观逢跌买入。"
        "当前Hi5名单的历史重建也不能证明这份名单在公布前可被选中。"
    )
)

# %% [markdown]
# ## 9. 可复算证据与下一步
# 完整记录：输入/来源/代码哈希、冻结参数、质量检查、交易、现金、逐年收益、成本及结论。
# P01—P06运行结果保留，但本次查看过2024年后行情，今后不能称该时期完全独立未见。
# 实盘前仍需真实股数/支付日/税费账本、券商成交和资金对账；本专题没有下单。

# %%
finish(
    OUT,
    PROTOCOL,
    {"snapshot": snapshot.name, "files": manifest["files"]},
    len(rows) + 1,
    [
        "research_playbooks/p07_lei_strategies/" + s
        for s in ["data.py", "strategy.py", "playbook.py", "sources.md"]
    ],
    scope="historical_reconstruction",
    holdout_start=None,
)
display(
    Markdown(
        f"共 **{len(rows) + 1} 次固定模拟**（含一条生成匹配入金路径的基准）。无参数寻优；不能将零成本列选为实盘预期。"
    )
)
