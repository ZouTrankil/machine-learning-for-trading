# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: ML4T Playbooks (Python 3.14)
#     language: python
#     name: ml4t-playbooks
# ---

# %% [markdown]
# # P01：趋势与动量——从实库快照到开发期结果
#
# **问题：**五只 ETF 的简单轮动，能否用可接受的收益代价降低回撤？
# 风险调整排名比普通涨幅排名多提供了什么？BTC／ETH 的长期均线能否减少大跌暴露？
#
# 本笔记是研究过程，不是已验证的投资建议。参数固定为 126 日动量、前两只、200 日均线；
# 不按结果搜索赢家。**2024 年起行情未下载、未参与本次研究，最终结论为证据不足。**
# 需要等六份任务方案冻结后，另行执行共同留出评价。
#
# 完整任务、字段含义与运行方法见同目录 `01_trend_momentum.md`、`README.md`。
# 以下可从新内核逐格运行，也可作为 Python 脚本运行；默认只读取本地验收快照。

# %%
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "16_strategy_simulation").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib import font_manager

from research_playbooks.p01_trend_momentum.data import SYMBOLS, digest, load_snapshot, validate
from research_playbooks.p01_trend_momentum.strategy import (
    PROTOCOL,
    executable_weights,
    features,
    run,
    summarize,
)

for font_name in ["PingFang SC", "Arial Unicode MS", "Noto Sans CJK SC", "Microsoft YaHei"]:
    if any(f.name == font_name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [font_name]
        break
plt.rcParams.update(
    {
        "axes.unicode_minus": False,
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.2,
        "font.size": 10,
    }
)
pd.set_option("display.max_columns", 15)
pd.set_option("display.width", 150)
pd.set_option("display.float_format", "{:.4f}".format)

selected = Path(os.environ["P01_SNAPSHOT"]) if os.getenv("P01_SNAPSHOT") else None
snapshot, raw, manifest = load_snapshot(selected)
snapshot_id = snapshot.name
run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
OUT = ROOT / "research_playbooks" / "p01_trend_momentum" / "output" / "runs" / run_id
OUT.mkdir(parents=True, exist_ok=False)


def show_figure(name):
    plt.gcf().savefig(OUT / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()
    plt.close()


display(Markdown(f"**快照：** `{snapshot_id}`；范围：开发期；输入 SHA256 已核对。"))
display(pd.DataFrame(manifest["wal_after"]))
display(pd.Series(PROTOCOL, name="冻结协议").to_frame())

# %% [markdown]
# ## 1. 数据是什么，进入研究前查了什么
#
# ETF 来自 `us_equity_daily`／TIINGO，五只均以 USD 计价；`trade_date` 是纽约交易日标签，
# 存为 UTC 零点，不能先转纽约时区再取日期。交易日使用 XNYS 日历。
# BTC 来自 `btc_spot_1d`，ETH 来自 `crypto_ohlcv`；均为 BINANCE、SPOT、USDT、1440 分钟，
# 时间表示 UTC 日起点。ETH 扩展单列，不能拿较短样本与 BTC 主实验直接比高低。
#
# 清洗仅做字段映射、日期标准化、排序；不前填、不删暴跌、不把零成交伪造成交易。
# 缺交易日、重复键、非正价格、OHLC 错位、非有限值、复权 OHLC 因子不一致都会中止。
# WAL 检查来自快照读取前后，不代表每次离线运行时数据库的最新状态。

# %%
clean, reports = {}, []
for name, frame in raw.items():
    clean[name], report = validate(frame, name)
    reports.append(report)
quality = pd.concat(reports, ignore_index=True)
display(quality)
display(
    pd.DataFrame(
        [
            {"数据": k, "原始行数": len(raw[k]), "标准化后": len(v), "删除": 0, "前填": 0}
            for k, v in clean.items()
        ]
    )
)
display(
    raw["etf"]
    .loc[:, ["trade_date", "symbol", "open", "close", "adj_open", "adj_close", "dividend"]]
    .head(10)
)
display(raw["btc"].head(3))
quality.to_csv(OUT / "quality.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 3))
coverage = pd.concat({k: d.groupby(d.date.dt.year).size() for k, d in clean.items()}, axis=1)
coverage.plot.bar(ax=ax)
ax.set(title="逐年输入行数：ETF 每个交易日 5 行，加密每日 1 行", ylabel="行数", xlabel="开发年份")
show_figure("01_coverage")

# %% [markdown]
# ## 2. 复权、公司行动与清洗后价格
#
# ETF 使用同口径 `adj_open` 成交、`adj_close` 估值和生成信号。
# 这是**总收益合成份额**实验，允许小数份额；不是原始股数加实际分红到账的现金账本。
# 分红已进入复权收益，不能再加一次。原始 OHLC 用于质量核对与展示。
# 当前供应商的复权基准不等于历史当时版本；本实验不使用绝对价格筛选或成交量容量推断。
#
# 对本批没有拆股的 ETF，实查复权因子变动符合 `1 + 当日分红/当日收盘`，即收盘再投资约定。
# 下面同时展示另一种前收盘因子的差异；匹配公式的残差超过 1 bp 要求解释并中止。
# 当前复权开盘价也包含该日收盘再投资因子，除息日开盘交易的现金分配只是合成近似，
# 不能据此声称逐笔真实可交易；后续实盘验证需要原始股数、分红权益和支付日账本。
# 本检查只验证库内一致性，不等于外部独立验证分红史。
# 超过 20% 的日涨跌保留并展示，极端行情本来就是趋势规则要面对的情况。

# %%
etf = clean["etf"].copy()
action_checks = []
for symbol, part in etf.groupby("symbol"):
    part = part.sort_values("date")
    factor = part.adj_close / part.close
    implied = factor / factor.shift(1)
    expected = 1 + part.dividend / part.close
    alternative = part.close.shift(1) / (part.close.shift(1) - part.dividend)
    residual = (implied - expected).abs()
    assert part.split_factor.eq(1).all(), "本版仅验收无拆股的五 ETF；出现拆股须扩展行动公式"
    assert residual.max() <= 0.0001, "复权与行动残差超过 1 bp"
    action_checks.append(
        {
            "symbol": symbol,
            "收盘再投资最大残差_bp": residual.max() * 10000,
            "前收盘因子最大残差_bp": (implied - alternative).abs().max() * 10000,
        }
    )
display(pd.DataFrame(action_checks))
display(
    etf.loc[
        etf.dividend.ne(0), ["date", "symbol", "close", "adj_close", "dividend", "split_factor"]
    ].tail(10)
)

prices = etf.pivot(index="date", columns="symbol", values="adj_close")[SYMBOLS]
opens = etf.pivot(index="date", columns="symbol", values="adj_open")[SYMBOLS]
crypto_prices = {
    k: clean[k].set_index("date").pivot(columns="symbol", values="close") for k in ["btc", "eth"]
}
crypto_opens = {
    k: clean[k].set_index("date").pivot(columns="symbol", values="open") for k in ["btc", "eth"]
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
spy = etf[etf.symbol.eq("SPY")].set_index("date")
(spy[["close", "adj_close"]] / spy[["close", "adj_close"]].iloc[0]).plot(ax=axes[0])
axes[0].set(title="SPY 原始价格与含分红复权序列", ylabel="起点 = 1", xlabel="")
(prices / prices.iloc[0]).plot(ax=axes[1])
axes[1].set(title="五 ETF 归一化总收益（开发期）", ylabel="起点 = 1", xlabel="")
show_figure("02_adjustment_prices")

extreme = []
for name, frame in {"etf": prices, **crypto_prices}.items():
    moves = frame.pct_change(fill_method=None).stack()
    extreme.append(moves[moves.abs().gt(0.2)].rename("return").reset_index().assign(market=name))
display(pd.concat(extreme, ignore_index=True))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
prices.pct_change(fill_method=None).plot.hist(bins=90, alpha=0.45, ax=axes[0])
axes[0].set(title="ETF 日收益分布", xlabel="日收益", ylabel="频数")
(prices.pct_change(fill_method=None).rolling(63).std() * np.sqrt(252)).plot(ax=axes[1])
axes[1].set(title="63 日滚动年化波动", xlabel="", ylabel="年化波动")
show_figure("03_returns_volatility")

# %% [markdown]
# ## 3. 从历史价格得到信号
#
# `动量 = P[t]/P[t-126]-1`；`风险调整动量 = 动量/(126 日日收益标准差 × √252)`。
# 前两名各占 50%；过滤版只在该资产收盘高于 200 日均线时保留它的 50%，否则留现金，
# 不顺延到第三名。平分按 SPY、QQQ、IWM、TLT、GLD 顺序处理。
# BTC／ETH 为收盘高于 SMA200 则全仓，否则现金；只在状态变化时交易。
#
# `t 收盘 → 计算信号 → t+1 开盘成交 → t+1 收盘估值`。
# 加密两根日线边界几乎重合，次日 open 是零延迟近似；15 bp 成本只作假设，
# 不能证明真实下单能成交。实盘前需另做延迟与小时级执行检验。

# %%
feat = features(prices)
for name, frame in feat.items():
    frame.to_parquet(OUT / f"etf_feature_{name}.parquet")
sample_dates = prices.loc["2023-10-25":"2023-11-03"].index
display(
    pd.DataFrame(
        {
            "SPY复权收盘": prices.SPY,
            "126日动量": feat["momentum"].SPY,
            "风险调整动量": feat["risk_adjusted"].SPY,
            "200日均线": feat["sma"].SPY,
        }
    ).loc[sample_dates]
)
display(
    pd.DataFrame(
        {"有效动量天数": feat["momentum"].notna().sum(), "有效均线天数": feat["sma"].notna().sum()}
    )
)
# 同一个真实月末：五只资产从排名、趋势资格到次日开盘目标。
signal_day, execution_day = pd.Timestamp("2023-10-31"), pd.Timestamp("2023-11-01")
display(
    pd.DataFrame(
        {
            "信号日": signal_day.date(),
            "成交日": execution_day.date(),
            "126日动量": feat["momentum"].loc[signal_day],
            "排名": feat["momentum"].loc[signal_day].rank(ascending=False, method="first"),
            "收盘高于SMA200": prices.loc[signal_day] > feat["sma"].loc[signal_day],
            "普通动量目标": executable_weights(prices, "momentum").loc[execution_day],
            "过滤后目标": executable_weights(prices, "filtered").loc[execution_day],
        }
    )
)
month_last = prices.index[~prices.index.to_period("M").duplicated(keep="last")]
ranks = feat["momentum"].rank(axis=1, ascending=False, method="first").loc[month_last].loc["2019":]
fig, ax = plt.subplots(figsize=(12, 3))
im = ax.imshow(ranks.T, aspect="auto", cmap="viridis_r", vmin=1, vmax=5)
ax.set_yticks(range(5), labels=SYMBOLS)
ax.set_xticks(range(0, len(ranks), 6), labels=ranks.index[::6].strftime("%Y-%m"))
ax.set(title="月末普通动量排名（仅展示开发期最后五年）")
fig.colorbar(im, ax=ax, label="排名")
show_figure("04_momentum_ranks")

# %% [markdown]
# ## 4. 固定实验协议并运行
#
# ETF 主评分期 2007-01-03 至 2023-12-29；BTC 2021-01-01 至 2023-12-31。
# ETH 与 BTC 的共同扩展窗口为 2022-06-01 至 2023-12-31，保证之前各有至少 200 个预热日。
# 每个账户初始 100,000（ETF 为 USD，加密为 USDT；不假定两者兑换无风险），无杠杆、现金零收益。
# ETF 单边手续费假设 5 bp + 滑点 5 bp；加密 10 bp + 5 bp。0／1／2 倍成本共 33 次固定模拟。
#
# 月末信号在次交易日开盘执行；初始建仓读取前一日信号。
# 所有账户在预先固定的开发期末日开盘清仓，计入终止成本，不包含末日开盘后的行情收益。
# 持有基准仅开仓／清仓，ETF 等权每月恢复等权。
#
# 优先目标：最大回撤降低，且 CAGR 代价不超过 2 个百分点／年；Sharpe 改善为辅助目标。
# 该阈值是研究选择，不是统计显著性。ETF 用同池等权为主对照，SPY 为市场参照。
# 年化 ETF 252、加密 365；Sharpe 无风险收益为零；CAGR 按交易日数折年。

# %%
experiments = []
for rule in ["equal", "spy", "momentum", "risk_adjusted", "filtered"]:
    experiments.append(
        ("ETF", rule, prices, opens, PROTOCOL["etf_start"], 252, PROTOCOL["etf_cost_bp"])
    )
for rule in ["hold", "sma"]:
    experiments.append(
        (
            "BTC",
            rule,
            crypto_prices["btc"],
            crypto_opens["btc"],
            PROTOCOL["btc_start"],
            365,
            PROTOCOL["crypto_cost_bp"],
        )
    )
for asset in ["btc", "eth"]:
    for rule in ["hold", "sma"]:
        experiments.append(
            (
                asset.upper() + "_共同窗口",
                rule,
                crypto_prices[asset],
                crypto_opens[asset],
                PROTOCOL["extension_start"],
                365,
                PROTOCOL["crypto_cost_bp"],
            )
        )
results, trade_books, weight_books, cash_books, records = {}, {}, {}, {}, []
for group, rule, px, op, start, annualization, fee in experiments:
    for multiplier in PROTOCOL["cost_multipliers"]:
        result, trades, weights, cash = run(px, op, rule, start, fee * multiplier)
        records.append(
            {
                "group": group,
                "rule": rule,
                "cost_multiplier": multiplier,
                "cost_bp": fee * multiplier,
                **summarize(result, trades, weights, annualization),
            }
        )
        if multiplier == 1:
            key = f"{group}/{rule}"
            results[key], trade_books[key], weight_books[key], cash_books[key] = (
                result,
                trades,
                weights,
                cash,
            )
metrics = pd.DataFrame(records)
metrics.to_csv(OUT / "metrics_all_costs.csv", index=False)
net = metrics[metrics.cost_multiplier.eq(1)].set_index(["group", "rule"])
display(
    net[
        [
            "cagr",
            "vol",
            "max_drawdown",
            "sharpe",
            "annual_turnover_two_sided",
            "trade_legs",
            "cost_dollars",
            "mean_exposure",
            "mean_cash",
        ]
    ]
)

# %% [markdown]
# ## 5. 成交与账户抽查
#
# 下表的 `synthetic_units_delta` 是复权合成份额；正值买入，负值卖出。
# `cash_after_day` 为当日全部成交后现金，按日显示相同值，不是每笔成交后的现金。
# 模拟器先卖后买，买入按扣费后的可用现金缩放，不透支。
# 每次运行都会用“前日份额 + 当日份额变化”独立重建成交金额、费用、现金、收盘权益。
# `terminal=True` 是协议终止清仓，不是均线发出了卖出信号。

# %%
display(trade_books["ETF/filtered"].head(12))
display(trade_books["BTC/sma"].tail(8))
fig, axes = plt.subplots(2, 1, figsize=(12, 6), layout="constrained")
w = weight_books["ETF/filtered"]
# 卖空限制先校验；只在图形中截去浮点运算产生的约 1e-17 负尾差。
assert w.min().min() >= -1e-12
assert (1 - w.sum(axis=1)).min() >= -1e-12
w.assign(现金=1 - w.sum(axis=1)).clip(lower=0).plot.area(ax=axes[0], linewidth=0, stacked=True)
axes[0].set(title="ETF 动量＋均线：收盘实际持仓（价格漂移后）", ylabel="权重", xlabel="")
btc_px = crypto_prices["btc"].iloc[:, 0]
axes[1].plot(btc_px.index.to_pydatetime(), btc_px.to_numpy(), label="BTC 收盘")
axes[1].plot(btc_px.index.to_pydatetime(), btc_px.rolling(200).mean().to_numpy(), label="SMA200")
t = trade_books["BTC/sma"]
for mask, marker, label in [
    (t.signed_notional.gt(0), "^", "买入"),
    (t.signed_notional.lt(0), "v", "卖出"),
]:
    axes[1].scatter(
        pd.DatetimeIndex(t.loc[mask, "date"]).to_pydatetime(),
        t.loc[mask, "open_price"],
        marker=marker,
        s=20,
        label=label,
    )
axes[1].set(title="BTC 信号后的成交点（末点含终止清仓）", ylabel="USDT", xlabel="")
axes[1].legend(ncol=4)
show_figure("05_weights_trades")

# %% [markdown]
# ## 6. 净值、回撤、逐年表现与成本
#
# 曲线包含首次开仓和最终清仓成本。回撤从初始 100,000 起计，避免忽略首日损失。
# 逐年收益由每日账户收益连乘得到；2022 年共同窗口仅从 6 月起，不是完整自然年。
# 毛收益（0 倍成本）与净收益使用同一规则重新模拟，费用会改变后续可投资本金。

# %%
for group in ["ETF", "BTC", "BTC_共同窗口", "ETH_共同窗口"]:
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    for key, result in results.items():
        if key.split("/")[0] != group:
            continue
        curve = result.equity / PROTOCOL["initial_cash"]
        curve.plot(ax=axes[0], label=key.split("/")[1])
        peaks = curve.cummax().clip(lower=1)
        (curve / peaks - 1).plot(ax=axes[1], label=key.split("/")[1])
    axes[0].set(title=f"{group} 开发期扣费净值", ylabel="初始资本 = 1", xlabel="")
    axes[1].set(title="从初始资本起计的回撤", ylabel="回撤", xlabel="")
    axes[0].legend(ncol=3)
    show_figure(f"06_equity_{group}")

annual = pd.DataFrame(
    {key: (1 + r.returns).groupby(r.returns.index.year).prod() - 1 for key, r in results.items()}
)
display(annual)
annual.to_csv(OUT / "annual_returns.csv")
display(
    metrics.pivot(index=["group", "rule"], columns="cost_multiplier", values="cagr").rename(
        columns={0: "毛CAGR", 1: "净CAGR", 2: "双倍成本CAGR"}
    )
)
fig, ax = plt.subplots(figsize=(12, 4))
annual[[c for c in annual if c.startswith("ETF/")]].plot.bar(ax=ax)
ax.set(title="ETF 分年净收益：检查是否只靠少数年份", ylabel="收益", xlabel="年份")
ax.legend(ncol=3, fontsize=8)
show_figure("07_annual_etf")

# %% [markdown]
# ## 7. 假设得到了什么证据
#
# 下表自动计算对照差值。正的回撤改善表示最大亏损幅度变小。
# “满足目标”要求回撤下降且 CAGR 损失 ≤ 2 个百分点；辅助列单独报告 Sharpe，
# 不把低暴露自动解释为择时能力。逐年胜出数只是描述，不是独立样本显著性检验。
# 失败年份、现金比例与成本一起读；在开发期看过这些结果后不能据此改写留出目标。

# %%
pairs = [
    ("ETF", "momentum", "equal"),
    ("ETF", "risk_adjusted", "momentum"),
    ("ETF", "filtered", "momentum"),
    ("BTC", "sma", "hold"),
    ("BTC_共同窗口", "sma", "hold"),
    ("ETH_共同窗口", "sma", "hold"),
]
comparisons = []
for group, candidate, reference in pairs:
    a, b = net.loc[(group, candidate)], net.loc[(group, reference)]
    change, drawdown = a.cagr - b.cagr, a.max_drawdown - b.max_drawdown
    paired = (annual[f"{group}/{candidate}"] - annual[f"{group}/{reference}"]).dropna()
    supported = drawdown > 0 and change >= -0.02
    status = (
        "支持开发期目标"
        if supported
        else ("部分支持：降回撤但收益代价超限" if drawdown > 0 else "不支持开发期目标")
    )
    comparisons.append(
        {
            "group": group,
            "candidate": candidate,
            "reference": reference,
            "CAGR差_pp": change * 100,
            "回撤改善_pp": drawdown * 100,
            "Sharpe差": a.sharpe - b.sharpe,
            "开发期判断": status,
            "胜出年份数": int(paired.gt(0).sum()),
            "配对年份数": len(paired),
            "最差相对年份": int(paired.idxmin()),
            "该年收益差_pp": paired.min() * 100,
            "最终结论": "证据不足：留出期未开封",
        }
    )
comparison = pd.DataFrame(comparisons)
display(comparison)
comparison.to_csv(OUT / "comparisons.csv", index=False)
for row in comparisons:
    display(
        Markdown(
            f"- **{row['group']} {row['candidate']} vs {row['reference']}**："
            f"{row['开发期判断']}；CAGR 差 {row['CAGR差_pp']:+.2f} pp，"
            f"回撤改善 {row['回撤改善_pp']:+.2f} pp，Sharpe 差 {row['Sharpe差']:+.2f}。"
        )
    )

# %% [markdown]
# ## 8. 保存研究记录与边界
#
# 当前冻结规则共 11 个账户、每个 3 个成本情景，合计 33 次模拟；没有参数寻优或隐藏尝试。
# 这里的固定规则没有训练／预测血缘，沿用第 16 章的结果文件方式；不伪造 ML prediction ID
# 写入案例训练注册表。每次运行单独保存输入哈希、协议、源码哈希、Git 状态、环境版本、交易和结果。
#
# **最终结论统一为证据不足。**这是开发期的机制检验，仍有 ETF 事后资产池选择、供应商当前复权版本、
# 简化成交和现金收益、USDT 计价风险、ETH 样本短等限制。下一步复用快照推进 P02—P06，
# 冻结全部方案后再打开留出期；不根据这里的收益选新参数。

# %%
for key, result in results.items():
    name = key.replace("/", "__")
    pd.DataFrame(
        {
            "equity": result.equity,
            "return": result.returns,
            "cash": cash_books[key],
            "trades_dollar": result.trades_dollar,
        }
    ).to_parquet(OUT / f"{name}_account.parquet")
    trade_books[key].to_parquet(OUT / f"{name}_trades.parquet", index=False)
    weight_books[key].to_parquet(OUT / f"{name}_weights.parquet")
for group, rule, px, op, start, annualization, fee in experiments:
    # 保存每日可见资格供后续任务复用；ETF 实际调仓仍只在协议日期。
    target = executable_weights(px, rule).loc[px.index >= pd.Timestamp(start)].copy()
    target.iloc[-1] = 0.0
    target.to_parquet(OUT / f"{group}__{rule}_executable_targets.parquet")
sources = [
    "research_playbooks/p01_trend_momentum/playbook.py",
    "research_playbooks/p01_trend_momentum/strategy.py",
    "research_playbooks/p01_trend_momentum/data.py",
    "research_playbooks/questdb_source.py",
    "16_strategy_simulation/_etf_baseline.py",
    "utils/data_quality.py",
    "envs/playbooks/uv.lock",
]
record = {
    "run_id": run_id,
    "scope": "development_only",
    "snapshot_id": snapshot_id,
    "inputs": manifest["files"],
    "protocol": PROTOCOL,
    "simulation_count": len(metrics),
    "source_sha256": {s: digest(ROOT / s) for s in sources},
    "git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    "git_status": subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).splitlines(),
    "python": platform.python_version(),
    "packages": {
        p: importlib.metadata.version(p)
        for p in ["pandas", "numpy", "exchange-calendars", "ml4t-diagnostic", "matplotlib"]
    },
    "artifacts": {p.name: digest(p) for p in sorted(OUT.iterdir()) if p.is_file()},
}
(OUT / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
display(
    Markdown(
        f"结果保存于 `{OUT.relative_to(ROOT)}`。快照、账户、交易、图表和指标均可追溯；没有修改远程数据库。"
    )
)
