"""六份笔记共用的快照展示、图表和运行证据；规则留在各专题中。"""

import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from matplotlib import font_manager

from research_playbooks.p01_trend_momentum.data import SYMBOLS, digest, load_snapshot, validate

ROOT = Path(__file__).resolve().parents[1]


def begin(topic, protocol):
    for name in ["PingFang SC", "Arial Unicode MS", "Noto Sans CJK SC", "Microsoft YaHei"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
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
    pd.set_option("display.max_columns", 18)
    pd.set_option("display.float_format", "{:.4f}".format)
    out = (
        ROOT
        / "research_playbooks"
        / topic
        / "output"
        / "runs"
        / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    display(pd.Series(protocol, name="冻结协议").to_frame())
    return out


def daily_inputs(out):
    selected = Path(os.environ["P01_SNAPSHOT"]) if os.getenv("P01_SNAPSHOT") else None
    snapshot, raw, manifest = load_snapshot(selected)
    clean, quality = {}, []
    for k, v in raw.items():
        clean[k], report = validate(v, k)
        quality.append(report)
    quality = pd.concat(quality, ignore_index=True)
    display(Markdown(f"输入快照 `{snapshot.name}`；仅开发期，SHA256 与质量门禁已重新核对。"))
    display(quality)
    display(
        pd.DataFrame(
            {
                "原始行数": {k: len(v) for k, v in raw.items()},
                "准备后行数": {k: len(v) for k, v in clean.items()},
                "删除行数": 0,
                "前填行数": 0,
            }
        )
    )
    display(clean["etf"][["date", "symbol", "close", "adj_close", "dividend"]].head(5))
    quality.to_csv(out / "quality.csv", index=False)
    prices, opens = {}, {}
    for k, d in clean.items():
        c, o = ("adj_close", "adj_open") if k == "etf" else ("close", "open")
        prices[k] = d.pivot(index="date", columns="symbol", values=c)
        opens[k] = d.pivot(index="date", columns="symbol", values=o)
        if k == "etf":
            prices[k], opens[k] = prices[k][SYMBOLS], opens[k][SYMBOLS]
    return prices, opens, clean, {"daily_snapshot": snapshot.name, "daily_files": manifest["files"]}


def figure(out, name):
    plt.gcf().savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()
    plt.close()


def curves(out, results, name, title):
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.7), sharex=True, layout="constrained")
    for label, r in results.items():
        axes[0].plot(r.account.index, r.account.equity / 100000, label=label)
        axes[1].plot(r.account.index, r.account.drawdown, label=label)
    axes[0].set(title=title, ylabel="净值（起始本金=1）")
    axes[0].legend(ncol=2, fontsize=9)
    axes[1].set(title="回撤包含开仓与期末平仓成本", ylabel="回撤")
    figure(out, name)


def save_results(out, results, metrics):
    metrics.to_csv(out / "metrics.csv", index=False)
    annual = pd.DataFrame(
        {
            k: (1 + r.account["return"]).groupby(r.account.index.year).prod() - 1
            for k, r in results.items()
        }
    )
    annual.to_csv(out / "annual_returns.csv")
    for k, r in results.items():
        safe = k.replace("/", "__")
        for field in ["account", "weights", "trades", "decisions"]:
            getattr(r, field).to_parquet(out / f"{safe}_{field}.parquet")
    return annual


def comparison(metrics, pairs):
    base = metrics[metrics.cost_multiplier.eq(1)].set_index("name")
    rows = []
    for a, b in pairs:
        x, y = base.loc[a], base.loc[b]
        growth = x.cagr - y.cagr
        dd = x.max_drawdown - y.max_drawdown
        status = (
            "支持开发期风险收益目标"
            if dd > 0 and growth >= -0.02
            else ("部分支持：降回撤但收益代价超限" if dd > 0 else "不支持开发期风险收益目标")
        )
        rows.append(
            {
                "方案": a,
                "对照": b,
                "CAGR差_pp": growth * 100,
                "回撤改善_pp": dd * 100,
                "Sharpe差": x.sharpe - y.sharpe,
                "开发期判断": status,
                "最终有效性": "证据不足：留出未开放",
            }
        )
    return pd.DataFrame(rows)


def finish(
    out,
    protocol,
    inputs,
    simulation_count,
    sources,
    *,
    scope="development_only",
    holdout_start="2024-01-01",
):
    shared = [
        "research_playbooks/execution.py",
        "research_playbooks/reporting.py",
        "research_playbooks/p01_trend_momentum/data.py",
        "research_playbooks/p01_trend_momentum/strategy.py",
        "research_playbooks/questdb_source.py",
        "16_strategy_simulation/_etf_baseline.py",
        "utils/data_quality.py",
        "envs/playbooks/uv.lock",
    ]
    record = {
        "scope": scope,
        "holdout_start": holdout_start,
        "run_id": out.name,
        "inputs": inputs,
        "protocol": protocol,
        "simulation_count": simulation_count,
        "source_sha256": {s: digest(ROOT / s) for s in sorted(set(shared + sources))},
        "python": platform.python_version(),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ["numpy", "pandas", "scipy", "matplotlib", "ml4t-diagnostic"]
        },
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).splitlines(),
        "artifacts": {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    (out.parent / "latest.txt").write_text(out.name)
    display(
        Markdown(f"结果目录：`{out.relative_to(ROOT)}`。研究范围：`{scope}`；远程数据库未修改。")
    )
