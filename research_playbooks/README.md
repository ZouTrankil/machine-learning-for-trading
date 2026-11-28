# 个人研究 Playbooks

**2026-11-03 更新：**新增 [P07 LEI 两策略复现](p07_lei_strategies/README.md)，同一笔记包含 LRS、原版 Hi5 与新版 QQQ/QQQI 对照。按用户追加要求读取到2026-10-30；前六专题本身未执行留出测试，但2024年后相关市场行情已被P07查看，今后不能称完全未见的独立留出期。下文六专题验收数字是此前记录。

每个专题一个目录，包含任务与结论 `README.md`、逐格 Python 源码 `playbook.py`、实际运行的 `playbook.ipynb` 和本地 `output/`。六份原开发期实验均已完成，其2024年后协议尚未执行；P07的历史范围另见上方更新。P06 的双腿账户是明确标注的近似研究。

| 专题 | 主要开发期结论 | 阅读入口 |
|---|---|---|
| P01 趋势与动量 | ETF 普通动量与等权接近；BTC 均线有降回撤迹象 | [说明](p01_trend_momentum/README.md) · [Notebook](p01_trend_momentum/playbook.ipynb) |
| P02 波动率仓位 | ETF 倒数波动小幅改善；BTC 动态减仓未胜过简单静态减仓的风险调整表现 | [说明](p02_volatility_sizing/README.md) · [Notebook](p02_volatility_sizing/playbook.ipynb) |
| P03 频率与阈值 | 月度比周度换手约少 48%；5 pp 阈值对成交金额的节约很小 | [说明](p03_rebalance_costs/README.md) · [Notebook](p03_rebalance_costs/playbook.ipynb) |
| P04 分散与相关性 | HRP 保持接近等权的收益，回撤由约 31.6% 降到 24.0%；简单倒数波动也有效 | [说明](p04_portfolio_diversification/README.md) · [Notebook](p04_portfolio_diversification/playbook.ipynb) |
| P05 RSI 反转 | BTC 长窗口亏损；短窗口和 ETH 表现不同，但只有少量交易，不能泛化 | [说明](p05_reversal_trend_filter/README.md) · [Notebook](p05_reversal_trend_filter/playbook.ipynb) |
| P06 资金费 | 费率过滤主要降风险；简化双腿账本有正收益，精确结算/保证金仍待验证 | [说明](p06_btc_funding/README.md) · [Notebook](p06_btc_funding/playbook.ipynb) |
| P07 LEI 策略复现 | LRS降回撤但收益代价大；原版未胜SPY；QQQI小幅降风险也降低收益 | [说明](p07_lei_strategies/README.md) · [Notebook](p07_lei_strategies/playbook.ipynb) |

具体数据、期望结论、对照值和失败情形都在各专题说明及 Notebook 中。以上不是已验证的投资建议；阶段划分与后续依赖统一维护在 [plan/tasks.md](../plan/tasks.md)。

## 环境和打开方式

从仓库根目录执行，使用已有轻量 `uv` 环境，不要求安装全套深度学习依赖：

```bash
uv sync --project envs/playbooks --locked
uv run --project envs/playbooks python -m ipykernel install --sys-prefix --name ml4t-playbooks --display-name 'ML4T Playbooks (Python 3.14)'
uv run --project envs/playbooks jupyter lab research_playbooks
```

进入任意专题打开 `playbook.ipynb`，选择 **ML4T Playbooks (Python 3.14)**，Restart Kernel → Run All。默认只读取本地快照，不连接数据库；缺快照会明确停止。保存的执行输出可以直接阅读。

P01 的说明、源码、Notebook、专用模块和原快照/历史结果均已从原平铺位置移到 `p01_trend_momentum/`。历史运行记录保留当时身份，不改写为新代码；迁移后的 Notebook 已重新运行，指标与迁移前一致。

## 数据快照与只读刷新

P01—P05 共用 `p01_trend_momentum/output/snapshots/` 的日线快照。P06 另用 `p06_btc_funding/output/snapshots/` 的小时线/资金费快照。`latest.txt` 指向当前默认快照，原快照不覆盖。

首次准备或主动刷新时：

```bash
export QUESTDB_CONFIG='/Users/Apple/zq/fun/QuestDBWithData/config/application.yml'
uv run --project envs/playbooks python -m research_playbooks.p01_trend_momentum.data --refresh
uv run --project envs/playbooks python -m research_playbooks.p06_btc_funding.data
```

只执行固定 SELECT，显式限制在 2024 年之前，并核对读取前后 WAL；不运行远程回填、迁移或修复。连接使用采集项目的 `http-url`、`direct-connection` 和可选鉴权，地址/凭据不进入笔记或结果。P06 质量门禁保留并报告已知缺口，短 K 线不冒充完整小时。

复算旧输入，可在启动 Jupyter 前设置 `P01_SNAPSHOT` 或 `P06_SNAPSHOT` 为指定快照目录绝对路径；哈希不一致会停止。P06 必须同时准备两份快照。离线重跑不代表重新验收了远程库的当前状态。

## 编辑与验证

只编辑 `.py`，再生成并实际执行 Notebook。以下以 P02 为例，其他专题替换目录即可：

```bash
uv run --project envs/playbooks jupytext --to ipynb research_playbooks/p02_volatility_sizing/playbook.py
uv run --project envs/playbooks jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 research_playbooks/p02_volatility_sizing/playbook.ipynb
uv run --project envs/playbooks python .github/scripts/notebook_provenance.py stamp research_playbooks/p02_volatility_sizing/playbook.ipynb --executor local-playbooks --production --notes '固定协议开发期真实快照；最终留出期未读取'
uv run --project envs/playbooks python .github/scripts/notebook_provenance.py check --strict research_playbooks/p02_volatility_sizing/playbook.ipynb
uv run --project envs/playbooks python .github/scripts/check_notebook_pair_sync.py research_playbooks/p02_volatility_sizing/playbook.ipynb
uv run --project envs/playbooks python -m pytest research_playbooks/tests -q
uv run --project envs/playbooks ruff check research_playbooks
```

`--production` 是仓库 provenance 工具的“无参数覆盖”标记，不是实盘或独立样本外验收。本批笔记的正常范围就是开发期。可直接运行任意 `playbook.py` 生成结果，但这不会更新 `.ipynb` 输出。

## 组织和复用

- 每个专题的 `README.md` 说明任务、数据、协议、实际结论和限制；`strategy.py` 放该专题规则，P01/P06 的 `data.py` 放专用输入验收。
- `questdb_source.py` 负责只读配置和 HTTP 查询；`execution.py` 负责日频成交、阈值、交易及现金账本；`reporting.py` 负责共用输入展示和结果证据。
- 成交逻辑对照第 16 章原 `simulate`，定向测试验证数值一致；指标直接复用该章。P04 复用第 17 章 HRP 纯函数，P06 复用案例的真实结算账本，不运行原案例整套训练流程。
- 固定规则没有训练/预测血缘，沿用第 16 章本地结果文件方式，不伪造预测 ID 或另建登记数据库。
- 每次运行保存 `run.json`：输入/代码/产物 SHA256、冻结协议、环境、Git 状态、模拟次数，以及账户、交易、诊断和图表。P02—P06 的 `output/runs/latest.txt` 指向最后一次成功运行；P01 的准确运行目录显示在笔记末尾和说明中。
- `output/`、缓存和 `.venv/` 均被 Git 忽略；不要提交正式原始数据、凭据或完整明细。换机器时需复制同哈希快照或只读刷新。

六份完整 Notebook 共运行 127 次固定情景模拟（P01 33；P02 18；P03 12；P04 12；P05 36；P06 16）。重复执行同一协议用于代码/绘图验证，不算新候选策略。没有打开留出期，也没有提交、推送或修改远程数据库。

本次验收：六份新内核 Run All 成功，35 张图已检查；31 项定向测试通过，Notebook 配对/provenance、源码与产物哈希、Ruff 和文档链接检查通过。运行环境仍有 NumPy/Pandas 时间差接口的弃用提示，不影响当前计算；没有将提示或近似账本说成真实交易所验收。

P07 另完成43次固定历史模拟、9张图和新内核执行；全套测试现为42项。P07使用独立Yahoo快照（50,537行、约9.19MB），不要求Tiingo凭据；下载/冻结边界见专题说明。此前六专题的历史运行记录保持，通用成交入口只新增显式时间上限参数，旧调用仍默认拒绝2024年后数据；未来重跑源码哈希会相应改变，不应把旧哈希标成当前源码。
