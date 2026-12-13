# 数据类型、契约与研究产物

一句话：源头数据按资产和业务类型组织，spec 按契约职责组织，研究中间结果与结论则主要由各案例的文件、SQLite 登记和 Notebook 保存。

状态：静态核对当前仓库及主锁定 `ml4t-data 0.1.6`、`ml4t-specs 0.1.4`、`ml4t-engineer 0.1.4` 的包源码。列表是支持/目录，不代表本机都已下载或运行。与 [Data、Specs 与 Engineer](data-specs-engineer.md) 相互补充。

## 1. Data 有哪些数据

这里区分 `ml4t-data` 库的 provider 能力、书本仓库 `data/` 的数据集目录，以及每台机器已下载的数据；三者不能等同。下表按 [书本数据目录](../data/README.md) 的 31 行逐项列出：

| 类型 | 数据集及来源 |
|---|---|
| ETF 和股票价格 | ETF Universe（Yahoo）；US Equities（NASDAQ Data Link）；S&P 500 Bars（AlgoSeek）；NASDAQ-100 Bars（AlgoSeek） |
| 期权及市场微观结构 | S&P 500 Options（AlgoSeek）；TAQ Tick（AlgoSeek）；MBO Tick（Databento）；NASDAQ ITCH；IEX DEEP/TOPS |
| 公司基本面和公告 | SEC XBRL Fundamentals；SEC 10-K；SEC 10-Q MD&A；SEC 8-K |
| 股票持仓与公司特征 | SEC 13F Institutional；SEC Form 4 Insider；Firm Characteristics（GitHub 分发的打包面板） |
| 期货和持仓 | CME Futures（Databento）；CFTC Commitment of Traders |
| 加密 | Crypto Perps、Crypto Premium（Binance）；DefiLlama TVL；CoinGecko OHLCV |
| 外汇 | FX Pairs（OANDA） |
| 跨资产因子和宏观 | FF Factors（Ken French）；AQR Factors；FRED Macro |
| 预测市场 | Kalshi events；Polymarket events |
| 新闻与文本 | FNSPID news；Bloomberg news archive；Financial Phrasebank（Hugging Face 分发） |

目录还列加载器和派生数据，不能把上述 31 行当成所有 API 或所有字段的闭合集合。部分数据需要密钥、付费、下载后转换或手动放置。`ml4t-data` 的 [0.1.6 包](https://pypi.org/project/ml4t-data/0.1.6/)还有 Tiingo、OKX 等 provider；provider 文件存在不意味着书本案例已经下载或使用对应数据，也不代表每个来源支持相同字段。

## 2. Specs 有哪些类型

spec 是对数据、事件及操作的描述和约束，不是数据本身，也不是对上面 31 个数据集逐一提供一种专用类。

| 类别 | 锁定版本中具体类型 | 表达的东西 |
|---|---|---|
| 行情输入 | `FeedSpec`、`MarketDataSchema`、`MarketDataSemantics`、`MarketDataSpec` | 时间、标的、OHLCV、可选报价字段的映射，以及频率、时区、交易日历和时间语义；日线/小时线可用同类契约加频率区分。 |
| 产物通用描述 | `ArtifactKind`、`ArtifactStorage`、`ArtifactProvenance`、`ArtifactSpec` | 产物 ID、类型、版本、位置、格式、分区、上游与哈希等。`ArtifactKind` 只有 market_data、labels、features、predictions 四类。 |
| 市场事件 | `MarketEvent`、`BarPayload`、`TradePayload`、`QuotePayload`、`FundingPayload`、`GapEvidence` | K 线、逐笔成交、报价、资金费事件及缺口证据；事件时间和完成状态等信息。 |
| 生命周期 | `LifecycleContract`、`LifecyclePhaseSpec` 和阶段/可见字段等枚举 | 回测或实盘各阶段能够看到什么信息、回调次数、异常语义。 |
| 交易目标和订单 | `AssetTarget`、`CanonicalTargetIntent`、`OrderParameters`、`CanonicalChildOrderIntent`、`ExecutionPolicy` | 目标、子订单、订单参数、执行能力和约束。 |
| 持仓规则 | `PositionRuleDefinition`、`PositionRulePolicy`、`PositionRuleState`、`ScaledExitTarget` | 退出规则、组合方式、执行状态及分批退出。 |
| 读写与校验 | `read_spec_payload` / `write_spec_payload` 及各类验证函数 | 契约的 JSON/YAML 读写和特定约束校验；不是自动检查所有输入或自动持久化业务数据。 |

同生态的 `FeatureSpec`、`LabelSpec`、`PredictionSpec` 位于 **`ml4t-engineer`**，继承 specs 的 `ArtifactSpec`：分别补充特征列/关联键/来源、标签周期/参考字段/执行延迟、预测拆分协议/特征及训练来源。类存在不证明书本案例的每个文件都自动附带该类。

## 3. 书本策略研究产生的数据放哪

以 [crypto_perps_funding 案例](../case_studies/crypto_perps_funding/README.md) 为例，箭头是主要依赖关系，写入随具体执行阶段和环境变化：

```mermaid
flowchart LR
    A[行情 / 资金费等输入] --> B[标签和特征 Parquet]
    B --> C[训练模型]
    C --> D[预测 Parquet]
    D --> E[回测明细 Parquet]
    C --> R[registry.db 索引与指标]
    D --> R
    E --> R
    R --> F[策略分析 Notebook / 结论]
    E --> F
```

| 过程或产物 | 案例位置 | 作用 |
|---|---|---|
| 策略、数据和实验定义 | `config/setup.yaml`、`config/training/`、共享模型 preset | 冻结资产范围、时间、标签、成本、训练配置等；配置并非所有路径绝无硬编码例外，详见 [运行记录](../case_studies/RUN_LOG.md)。 |
| 标签 | `labels/*.parquet` 及 `.digest.json` | 例如 8 小时未来收益；供训练和评估使用。 |
| 特征 | `features/financial.parquet`、`features/model_based.parquet` 等及摘要 sidecar | 市场特征、按折计算的模型特征；后续案例读取。 |
| 特征评估 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` | 记录特征筛查及 IC 时间序列。 |
| 实验登记和指标 | `run_log/registry.db`（SQLite） | `training_runs`、`prediction_sets`、`prediction_metrics`、`fold_metrics`、`causal_runs`、`backtest_runs`、`backtest_metrics`、`backtest_fold_metrics` 等；还含候选集合、执行尝试和决策等其他表。 |
| 模型 | `run_log/training/{training_hash}/` | 训练规格 `spec.json`、系数或模型权重等，按模型类型不同。 |
| 预测 | `run_log/predictions/{prediction_hash}/predictions.parquet` | 每个时间、标的、fold 的实际标签和模型分数。 |
| 回测 | `run_log/backtest/{backtest_hash}/` | `spec.json`、每日收益、净值、权重、交易、成交、账户状态等文件；具体产物按案例阶段而异。 |
| 结论和展示 | `19_strategy_analysis.ipynb` / `.py` 及 registry / 相关产物 | 代码读取登记和产物，展示策略选择和统计证据；该案例说明此分析步骤不写新的结果文件，不应宣称所有文字结论都存入数据库。 |

SQLite 是目录与指标库，大体量明细在文件中；它不是 QuestDB。各案例默认位于 `case_studies/{case_study}/`，预计算 bundle 和可写 experiment 可能有不同根目录或执行层；[运行记录说明](../case_studies/RUN_LOG.md) 和 `study.storage_root(...)` 指明了路径选择。

### 怎样串联与追溯

`training_run → prediction_set → backtest_run` 使用关联的哈希身份：同一次训练可有多个 checkpoint / split 的预测，一份预测又可对应多套仓位、成本和风险方案。训练身份包含标签/特征摘要、折区间、模型参数、预处理、种子等；启动 Notebook、Git commit、时间等作为旁路来源信息记录，不全部参与身份哈希。不能仅凭存在哈希就保证所有输入均可复现、产物完好或结论有效，仍要保留并核验文件、依赖和代码。

代码入口：[登记表结构](../case_studies/utils/registry/store.py)、[注册操作](../case_studies/utils/registry/registration.py)、[特征产出](../case_studies/crypto_perps_funding/03_financial_features.py)、[策略分析](../case_studies/crypto_perps_funding/19_strategy_analysis.py)。原文解释了 release bundle 下载校验、只读 baseline 和创建可写 experiment 的方式。

本机当前检查中该加密案例目录没有 `run_log/`、`labels/` 或 `features/`，因此上述是项目设计和源码/文档支持的预期布局，不是声称本地已经生成完整案例结果。

## 4. 个人 Playbook 是另一种落地

[research_playbooks](../research_playbooks/README.md) 使用每专题的 `README.md` 和 Notebook 写说明与结论；输入快照放在 `output/snapshots/`，各次运行放在 `output/runs/<时间>/`，含 `run.json`、CSV、Parquet、图表及 `latest.txt`。例如本机 P06 目录可见 `conclusions.csv`、`metrics.csv`、事件研究表和账户/交易 Parquet。P06 的 [playbook.py](../research_playbooks/p06_btc_funding/playbook.py) 实际写入这些结果，[reporting.py](../research_playbooks/reporting.py) 写运行记录。它没有强行创建书本案例的训练—预测登记链。

## 待深入

- 区分数据定义、实际可用记录、下载来源与授权；补齐所有加载器到数据集的逐项映射。
- 对各案例盘点哪些阶段真正创建产物、哪些只展示或读取，及实际位置是否支持覆盖。
- 检查 registry 的身份计算、发布、并发恢复、缺失文件和完整性检查，区分设计保证与运行证明。
- 对比 specs 的可选元数据与案例自己的 `spec.json`、配置和登记模型，不把同名 spec 视为同一实现。
