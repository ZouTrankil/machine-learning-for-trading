# Data、Specs 与 Engineer 领域设计

一句话：`ml4t-data` 管理数据获取和存储，`ml4t-specs` 定义跨库契约，`ml4t-engineer` 生成特征、标签及训练数据；实际连接需要明确适配，不能假设三个库自动串成流水线。

## 范围与版本

2026-12-07 静态检查主仓 [uv.lock](../uv.lock) 所锁 PyPI wheel：`ml4t-data==0.1.6`、`ml4t-specs==0.1.4`、`ml4t-engineer==0.1.4`；下载文件的 SHA-256 与锁文件一致。来源分别为 [data 0.1.6](https://pypi.org/project/ml4t-data/0.1.6/)、[specs 0.1.4](https://pypi.org/project/ml4t-specs/0.1.4/)、[engineer 0.1.4](https://pypi.org/project/ml4t-engineer/0.1.4/)。本机 Playbook 环境装的是 specs 0.2.0，不能用它代替主锁版本分析。未运行采集或完整策略，描述为所读源码与包内说明的范围。

```mermaid
flowchart LR
  A[来源 API / 文件] --> B[Data: Provider / Manager]
  B --> C[Parquet / 元数据 / 质量报告]
  C --> D[书本仓库 data.load_* 或其他读取方]
  D --> E[Engineer: 特征 / 标签 / 训练数据]
  S[Specs: 字段、时间、产物契约] -. 显式转换 .-> E
  E --> F[模型 / 诊断 / 回测]
  S -. 可被不同消费者使用 .-> F
```

虚线表示存在契约及适配能力，不表示上述每一步都自动创建或检查 spec。锁定的 `ml4t-data` 未直接导入 `ml4t.specs`；`engineer` 的 `spec_bridge.py` 与 artifact 类型有明确导入。

## 1. Data：从来源到可用数据

| 子域 | 内容与设计 |
|---|---|
| Provider | `BaseProvider` 提供 `fetch_ohlcv` 流程，具体来源实现原始抓取和数据转换；还有 registry、能力声明、限速、重试、会话和断路器组件。不同来源并不必然支持相同数据与参数。 |
| 管理入口 | `DataManager` 将获取、批量、存储、更新和元数据委托给不同 manager；它的 `fetch()` 获取数据，`load()` 从来源获取并写入已配置存储，`update()` 做增量更新。此处 `load()` 与书本仓库的 `load_etfs()` 从文件读取是不同语义。 |
| 存储 | 有 Hive、flat、chunked 等实现和存储协议；包文档展示按 provider / frequency / symbol 组织 Parquet，也有元数据、profile 与迁移模块。不同入口不应假设都产生完全相同布局。 |
| 更新与恢复 | 有 `GapDetector`、`IncrementalUpdater`、`BackfillManager`，定义 incremental、append-only、full-refresh、backfill 等策略，并记录新增/更新行数和错误。具体调用链和实现边界应单独核查。 |
| 质量 | `OHLCVValidator` 检查数值类型、有限值、空值、OHLC 相对关系、负值、重复时间、排序、价格停滞及极端收益；另有异常检测器。检查与自动修复是不同的事。 |
| 领域模块 | 期货支持合约与连续合约构造、换月与调整；COT 支持持仓报告、对齐行情和特征；另有 ETF、宏观、加密等模块。 |

**两个值得追踪的具体边界：**

1. `update_manager.py` 的 `GapDetector.detect_gaps()` 用相邻时间差识别缺口，可选跳过日线周末；不能因此宣称它完整理解所有交易所节假日和停牌。其 `IncrementalUpdater.determine_update_range()` 使用最后时间加一天，不能不加核验地认为适合小时或分钟线。它与书本 [Binance 自有下载器](../data/crypto/market/download.py) 的按标的水位逻辑是不同实现。
2. COT 报告日期不等于市场知道该报告的时间。包文档要求提供每份报告的 `available_at`，研究关联时按真实公布时点处理，停摆期间的补发也要按实际时间。代码需进一步逐路径确认，不能仅凭文档就说所有 COT 调用均已满足这一规则。

书本仓库中，例如 [Binance 下载器](../data/crypto/market/download.py) 调用 `BinancePublicProvider`，再自行合并和保存；[ETF loader](../data/etfs/loader.py) 是另一层本地读取接口。

## 2. Specs：不仅是表字段

`ml4t-specs` 使用运行时无关、可序列化的数据类表达跨库契约，不是数据库，也不包含所有行情数据行。

| 契约 | 内容与用途 |
|---|---|
| `FeedSpec` | 字段映射：时间、标的、OHLCV、可选 VWAP / 报价等；也承载时区、频率、日历、K 线类型与时间语义。支持多种字段别名和从对象或 mapping 转换。 |
| `MarketDataSchema` / `MarketDataSemantics` | 将列名和业务时间语义分开。`timestamp_semantics` 可表达 event time、bar close 或 session label，避免仅看字段名猜测时点含义。 |
| `MarketDataSpec` / `ArtifactSpec` | 产物 ID、版本、存储路径/格式/分区、上游产物、内容哈希和创建方；行情规格叠加 schema 和语义。声明字段本身不等于自动计算哈希、持久化或强制校验所有数据。 |
| `lifecycle` | 定义运行开始、开盘、盘中、收盘等阶段、可见字段、回调约束，以及 bar、trade、quote、funding 事件和完成状态；设计目的是让消费者约定时间与信息边界。 |
| `intents` | 表达目标仓位、子订单、执行策略、持仓规则与状态，并提供关系校验；它描述交易意图和规则，并不自行下单。 |
| `io` | JSON / YAML 契约的读写；属于元数据交换，不是行情采集或数据库。 |

具体规则例子：`FeedSpec.vwap_col` 默认是 `None`，不会用收盘价静默冒充 VWAP；`resolve()` 会检查时间列并解析标的列。它们防止字段缺失被误解释为另一种经济量，但仍需调用方实际执行检查。

### 日线例子：数据列怎样对应 Spec

以锁定版本 `ml4t-data` 的 `YahooProvider._convert_to_polars()` 为例，它输出 `timestamp, symbol, open, high, low, close, volume`；价格和成交量转换为 Float64，标的转为大写。其时间转换对有时区的值转 UTC，对无时区的值附加 UTC；这不单独证明该时间是交易所开盘、收盘还是交易日标签。

`MarketDataSchema` 的 `timestamp_col`、`open_col`、`high_col`、`low_col`、`close_col`、`volume_col` 默认对应同名数据列；`entity_col` 默认却是 `asset`，需要显式映射为 `symbol`。`price_col` 默认也指向 `close`，因此两个 spec 属性可以映射同一数据列。`vwap_col` 等可以为空，而 Data 的其他来源也可能有额外列；这不是两份表结构严格一一相同。

下面仅演示如何描述字段映射，并非项目现成自动生成的实例。频率、时区和 timestamp 语义应基于对应数据来源与实际消费者单独确认：

```python
from ml4t.specs import MarketDataSchema, MarketDataSemantics, MarketDataSpec

spec = MarketDataSpec(
    artifact_id="yahoo-daily-example",
    schema=MarketDataSchema(entity_col="symbol"),
    semantics=MarketDataSemantics(data_frequency="daily"),
)
```

此版本没有单独名为“日线”的专用结构：日线通过通用行情 schema 加频率和时间语义来描述。`MarketDataSchema` 初始化只检查必填映射名非空；`FeedSpec.resolve()` 检查时间列和标的列，不会检查 OHLCV 全部存在，更不会自动检查数值质量。`ml4t-data` 另有 `OHLCVValidator` 等检查，不能由有 spec 推断调用方已经执行质量校验。书本 ETF 加载器把日频 `timestamp` 转为 `Date`，因此其类型也不能简单等同于 provider 侧的 UTC Datetime。以上为静态源码结论，尚未验证所有来源和生产路径。

## 3. Engineer：把数据变成研究输入

| 子域 | 能力与例子 |
|---|---|
| 特征 | 趋势、动量、波动率、成交量、微观结构、统计、跨资产、市场状态和 ML 特征。包文档称该版本注册了 120 项、11 类；不是每项均已逐个核查。`compute_features()` 可按名称计算并附加到输入。 |
| 标签 | 固定期限、三重障碍、ATR 障碍、分位数、meta-label 等；相关代码包含事件重叠唯一性与样本权重。 |
| 非时间 K 线 | tick、成交量、成交额、imbalance、run bars，用活动量而非单纯时间划分样本。 |
| 训练数据 | `MLDatasetBuilder` 与 splitter 协作；每一折克隆 scaler，只在训练集 `fit_transform`，再用同一 scaler 转换测试集，避免预处理统计量泄漏。切分器本身是否符合研究时点仍需另行核验。 |
| 产物与数据契约 | 有 feature、label、prediction spec；`FeatureSpec` 记录列、家族、关联键与上游产物。`DataContractConfig` 是 engineer 内部的列映射。 |
| 其他 | 特征注册与发现、预处理、关联分析、离线特征存储及配置模块。仅凭模块存在不能证明书本所有案例都使用它们。 |

实际案例：[标签方法](../07_defining_the_learning_task/03_label_methods.py) 用 `LabelingConfig` 配置止盈 2%、止损 1%、最多 20 个周期，再调用 `triple_barrier_labels()`。该案例只传收盘价；代码说明若提供 high/low/open，可用 K 线区间判断触碰及开盘跳空。只看收盘与使用完整 OHLC 的标签含义不同，不能视为等价。

## 4. 三者如何衔接

拆分的核心意图是把**数据获取和存储的实现**与**跨组件交流的契约**分开：数据提供方可以变，消费方可以依据约定理解字段和时点，而共享类型无需归属于具体采集或回测实现。这是根据代码职责作出的设计解释，不代表所有路径都使用统一契约。

对 Yahoo 行情的已检查路径，`BaseProvider.fetch_ohlcv()` 调用来源抓取与转换，再调用验证；`YahooProvider._convert_to_polars()` 把上游字段整理成 `timestamp, symbol, open, high, low, close, volume`，转换类型并删除无价行。因此，不能把这一输出或其后存储一概称为未经处理的供应商原始响应。各来源是否另外保存原始响应，需逐路径核查。

Spec 可以携带 `entity_col="symbol"`、频率、时区等映射及描述，供愿意使用它的消费者解释数据；它本身既不存行情行，也不自动重命名、传输或检查每一列。以主锁版本为范围，`ml4t-data` 没有直接导入 `ml4t.specs`，所以不应画成 data 总会经过 spec 才能输出。Spec 不只是字段映射，还覆盖事件、策略生命周期与执行意图。

`engineer/config/spec_bridge.py` 的 `data_contract_from_market_data_spec()` 将 `FeedSpec.from_any(spec)` 得到的时间、标的和 OHLCV 映射转换为 `DataContractConfig`。例如行情里的 `entity_col="symbol"` 会成为 engineer 的 `symbol_col="symbol"`。它只投影列名：时区、交易日历、bar 时间语义、VWAP 等不会全部写入该 `DataContractConfig`，不能宣称桥接后这些语义自动被执行。

另一个衔接是 engineer 的 `FeatureSpec`、`LabelSpec`、`PredictionSpec` 继承 specs 的 `ArtifactSpec`，共享产物标识、存储和血缘形状，同时由 engineer 持有各自专属定义。该设计把通用契约与领域扩展分开；当前只证明类型关系，不证明所有案例都生成这些 spec 或自动建立完整血缘。

## 后续问题

- 对照各 provider 的频率、时区、复权、价格单位与更新边界，确认统一接口实际能覆盖哪些场景。
- 沿 `DataManager.update()` 到存储及质量处理逐步追踪，验证失败、历史修订、缺口、重试和并发行为；检查对应测试。
- 核查期货换月与复权、COT 发布时点、会话日历的实现和消费者，分别记录业务规则。
- 追踪 spec 在 backtest/live 和真实案例中的传递与强制位置，明确哪些只是可选元数据。
- 逐类梳理 feature/label 注册清单、公式、时间可见性、缺失处理与实际调用方。
