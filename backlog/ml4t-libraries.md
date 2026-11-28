# ML4T 配套库与模型

一句话：书本项目把数据、特征、模型、诊断、回测和实盘能力拆为六个独立 Python 包，案例通过包接口与仓库内适配层组合使用。

状态：2026-11-15 静态阅读当前仓库依赖、锁文件与部分调用；没有检查各独立库完整源码或验证所有案例运行。

## 依赖与职责

项目 [README](../README.md) 列六个配套库；[pyproject.toml](../pyproject.toml) 从 PyPI 声明依赖，[uv.lock](../uv.lock) 固定本工作区解析结果。安装包名使用连字符，Python 导入使用 `ml4t.*` 命名空间。

| 包 | 锁定版本 | 职责 | 代码例子 |
|---|---|---|---|
| ml4t-data | 0.1.6 | 数据提供方、获取及相关存储能力 | [Binance provider](../data/crypto/market/download.py)、[ETFDataManager](../data/etfs/market/download.py)、[COTFetcher](../data/futures/positioning/cot_download.py) |
| ml4t-engineer | 0.1.4 | 特征、标签、采样及数据准备 | [三重障碍标签](../07_defining_the_learning_task/04_maximum_favorable_adverse_excursion.py) |
| ml4t-models | 0.1.2 | 金融领域模型、预测和映射 | [模型桥接](../case_studies/utils/latent_factors/library_bridge.py) |
| ml4t-diagnostic | 0.1.5 | 特征及策略评估、统计和交叉验证 | [交叉验证](../06_strategy_definition/02_cv_foundations.py) |
| ml4t-backtest | 0.1.6 | 回测引擎、订单、策略及执行 | [统一框架示例](../25_live_trading/01_unified_framework_demo.py) |
| ml4t-live | 0.1.0 | 实盘引擎、券商接入与安全控制 | [IB 模拟交易示例](../25_live_trading/03_ib_paper_trading_demo.py) |

锁文件还包含间接依赖 `ml4t-specs` 0.1.4，backtest、engineer、live 等依赖它；它不是 README 所列的六个面向研究流程的直接库之一。具体规格内容待核查独立库源码。

## 模型与案例的衔接

```mermaid
flowchart LR
    A[案例数据与训练验证折] --> B[仓库内 latent_factors 适配与 CV]
    B --> C[library_bridge.py]
    C --> D[ml4t-models 模型与配置]
    D --> E[预测、模型产物及指标]
    E --> F[案例评估与结果登记]
```

桥接文件实际导入 PCA、IPCA、CAE、SAE、随机贴现因子 SDF 模型，以及批次类型、因子预测器和收益映射器。以 `run_pca_fold_with_library()` 为例，它把训练与验证数据转换成库的 `PersistentPanelBatch`，拟合 `PCAModel`，使用 `ExpandingMeanFactorForecaster` 预测因子，再通过 `BetaLambdaMapper` 产生预期收益；可保存模型与预测器。库实现算法接口，仓库桥接具体研究折、设备、输入与产物；[cv.py](../case_studies/utils/latent_factors/cv.py) 负责更上层的案例交叉验证流程。

PCA、IPCA 等是已有模型方法名称；代码调用作者配套库的实现，不等于这些算法都是作者原创。项目也用 PyTorch、LightGBM 等第三方库，以及仓库自身的代码，不是所有模型都来自 `ml4t-models`。

## 与数据加载的关系

此前分析的仓库 `data/` 与外部 `ml4t-data` 是两层：例如 Binance 下载脚本调用后者的 provider，再由仓库代码处理更新、合并与文件输出，研究时由仓库 `data` 加载器读取。两者不应混为一个包；各数据集的实际分工尚需逐项确认。

## 待研究

- 核查六个库的独立源码、依赖及版本契约，确定各自边界与可独立复用范围。
- 跟踪一个真实案例从数据、特征、模型到回测的具体调用及产物，分析适配层为何存在。
- 研究 `ml4t-specs` 的具体类型及跨库约束，验证是否以及如何连接研究与实盘。
- 分别核查模型训练的时点、交叉验证、缺失值和保存恢复规则，不仅按名称评价设计。
