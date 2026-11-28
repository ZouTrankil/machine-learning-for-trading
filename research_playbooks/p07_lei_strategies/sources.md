## 来源与复现边界

核对日期：2026-11-03。行情冻结至 2026-10-30；本专题没有作者真实交易流水。

| 来源 | 用途与核验状态 |
|---|---|
| [LEI《我的杠杆投资策略》](https://www.youtube.com/watch?v=cuYIx3ZxNr4) | 用户提供的详细摘要是规则输入；本次网页抓取失败，未独立核对逐字稿。机械版 LRS 与作者主观/衍生品操作分开。 |
| [LEI《5只ETF永不卖出》](https://www.youtube.com/watch?v=9x_-TKx3FJM) | 原版名单、10万美元初始资金、每月1000、等权/年度再平衡来自用户摘要。未独立取得字幕，月初/1月执行是研究约定。 |
| [用户引用的 Hi5 页面](https://www.patreon.com/TheMarketMemo/posts/90799255) | 本次无法直接读取；1%入金、两档下跌条件、第三笔主观条件依用户摘要实现并标明差异。 |
| [作者 2026-08-20 公开笔记](https://www.patreon.com/TheMarketMemo/posts/cun-liang-bo-yi-167231998) | 可检索公开内容确认新版五只为 SPMO、RSP、SCHD、VNQ、QQQI，各20%。不由此确认实际换仓日期或每笔成交。 |
| [ProShares TQQQ 官方产品说明](https://www.proshares.com/our-etfs/leveraged-and-inverse/tqqq) | 目标为纳指100**每日**表现的三倍（费用前），不保证长期三倍；本实验用实际基金行情，不额外把收益再乘三。 |
| [NEOS QQQI 官方资料](https://neosfunds.com/wp-content/uploads/QQQI-Fact-Sheet-1.30.24.pdf) | QQQI 于2024-01-30成立，涉及 NDX 期权。QQQ代理不能重建该产品的期权现金流。 |
| [MOAT 官方产品说明](https://www.vaneck.com/us/en/investments/morningstar-wide-moat-etf-moat/) | 成立于2012-04-24；来源交易日线从2012-04-25开始，原版共同评分从2013年开始。 |
| [Yahoo TQQQ 历史行情字段说明](https://finance.yahoo.com/quote/TQQQ/history/) · [Yahoo 复权说明](https://in.help.yahoo.com/kb/adjusted-close-sln28256.html) | OHLC/Close 为拆股调整报价；Adj Close 另反映分红和资本分配调整。不可再次乘拆股因子或重复加入分红。 |
| [FRED 对 NASDAQ100 的定义](https://fred.stlouisfed.org/series/NASDAQ100) | 用于确认纳指100日收盘概念；本笔记实际信号数据来自 Yahoo `^NDX`，没有拿 NASDAQCOM 综合指数替代，也未声称完成跨供应商 NDX 逐点核验。 |

行情是 Yahoo 公开 chart 接口返回的历史记录。请求网址、取得时刻、身份字段、时间戳、OHLCV、复权收盘与公司行动均保存在本地快照；移除 meta 中与请求范围无关的最新报价。公开接口没有稳定性承诺，刷新失败时不自动换来源或发布半份快照。

公开来源读取及本地数据保存不代表 QuestDB 正式采集已完成。QQQI 当前调整基准、合成开盘价、分配再投资均属于研究口径，不是历史当时可见的报价或到账现金。

**复现等级：**LRS是明确基础规则；原版Hi5是摘要规则加执行日期约定；新版是事后名单重建；QQQ→QQQI是用户指定拼接实验；逢跌买入是禁用主观第三笔且延后至次日开盘的两笔近似。所有方案均非实盘验收。
