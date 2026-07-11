# 本地量化研究系统设计

## 1. 目标与非目标

本项目是 local-first 的个人量化研究平台，目标是让数据获取、清洗、因子探索、策略回测、结果比较和实验复现形成闭环。核心研究以可测试的 Python 模块和脚本运行，Notebook 只用于探索和展示，数据、参数和结果默认只保存在本机。

当前明确不做：实盘 gateway、自动下单、模拟账户、实盘风控、券商账户管理。研究结论也不直接连接到交易执行。

## 2. 为什么同时参考 vn.py 和 Backtrader

两者不是平级地重复建设整套系统，而是承担不同研究角色：

| 维度 | vn.py 4.4 | Backtrader 1.9.78.123 | 本项目决策 |
| --- | --- | --- | --- |
| 主要优势 | 中国市场数据模型、CTA 回测、数据管理、Alpha 模块 | 简洁的 Python 策略 API、指标丰富、多数据/多周期实验 | 两者都保留 |
| 数据存储 | 数据库抽象，默认 SQLite | DataFeed/Pandas 为主 | 建立统一研究数据层 |
| 交互方式 | Python API 和内置应用 | Python 脚本 | Python API/脚本为主，Notebook 为辅 |
| 维护状态 | 持续活跃，当前 4.4.0 | 上游最新提交为 2023-04，版本较旧 | Backtrader 只作隔离的研究适配器 |
| 实盘能力 | 丰富，但本项目不用 | 有旧式 broker 接口，但本项目不用 | 全部排除 |
| 许可证 | MIT | GPLv3+ | 不复制/修改其源码，依赖保持隔离 |

Backtrader 的价值在快速表达策略和交叉验证；vn.py 是主要的市场对象定义、历史数据管理和基准 CTA 回测引擎。任何策略结论都不能因为两个引擎都“跑得通”就视为有效，还需要核对撮合语义。

## 3. 研究架构

```text
CSV / Parquet / 合法数据 API
              |
              v
Raw zone（原始、不可改）
              |
              v
Canonical bars（统一 OHLCV、时区、复权、交易日历）
              |
       +------+-------+
       |              |
       v              v
 vn.py adapter   Backtrader adapter
       |              |
       v              v
 CTA/Alpha 回测   快速策略实验
       |              |
       +------+-------+
              v
统一结果表（参数、版本、指标、逐笔成交、净值曲线）
              |
              v
Python 报告 / Notebook / 实验对比
```

### 研究层次

1. **数据层**：Raw 数据只追加不覆盖；清洗后数据采用 Parquet；vn.py SQLite 用于 CTA 回测数据访问。
2. **特征层**：Polars/Pandas 完成特征与标签，DuckDB 做本地查询，PyArrow 统一列式交换。
3. **策略层**：策略逻辑与数据加载分开；vn.py 和 Backtrader 分别通过 adapter 消费同一份规范数据。
4. **实验层**：记录数据版本、代码提交、参数、随机种子、费用、滑点、运行环境和输出指标。
5. **验证层**：时间序列切分、样本外验证、walk-forward、参数稳定性和压力测试。

## 4. 双引擎一致性规则

同一策略在两个引擎中可能因以下差异得到不同结果：下单生效时点、当前 K 线收盘价是否可成交、限价单穿透规则、手续费、滑点、最小价格变动、交易时段、复权、期货换月、无成交量 K 线处理。

因此每个跨引擎基准都必须固定：

- 同一份 canonical 数据及其校验和；
- 信号在 bar close 产生、最早在 next bar open 成交；
- 相同初始资金、合约乘数、手续费和滑点；
- 相同仓位取整与最小交易单位；
- 分别导出订单、成交、持仓和逐日净值后再比较。

允许浮点舍入误差，不允许靠调整参数让结果“看起来接近”。差异应形成可解释的 reconciliation 报告。

## 5. 目录规划

```text
data/raw/          原始数据，不可手工修改（不入 Git）
data/curated/      清洗后的 canonical Parquet（不入 Git）
notebooks/         探索和展示，不承载唯一实现
strategies/        vn.py 策略实现
backtrader_strategies/  Backtrader 策略实现
experiments/       可执行研究脚本；大结果不入 Git
src/               数据、特征、adapter、评估的可测试代码
.vntrader/         vn.py 本地 SQLite 与运行状态（不入 Git）
```

## 6. 迭代路线

### Phase 0：可复现研究工作台（当前）

- 固定 Python、vn.py、Backtrader 和核心科学计算依赖。
- 提供 vn.py/Backtrader 程序化回测、JupyterLab、诊断和测试命令。
- 默认 SQLite + Parquet + DuckDB，完全不安装交易 gateway。

### Phase 1：统一数据闭环

- 确定首个研究市场、频率和数据来源。
- 定义 canonical schema、时区、交易日历、复权/换月规则与质量检查。
- 实现 vn.py/Backtrader 两个 adapter，并用一个简单策略做成交级对账。

### Phase 2：实验与评估

- 建立实验 manifest 和结果 schema。
- 增加样本外、walk-forward、成本压力、参数敏感性和基准比较。
- 自动生成净值、回撤、换手、容量和稳定性报告。

### Phase 3：因子与组合研究

- 按实际需求启用 vn.py Alpha 或自有特征管线，而非一开始安装整套深度学习依赖。
- 建立截面因子、组合构建、约束优化和归因分析。
- 保持研究结果与任何未来执行系统物理隔离。

## 7. 下一项研究决策

Phase 1 需要明确三个输入：首个市场（如 A 股/国内期货/美股）、数据频率（日线/分钟/Tick）和可用数据源。它们决定交易日历、复权、费用、合约与数据质量规则。
