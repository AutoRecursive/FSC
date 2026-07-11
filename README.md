# FullySelfCapitalism

基于 [vn.py](https://github.com/vnpy/vnpy) 和 [Backtrader](https://github.com/mementum/backtrader) 的本地优先量化研究系统。目前是 Phase 0 研究环境：提供数据处理、程序化回测和双引擎实验基础，不包含交易 UI、实盘连接或自动下单。

## 已固定的环境

- macOS Apple Silicon
- Python 3.12（项目不使用系统的 Python 3.14）
- vn.py 4.4.0
- Backtrader 1.9.78.123
- `requirements.lock` 固定当前验证通过的完整依赖集
- SQLite 本地数据库
- Parquet + DuckDB 本地研究数据栈
- vn.py CTA 回测引擎、Backtrader 与 JupyterLab

## 安装

```bash
./scripts/setup_macos.sh
source .venv/bin/activate
python -m fully_self_capitalism.doctor
pytest
```

安装脚本优先复用本机已有的 Conda Python 3.12，只在项目中创建 `.venv`。如果机器路径不同，可显式指定：

```bash
PYTHON=/path/to/python3.12 ./scripts/setup_macos.sh
```

首次启动后，vn.py 的运行数据、日志、SQLite 数据库和策略配置位于 `.vntrader/`。这里可能包含敏感信息，默认不会被 Git 跟踪。

当前环境不安装任何 gateway 或交易 UI app。策略将按引擎分别放入 `strategies/` 和 `backtrader_strategies/`；共享的数据、特征和评估逻辑放入 `src/`，可执行研究放入 `experiments/`。Notebook 只用于探索和展示。

## 常用命令

| 命令 | 用途 |
| --- | --- |
| `./scripts/setup_macos.sh` | 创建或更新本地环境 |
| `python -m fully_self_capitalism.doctor` | 检查核心模块能否导入 |
| `jupyter lab` | 启动可选的交互研究环境 |
| `pytest` | 运行测试 |
| `ruff check src tests` | 运行静态检查 |

## A 股个人账户只做多研究

新增的周度多因子基线只做多股票，模拟 T+1、100 股整手、最低佣金、印花税、
过户费、滑点以及停牌/一字涨跌停。日线信号只使用决策日前已知数据，正常订单在下一
交易日开盘执行。

```powershell
python -m fully_self_capitalism.data.baostock --start 2010-01-01 --end 2026-06-30
python experiments/a_share_long_only.py `
  --data data/curated/baostock/daily.parquet `
  --output experiments/results/a_share_long_only
```

BaoStock 免费接口生成的元数据会明确标记历史退市证券和历史行业映射不完整，因此默认
结果只能用于探索，不能标记为最终验收通过。研究门槛是锁定样本外年化收益不低于 8%、
最大回撤不超过 20%，不是未来收益承诺。

多资产低回撤研究使用普通宽基、行业、国债、货币和黄金 ETF：

```powershell
python experiments/multi_asset_defensive.py
```

该实验优先控制回撤，不使用期权、期货、融券或杠杆 ETF。

支付宝场外基金的四资产周/月对照：

```powershell
python experiments/alipay_fund_allocation.py
```

该实验将沪深 300、债券、黄金和货币 ETF 净值作为场外基金代理，并模拟持有期赎回费和
C 类销售服务费。

## 示例研究

沪深300 ETF 配对策略使用 `510300` 与 `159919` 的前复权日线、滚动对冲比率、价差 Z-score、下一交易日开盘执行、100 份整数交易单位和双边交易成本：

```bash
python experiments/csi300_etf_pairs.py
```

输出保存在 `experiments/results/csi300_etf_pairs/`。这是统计套利研究基线，不代表无风险套利；分钟级价差、申赎、停牌、实际盘口冲击和最低佣金尚未进入当前日线模型。

首轮结论和成本敏感性见 [研究报告](docs/research/csi300_etf_pairs.md)。

## ETF 板块轮动研究

广义板块 ETF 研究同时检验 5、10、20 日自身动量和板块间正负领先关系，并使用移动
区块 bootstrap、FDR 校正和锁定样本外组合验证。运行命令：

```powershell
python experiments/etf_sector_rotation.py `
  --capital 300000 `
  --bootstrap-resamples 2000 `
  --output experiments/results/etf-sector-rotation
```

首轮发现少量统计关系，但没有观察到相对纯动量组合的增量。详见
[ETF 板块轮动报告](docs/research/etf-sector-rotation.md)。

## 支付宝可映射的长周期动量

大范围研究将 44 只普通零售 ETF 聚成 42 个方向，以 2015–2024 多轮 walk-forward 优化
并保留 2025–2026 锁定测试。策略按支付宝未知净值、赎回到账、持有期赎回费和服务费
模拟，输出方向级人工操作表，不假设可以直接场内交易。

当前优化已在连续两轮无明显提升后停止。候选为 120 日月度动量、40% 股票风险预算；
同时保留 40/40/10/10 股债金货币固定配置。详见
[支付宝长周期动量报告](docs/research/alipay-accessible-momentum.md)。

详细的职责边界、安全原则和迭代路线见 [架构设计](docs/architecture.md)。

> 本项目是研究工具，不构成投资建议。回测结果不是未来收益的保证。
