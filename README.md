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

## 示例研究

沪深300 ETF 配对策略使用 `510300` 与 `159919` 的前复权日线、滚动对冲比率、价差 Z-score、下一交易日开盘执行、100 份整数交易单位和双边交易成本：

```bash
python experiments/csi300_etf_pairs.py
```

输出保存在 `experiments/results/csi300_etf_pairs/`。这是统计套利研究基线，不代表无风险套利；分钟级价差、申赎、停牌、实际盘口冲击和最低佣金尚未进入当前日线模型。

首轮结论和成本敏感性见 [研究报告](docs/research/csi300_etf_pairs.md)。

详细的职责边界、安全原则和迭代路线见 [架构设计](docs/architecture.md)。

> 本项目是研究工具，不构成投资建议。回测结果不是未来收益的保证。
