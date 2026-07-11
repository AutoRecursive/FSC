# A 股个人账户只做多策略 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个基于历史时点股票池、周度趋势/低波动排名和市场风控的 A 股只做多研究管线，并用真实个人账户约束验证 8% 年化与 20% 回撤门槛。

**Architecture:** BaoStock 适配器把历史日线和历史时点证券列表写入本地 Parquet；纯函数模块依次计算可交易股票池、滞后特征、目标组合和次日成交。事件驱动回测器维护现金、持仓与 T+1 可卖数量，评估模块只读取成交后的净值和订单记录。

**Tech Stack:** Python 3.12、pandas、NumPy、PyArrow/Parquet、BaoStock、pytest、Ruff

---

## 文件结构

- `src/fully_self_capitalism/a_share/models.py`：策略、费用、组合和结果数据模型。
- `src/fully_self_capitalism/a_share/features.py`：无前视市场状态及个股横截面评分。
- `src/fully_self_capitalism/a_share/portfolio.py`：周度目标权重和行业偏好约束。
- `src/fully_self_capitalism/a_share/execution.py`：现金、整手、T+1、费用和不可成交模拟。
- `src/fully_self_capitalism/a_share/backtest.py`：按交易日编排特征、组合和执行。
- `src/fully_self_capitalism/a_share/evaluation.py`：绩效、年度分解和验收判断。
- `src/fully_self_capitalism/data/baostock.py`：历史时点股票池及日线缓存适配器。
- `experiments/a_share_long_only.py`：数据准备、时间切分、基线实验和报告入口。
- `tests/a_share/`：以上模块的无前视、组合、撮合和端到端测试。

### Task 1: 配置与核心模型

**Files:**
- Modify: `pyproject.toml`
- Create: `src/fully_self_capitalism/a_share/__init__.py`
- Create: `src/fully_self_capitalism/a_share/models.py`
- Test: `tests/a_share/test_models.py`

- [ ] **Step 1: 写失败测试**

```python
from dataclasses import FrozenInstanceError
import pytest
from fully_self_capitalism.a_share.models import CostModel, StrategySettings

def test_settings_reject_invalid_limits() -> None:
    with pytest.raises(ValueError, match="max_stock_weight"):
        StrategySettings(max_stock_weight=0)

def test_cost_model_is_immutable() -> None:
    costs = CostModel()
    with pytest.raises(FrozenInstanceError):
        costs.commission_rate = 0.0
```

- [ ] **Step 2: 验证测试因模块缺失而失败**

Run: `python -m pytest tests/a_share/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: fully_self_capitalism.a_share`

- [ ] **Step 3: 添加依赖与最小模型**

在 `pyproject.toml` 运行时依赖中加入 `baostock>=0.8.9,<0.9` 和显式的 `pandas>=2.2,<3`。创建冻结的 `CostModel`，默认佣金万 2.5、最低 5 元、卖出印花税万 5、过户费十万 1、滑点 5 bps；创建冻结的 `StrategySettings`，包含 `lookback_days=120`、`skip_days=5`、`volatility_days=60`、`market_ma_days=200`、`holdings=8`、`max_stock_weight=0.15`、`max_industry_weight=0.35`、`lot_size=100`、`industry_tilt=0.05`，并在 `__post_init__` 校验窗口、权重和持仓数为有效值。

- [ ] **Step 4: 运行模型测试和静态检查**

Run: `python -m pytest tests/a_share/test_models.py -v && ruff check src tests`
Expected: PASS and `All checks passed!`

- [ ] **Step 5: 提交**

Run: `git add pyproject.toml src/fully_self_capitalism/a_share tests/a_share/test_models.py && git commit -m "feat: add A-share strategy models"`

### Task 2: 无前视特征与市场状态

**Files:**
- Create: `src/fully_self_capitalism/a_share/features.py`
- Test: `tests/a_share/test_features.py`

- [ ] **Step 1: 写无前视失败测试**

```python
import numpy as np
import pandas as pd
from fully_self_capitalism.a_share.features import compute_features
from fully_self_capitalism.a_share.models import StrategySettings

def test_future_prices_do_not_change_past_scores() -> None:
    dates = pd.date_range("2020-01-01", periods=260, freq="B")
    frame = pd.DataFrame({"date": dates, "code": "sh.600000", "close": np.arange(260) + 10.0,
                          "volume": 1_000_000, "industry": "银行"})
    baseline = compute_features(frame, StrategySettings())
    changed = frame.copy()
    changed.loc[changed.index[-1], "close"] *= 10
    actual = compute_features(changed, StrategySettings())
    pd.testing.assert_frame_equal(baseline.iloc[:-1], actual.iloc[:-1])
```

- [ ] **Step 2: 验证失败**

Run: `python -m pytest tests/a_share/test_features.py -v`
Expected: FAIL because `compute_features` is missing

- [ ] **Step 3: 实现滞后特征**

实现每只股票的 `momentum = close.shift(1 + skip_days) / close.shift(1 + lookback_days) - 1`、`volatility`（滞后一日收益的 60 日标准差）、20 日平均成交额排名和横截面百分位。综合分为 `0.6 * momentum_rank + 0.4 * (1 - volatility_rank)`。实现宽基指数 `close.shift(1) > rolling_mean.shift(1)` 的市场状态，确保信号日不读取次日或执行日信息。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/a_share/test_features.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

Run: `git add src/fully_self_capitalism/a_share/features.py tests/a_share/test_features.py && git commit -m "feat: compute lagged A-share ranking features"`

### Task 3: 周度组合构建

**Files:**
- Create: `src/fully_self_capitalism/a_share/portfolio.py`
- Test: `tests/a_share/test_portfolio.py`

- [ ] **Step 1: 写约束失败测试**

```python
import pandas as pd
from fully_self_capitalism.a_share.models import StrategySettings
from fully_self_capitalism.a_share.portfolio import select_targets

def test_targets_respect_stock_and_industry_caps() -> None:
    rows = [{"code": f"sz.{i:06d}", "industry": "汽车" if i < 4 else "银行",
             "score": 1 - i / 20, "tradable": True} for i in range(12)]
    targets = select_targets(pd.DataFrame(rows), StrategySettings())
    assert targets["weight"].max() <= 0.15
    assert targets.groupby("industry")["weight"].sum().max() <= 0.35 + 1e-12
```

- [ ] **Step 2: 验证失败**

Run: `python -m pytest tests/a_share/test_portfolio.py -v`
Expected: FAIL because `select_targets` is missing

- [ ] **Step 3: 实现确定性选择器**

对汽车、半导体、电子分别加 `0.05`、`0.03`、`0.01` 分数，但将最终分数限制在 `[0, 1.05]`。按最终分数和代码稳定排序，跳过不可交易证券，逐只加入且不突破 15% 单股和 35% 行业上限，最多 8 只；剩余权重为现金。市场状态为弱时把股票总权重乘以 0.5。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/a_share/test_portfolio.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

Run: `git add src/fully_self_capitalism/a_share/portfolio.py tests/a_share/test_portfolio.py && git commit -m "feat: build constrained weekly portfolios"`

### Task 4: 个人账户成交模拟

**Files:**
- Create: `src/fully_self_capitalism/a_share/execution.py`
- Test: `tests/a_share/test_execution.py`

- [ ] **Step 1: 写撮合失败测试**

```python
from fully_self_capitalism.a_share.execution import Broker
from fully_self_capitalism.a_share.models import CostModel

def test_buy_uses_board_lots_and_minimum_commission() -> None:
    broker = Broker(cash=100_000, costs=CostModel())
    fill = broker.buy("sh.600000", target_value=10_050, open_price=10.0, tradable=True)
    assert fill.shares == 1_000
    assert fill.fee >= 5.0

def test_same_day_purchase_is_not_sellable() -> None:
    broker = Broker(cash=100_000, costs=CostModel())
    broker.buy("sh.600000", 10_000, 10.0, tradable=True)
    assert broker.sell("sh.600000", 1_000, 10.0, tradable=True).shares == 0
```

- [ ] **Step 2: 验证失败**

Run: `python -m pytest tests/a_share/test_execution.py -v`
Expected: FAIL because `Broker` is missing

- [ ] **Step 3: 实现 Broker**

实现 `Fill(code, side, shares, price, fee, reason)`、现金和每只证券的总持仓/可卖持仓。买入按 100 股向下取整并预留费用；卖出不超过可卖数量。`start_day()` 将昨日持仓转为可卖。费用按成交额计算，佣金取比例和 5 元较大值，卖出加印花税，沪深交易都计配置的过户费。`tradable=False` 时返回零成交和原因，不改变账户。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/a_share/test_execution.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

Run: `git add src/fully_self_capitalism/a_share/execution.py tests/a_share/test_execution.py && git commit -m "feat: simulate A-share retail execution"`

### Task 5: 端到端回测与评估

**Files:**
- Create: `src/fully_self_capitalism/a_share/backtest.py`
- Create: `src/fully_self_capitalism/a_share/evaluation.py`
- Test: `tests/a_share/test_backtest.py`

- [ ] **Step 1: 写端到端失败测试**

```python
import numpy as np
import pandas as pd
from fully_self_capitalism.a_share.backtest import run_backtest
from fully_self_capitalism.a_share.models import CostModel, StrategySettings

def synthetic_market() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=300, freq="B")
    rows = []
    for number in range(10):
        close = 10 + number + np.arange(len(dates)) * (0.01 + number / 10_000)
        rows.extend({"date": date, "code": f"sz.{number:06d}", "industry": "电子",
                     "open": price, "close": price, "volume": 1_000_000,
                     "tradable": True, "at_limit_up": False, "at_limit_down": False}
                    for date, price in zip(dates, close, strict=True))
    return pd.DataFrame(rows)

def test_orders_execute_after_signal_and_equity_is_finite() -> None:
    market = synthetic_market()
    result = run_backtest(market, StrategySettings(), CostModel(), 200_000)
    assert result.equity["equity"].notna().all()
    assert (result.fills["date"] > result.fills["signal_date"]).all()
    assert result.equity["cash"].ge(0).all()
```

- [ ] **Step 2: 验证失败**

Run: `python -m pytest tests/a_share/test_backtest.py -v`
Expected: FAIL because `run_backtest` is missing

- [ ] **Step 3: 实现日循环和指标**

回测器在每周最后一个交易日收盘生成目标，在下一交易日开盘先卖后买；每日收盘按持仓市值记录净值。涨跌停、停牌或缺价的证券不可成交。评估输出年化收益、年化波动、最大回撤、收益/回撤比、换手、年度收益和是否通过 `annual_return >= 0.08 and max_drawdown >= -0.20 and return_drawdown_ratio >= 0.5`。

- [ ] **Step 4: 运行测试**

Run: `python -m pytest tests/a_share/test_backtest.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

Run: `git add src/fully_self_capitalism/a_share/backtest.py src/fully_self_capitalism/a_share/evaluation.py tests/a_share/test_backtest.py && git commit -m "feat: add weekly long-only backtest"`

### Task 6: BaoStock 历史数据缓存

**Files:**
- Create: `src/fully_self_capitalism/data/__init__.py`
- Create: `src/fully_self_capitalism/data/baostock.py`
- Test: `tests/data/test_baostock.py`

- [ ] **Step 1: 写解析与缓存失败测试**

```python
from fully_self_capitalism.data.baostock import normalize_daily

def test_normalize_daily_marks_untradable_and_numeric() -> None:
    frame = normalize_daily([{"date": "2024-01-02", "code": "sh.600000", "open": "10",
                              "close": "10.2", "volume": "0", "tradestatus": "0", "isST": "0"}])
    assert frame.loc[0, "close"] == 10.2
    assert not bool(frame.loc[0, "tradable"])
```

- [ ] **Step 2: 验证失败**

Run: `python -m pytest tests/data/test_baostock.py -v`
Expected: FAIL because adapter is missing

- [ ] **Step 3: 实现适配器和 CLI 可调用函数**

封装登录/登出；用 `query_all_stock(date)` 获取历史时点代码，用 `query_history_k_data_plus` 请求 `date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,pctChg,isST`。按代码和年份分页写入 `data/raw/baostock/`，规范化后写入 `data/curated/baostock/daily.parquet`。下载支持断点续传，不覆盖已有原始文件；失败时保留已完成缓存并抛出包含代码和日期的异常。

- [ ] **Step 4: 运行离线单元测试**

Run: `python -m pytest tests/data/test_baostock.py -v`
Expected: PASS without network access

- [ ] **Step 5: 提交**

Run: `git add src/fully_self_capitalism/data tests/data/test_baostock.py && git commit -m "feat: cache historical BaoStock data"`

### Task 7: 实验入口、时间切分和报告

**Files:**
- Create: `experiments/a_share_long_only.py`
- Create: `tests/a_share/test_evaluation.py`
- Modify: `README.md`

- [ ] **Step 1: 写时间切分和验收失败测试**

```python
from fully_self_capitalism.a_share.evaluation import split_periods

def test_periods_are_disjoint_and_test_is_last() -> None:
    periods = split_periods("2010-01-01", "2026-06-30")
    assert periods.train.end < periods.validation.start
    assert periods.validation.end < periods.test.start
    assert periods.test.end == "2026-06-30"
```

- [ ] **Step 2: 验证失败**

Run: `python -m pytest tests/a_share/test_evaluation.py -v`
Expected: FAIL because `split_periods` is missing

- [ ] **Step 3: 实现实验命令**

固定训练期为 2010-01-01 至 2018-12-31、验证期为 2019-01-01 至 2022-12-31、锁定测试期为 2023-01-01 至数据截止日。命令接受 `--capital`、`--data`、`--output`，分别运行 10 万、30 万、50 万基准成本以及成本翻倍情景，输出 `metrics.json`、`equity.parquet`、`fills.parquet`、`holdings.parquet` 和 `report.md`。报告醒目标明数据缺少历史退市证券或历史行业映射时只能视为探索结果。

- [ ] **Step 4: 更新 README 并运行全套验证**

Run: `python -m pytest -q && ruff check src tests experiments && git diff --check`
Expected: all tests pass, Ruff prints `All checks passed!`, and diff check is empty

- [ ] **Step 5: 提交**

Run: `git add experiments/a_share_long_only.py tests/a_share/test_evaluation.py README.md && git commit -m "feat: add reproducible A-share strategy experiment"`

### Task 8: 下载数据并执行锁定研究

**Files:**
- Generated: `data/raw/baostock/`（Git 忽略）
- Generated: `data/curated/baostock/daily.parquet`（Git 忽略）
- Generated: `experiments/results/a_share_long_only/`（Git 忽略）
- Create: `docs/research/a-share-long-only.md`

- [ ] **Step 1: 创建隔离环境并安装锁定依赖**

Run: `python -m venv .venv; .\.venv\Scripts\python -m pip install -e ".[dev]"`
Expected: installation completes with Python 3.12

- [ ] **Step 2: 下载历史数据**

Run: `.\.venv\Scripts\python -m fully_self_capitalism.data.baostock --start 2010-01-01 --end 2026-06-30`
Expected: curated Parquet exists and contains multiple historical dates and securities

- [ ] **Step 3: 运行预先声明的训练和验证研究**

Run: `.\.venv\Scripts\python experiments/a_share_long_only.py --capital 300000 --data data/curated/baostock/daily.parquet --output experiments/results/a_share_long_only`
Expected: report includes train, validation, test, annual breakdown, costs, turnover and drawdown

- [ ] **Step 4: 记录结论，不针对测试期调参**

将完整结果和数据限制写入 `docs/research/a-share-long-only.md`。若任一锁定验收指标不通过，明确记录失败和下一项可独立研究的假设；不修改参数并重跑锁定期。

- [ ] **Step 5: 最终验证和提交研究结论**

Run: `.\.venv\Scripts\python -m pytest -q; .\.venv\Scripts\ruff check src tests experiments; git diff --check`
Expected: all tests and checks pass

Run: `git add docs/research/a-share-long-only.md && git commit -m "docs: report A-share strategy results"`
