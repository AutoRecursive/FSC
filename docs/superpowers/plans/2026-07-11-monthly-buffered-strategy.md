# A 股月度缓冲策略 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将周度全量重排策略升级为月度换仓、前 8/前 20 持仓缓冲、20 日最短持有和 100%/50%/0% 三级风险仓位，并运行一次冻结规则的探索复核。

**Architecture:** 特征模块新增行业强度、市场宽度和波动率状态；组合模块接受当前持仓及持有天数，返回保留与新增目标；回测器只在月末生成普通订单，并维护持仓年龄。原撮合器继续负责 T+1、整手、费用和不可成交。

**Tech Stack:** Python 3.12、pandas、NumPy、pytest、Ruff

---

### Task 1: 上市日数与三级风险状态

**Files:**
- Modify: `src/fully_self_capitalism/a_share/features.py`
- Modify: `src/fully_self_capitalism/a_share/models.py`
- Test: `tests/a_share/test_features.py`

- [ ] **Step 1: 写失败测试**

新增测试构造 300 日、20 只股票的上涨/下跌/高波动场景，断言 `compute_risk_exposure` 分别返回 `1.0`、`0.5`、`0.0`；再断言 `compute_features` 产生 `listing_days`，且小于 250 日的行不可交易。

- [ ] **Step 2: 验证失败**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_features.py -v`
Expected: FAIL because `compute_risk_exposure` and `listing_days` behavior are missing

- [ ] **Step 3: 最小实现**

在 `StrategySettings` 增加 `breadth_window=120`、`risk_volatility_window=20`、`risk_percentile_window=252`、`risk_volatility_quantile=0.8`。`compute_features` 优先使用输入的 `listing_days`，缺少时按每只股票累计观测数计算，并将 `listing_days >= minimum_listing_days` 纳入 `tradable`。新增 `compute_risk_exposure(frame, index_close, settings)`，所有条件先 `shift(1)`：指数高于 200 日均线、股票高于 120 日均线的比例至少 50%、指数 20 日波动不高于过去 252 日的 80% 分位；满足 3/2/0-1 项映射为 1/0.5/0。

- [ ] **Step 4: 验证并提交**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_features.py -q; .\.venv\Scripts\ruff check src tests`
Expected: PASS and `All checks passed!`

Run: `git add src/fully_self_capitalism/a_share/models.py src/fully_self_capitalism/a_share/features.py tests/a_share/test_features.py && git commit -m "feat: add three-level market risk regime"`

### Task 2: 行业强度与有条件偏好

**Files:**
- Modify: `src/fully_self_capitalism/a_share/features.py`
- Modify: `src/fully_self_capitalism/a_share/portfolio.py`
- Test: `tests/a_share/test_portfolio.py`

- [ ] **Step 1: 写失败测试**

新增两个汽车候选：基础分相同，一个 `industry_strength_rank=0.8`、另一个行业排名为 0.4；断言只有强行业获得偏好加分。新增未来价格扰动测试，断言过去日期的 `industry_strength_rank` 不变。

- [ ] **Step 2: 验证失败**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_portfolio.py -v`
Expected: FAIL because industry strength gating is absent

- [ ] **Step 3: 最小实现**

`compute_features` 按 `date, industry` 计算个股动量中位数，再按日期计算百分位 `industry_strength_rank`。`select_targets` 仅当该值不低于 0.5 时调用行业偏好加分；没有该列时不加分，保持保守降级。

- [ ] **Step 4: 验证并提交**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_features.py tests/a_share/test_portfolio.py -q; .\.venv\Scripts\ruff check src tests`
Expected: PASS and `All checks passed!`

Run: `git add src/fully_self_capitalism/a_share/features.py src/fully_self_capitalism/a_share/portfolio.py tests/a_share/test_features.py tests/a_share/test_portfolio.py && git commit -m "feat: gate industry preference by relative strength"`

### Task 3: 前 8/前 20 持仓缓冲

**Files:**
- Modify: `src/fully_self_capitalism/a_share/models.py`
- Modify: `src/fully_self_capitalism/a_share/portfolio.py`
- Test: `tests/a_share/test_portfolio.py`

- [ ] **Step 1: 写失败测试**

构造 25 只候选及当前持仓：排名 12 且持有 30 日的股票必须保留；排名 21 且持有 30 日的股票必须退出；排名 21 但仅持有 10 日的股票必须保留；`risk_exposure=0` 时全部目标为空。

- [ ] **Step 2: 验证失败**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_portfolio.py -v`
Expected: FAIL because buffered selection API is missing

- [ ] **Step 3: 最小实现**

在设置中增加 `buy_rank=8`、`hold_rank=20`、`minimum_holding_days=20`。新增 `select_buffered_targets(candidates, settings, risk_exposure, current_holdings, holding_days)`：风险为 0 时返回空目标；按基础最终分稳定排名；先保留排名不低于前 20 或尚未达到最短持有期且仍可交易的持仓，再用前 8 补足最多 8 只；应用单股和行业上限。

- [ ] **Step 4: 验证并提交**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_portfolio.py -q; .\.venv\Scripts\ruff check src tests`
Expected: PASS and `All checks passed!`

Run: `git add src/fully_self_capitalism/a_share/models.py src/fully_self_capitalism/a_share/portfolio.py tests/a_share/test_portfolio.py && git commit -m "feat: add buffered monthly portfolio selection"`

### Task 4: 月度回测与持仓年龄

**Files:**
- Modify: `src/fully_self_capitalism/a_share/backtest.py`
- Test: `tests/a_share/test_backtest.py`

- [ ] **Step 1: 写失败测试**

在合成行情中断言普通信号日期全部是各月最后一个交易日，成交日期是其后第一个交易日；断言连续两个月处于缓冲区的持仓不会因微小名次变化卖出；构造风险仓位为 0 的场景，断言即使未满 20 日也会提交卖单。

- [ ] **Step 2: 验证失败**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_backtest.py -v`
Expected: FAIL because the current backtest rebalances weekly and has no holding-age state

- [ ] **Step 3: 最小实现**

将信号日改为按 `date.to_period("M")` 分组的最后交易日；调用 `compute_risk_exposure` 和 `select_buffered_targets`；每日为非零持仓累加 `holding_days`，新买入置 0，完全卖出后移除；风险 0 目标覆盖最短持有期。`fills` 增加 `reason`，区分 `monthly_rebalance` 与 `risk_off`。

- [ ] **Step 4: 验证并提交**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_backtest.py -q; .\.venv\Scripts\python -m pytest -q; .\.venv\Scripts\ruff check src tests experiments`
Expected: all tests pass and Ruff passes

Run: `git add src/fully_self_capitalism/a_share/backtest.py tests/a_share/test_backtest.py && git commit -m "feat: rebalance buffered strategy monthly"`

### Task 5: 报告换手与风险状态

**Files:**
- Modify: `experiments/a_share_long_only.py`
- Modify: `src/fully_self_capitalism/a_share/evaluation.py`
- Test: `tests/a_share/test_evaluation.py`

- [ ] **Step 1: 写失败测试**

新增 `summarize_trading(fills, equity)` 测试，给定两笔成交断言返回成交笔数、成交额、费用和年化成交额/平均净值；新增风险状态时间占比测试，断言三个比例之和为 1。

- [ ] **Step 2: 验证失败**

Run: `.\.venv\Scripts\python -m pytest tests/a_share/test_evaluation.py -v`
Expected: FAIL because reporting helpers are missing

- [ ] **Step 3: 最小实现**

实现交易汇总与风险状态占比，将其写入 `metrics.json` 和 `report.md`。报告与首轮 5,865 笔成交、2.48 亿元成交额、13.93 万元费用比较降幅，并将 2023-2026 标为“诊断复核”而不是“锁定测试”。

- [ ] **Step 4: 验证并提交**

Run: `.\.venv\Scripts\python -m pytest -q; .\.venv\Scripts\ruff check src tests experiments; git diff --check`
Expected: all checks pass

Run: `git add experiments/a_share_long_only.py src/fully_self_capitalism/a_share/evaluation.py tests/a_share/test_evaluation.py && git commit -m "feat: report monthly strategy turnover and regimes"`

### Task 6: 冻结规则探索复核

**Files:**
- Generated: `experiments/results/a-share-monthly-buffered/`（Git 忽略）
- Create: `docs/research/a-share-monthly-buffered.md`

- [ ] **Step 1: 运行一次基准与双倍成本情景**

Run: `.\.venv\Scripts\python experiments/a_share_long_only.py --capital 300000 --data data/curated/tencent-exploratory/daily.parquet --output experiments/results/a-share-monthly-buffered`
Expected: generates metrics, equity, fills, holdings and report for both cost scenarios

- [ ] **Step 2: 对照首轮并记录结论**

将年化收益、回撤、成交笔数、成交额、费用和风险状态占比写入 `docs/research/a-share-monthly-buffered.md`。无论结果如何，不修改冻结参数并重跑。

- [ ] **Step 3: 最终验证与提交**

Run: `.\.venv\Scripts\python -m pytest -q; .\.venv\Scripts\ruff check src tests experiments; git diff --check`
Expected: all checks pass

Run: `git add docs/research/a-share-monthly-buffered.md && git commit -m "docs: report monthly buffered strategy results"`
