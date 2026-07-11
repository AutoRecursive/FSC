# 普通 ETF 多资产防守策略 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现并回测只做多普通 ETF 的趋势过滤、倒数波动率和回撤控制组合，优先验证最大回撤 15% 的硬门槛。

**Architecture:** `multi_asset.py` 负责滞后信号、类别约束和风险缩放，`multi_asset_backtest.py` 负责月度订单与净值状态，实验脚本在相同数据上运行完整策略及三个基准。模块只消费规范化的 ETF 日线表，不依赖个股选股代码。

**Tech Stack:** Python 3.12、pandas、NumPy、SciPy、pytest、Ruff

---

### Task 1: ETF 配置、趋势缓冲和资格

**Files:**
- Create: `src/fully_self_capitalism/research/multi_asset.py`
- Test: `tests/test_multi_asset.py`

- [ ] 写失败测试：验证上市前/不足 200 日不可选，价格高于 10 月均线 1% 后进入、均线正负 1% 缓冲区保持状态、低于 -1% 后退出。
- [ ] Run: `.\.venv\Scripts\python -m pytest tests/test_multi_asset.py -v`；Expected: missing module failure。
- [ ] 实现冻结的 `AssetSpec`、`DefensiveSettings` 和无前视 `trend_eligibility`。
- [ ] Run: `.\.venv\Scripts\python -m pytest tests/test_multi_asset.py -q; .\.venv\Scripts\ruff check src tests`；Expected: PASS。
- [ ] Commit: `git commit -m "feat: add buffered ETF trend eligibility"`。

### Task 2: 受约束风险预算

**Files:**
- Modify: `src/fully_self_capitalism/research/multi_asset.py`
- Test: `tests/test_multi_asset.py`

- [ ] 写失败测试：验证倒数 60 日波动率权重满足股票 60%、债券 80%、黄金 20%、行业 20%、单 ETF 30% 上限，相关性超过 0.6 的防守资产不增配，估计波动超过 8% 时权重只缩减。
- [ ] Run targeted test and confirm expected missing-function failure。
- [ ] 实现 `allocate_risk_budget`，未分配权重进入短债代理或现金，禁止负权重和杠杆。
- [ ] Run tests and Ruff, then commit `feat: allocate constrained ETF risk budgets`。

### Task 3: 回撤状态机和月度执行

**Files:**
- Create: `src/fully_self_capitalism/research/multi_asset_backtest.py`
- Test: `tests/test_multi_asset_backtest.py`

- [ ] 写失败测试：验证四档回撤乘数 1/0.75/0.5/0、风险恢复 0.5/1 两步、普通订单只在月末后执行、权重差不足 5% 不成交。
- [ ] Run targeted test and confirm expected missing-module failure。
- [ ] 实现 `DrawdownController` 和 `backtest_defensive_etfs`，记录现金、持仓、费用、目标与实际权重、回撤事件。
- [ ] Run targeted and full tests, Ruff, then commit `feat: backtest defensive ETF allocation`。

### Task 4: 数据、基准和冻结回测

**Files:**
- Create: `experiments/multi_asset_defensive.py`
- Create: `docs/research/multi-asset-defensive.md`
- Modify: `README.md`

- [ ] 下载并缓存宽基、红利、行业、国债、货币和黄金 ETF 日线；保存来源、上市日期和探索性限制。
- [ ] 在相同起止日期和成本上运行沪深 300 买入持有、40/40/20、纯倒数波动率和完整策略。
- [ ] 输出年化收益、波动率、最大回撤、年度收益、权重、费用、换手和回撤事件。
- [ ] 将结果写入研究报告，无论结果如何不修改冻结阈值重跑。
- [ ] Run: `.\.venv\Scripts\python -m pytest -q; .\.venv\Scripts\ruff check src tests experiments; git diff --check`；Expected: all pass。
- [ ] Commit: `git commit -m "docs: report multi-asset defensive results"`。
