# 支付宝简化基金组合 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在相同基金净值代理和场外费用模型下比较固定配置、月度风险预算、机械周度和周度缓冲四类支付宝可执行组合。

**Architecture:** `fund_execution.py` 独立模拟申购确认、赎回到账、持有期费用和销售服务费；`simple_fund_allocation.py` 生成固定或倒数波动率目标；事件回测器组合二者并记录净值、费用、持有期和订单。实验脚本分别使用红利与沪深 300 股票代理运行全部方案。

**Tech Stack:** Python 3.12、pandas、NumPy、pytest、Ruff

---

### Task 1: 场外基金费用与确认模型

**Files:**
- Create: `src/fully_self_capitalism/research/fund_execution.py`
- Test: `tests/test_fund_execution.py`

- [ ] 写失败测试：不足 7 日赎回费 1.5%、7–29 日 0.5%、30 日后 0%；赎回资金两个交易日后可用；销售服务费逐日扣除。
- [ ] 运行测试并确认缺少模块失败。
- [ ] 实现 `FundFeeModel`、持仓批次和确认/到账事件队列。
- [ ] 运行测试、Ruff 并提交 `feat: model retail fund settlement and fees`。

### Task 2: 四类资产目标生成

**Files:**
- Create: `src/fully_self_capitalism/research/simple_fund_allocation.py`
- Test: `tests/test_simple_fund_allocation.py`

- [ ] 写失败测试：固定 30/45/15/10；倒数波动率满足股票 50%、债券 70%、黄金 20%；趋势不合格预算进入货币资产。
- [ ] 实现固定配置与趋势过滤风险预算，全部信号滞后一日。
- [ ] 运行测试、Ruff 并提交 `feat: generate simple fund allocation targets`。

### Task 3: 月度、机械周度与周度缓冲回测

**Files:**
- Create: `src/fully_self_capitalism/research/fund_allocation_backtest.py`
- Test: `tests/test_fund_allocation_backtest.py`

- [ ] 写失败测试：月度只在月末生成信号；周度只在周末；缓冲差异不足 10% 不交易；每周最多两类；14 日最短持有期；10% 回撤覆盖持有期。
- [ ] 实现四种策略模式、回撤状态机和场外执行事件。
- [ ] 运行定向及全套测试、Ruff 并提交 `feat: backtest buffered retail fund allocation`。

### Task 4: 八组冻结对照与报告

**Files:**
- Create: `experiments/alipay_fund_allocation.py`
- Create: `docs/research/alipay-fund-allocation.md`
- Modify: `README.md`

- [ ] 使用红利和沪深 300 股票代理，分别运行四种策略及双倍费用压力。
- [ ] 输出年化收益、波动率、最大回撤、费用、交易次数、平均持有期和资产权重。
- [ ] 记录结果与数据代理限制，不针对诊断期调参。
- [ ] 运行全套测试、Ruff、diff check 并提交 `docs: report Alipay fund allocation results`。
