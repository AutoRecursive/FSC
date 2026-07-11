# Alipay-Accessible Long-Horizon Momentum Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a long-history, bull/bear walk-forward momentum strategy that ordinary retail investors can map to Alipay index or ETF feeder funds, optimizing only inside declared training/validation ranges until two rounds show no material improvement.

**Architecture:** Integrate the existing ETF sector-rotation data primitives with the existing Alipay fund execution model. A point-in-time direction universe feeds nested walk-forward model selection; frozen outer windows feed the Alipay NAV/fee simulator and a recommendation renderer. Every optimization round writes a ledger so locked test data cannot silently influence later candidates.

**Tech Stack:** Python 3.12, pandas, NumPy, SciPy, PyArrow/Parquet, requests, pytest, Ruff

---

## File Map

- `src/fully_self_capitalism/alipay_momentum/models.py`: immutable universe, candidate, window, fee, and stopping records.
- `src/fully_self_capitalism/alipay_momentum/universe.py`: retail-access filters and ETF-to-direction grouping.
- `src/fully_self_capitalism/alipay_momentum/history.py`: point-in-time direction proxies and early index/ETF coverage flags.
- `src/fully_self_capitalism/alipay_momentum/signals.py`: 5/10/20/40/60/120-day relative and absolute momentum.
- `src/fully_self_capitalism/alipay_momentum/walk_forward.py`: nested windows, candidate selection, locked outer evaluation, and optimization ledger.
- `src/fully_self_capitalism/alipay_momentum/strategy.py`: Top-K, trend, buffer, risk-budget, and fallback targets.
- `src/fully_self_capitalism/alipay_momentum/execution.py`: adapter over the existing Alipay fund confirmation and fee engine.
- `src/fully_self_capitalism/alipay_momentum/evaluation.py`: window, regime, benchmark, fee, and parameter-stability metrics.
- `src/fully_self_capitalism/alipay_momentum/recommendation.py`: direction-level Alipay mapping and monthly manual action sheet.
- `experiments/alipay_accessible_momentum.py`: reproducible discovery, optimization, locked test, and report command.
- `tests/alipay_momentum/`: unit, leakage, walk-forward, optimization-stop, execution, and end-to-end tests.

### Task 1: Integrate Existing Research Foundations

**Files:**
- Merge source: `feature/alipay-fund-allocation`
- Merge source: `feature/etf-sector-rotation`
- Test: existing `tests/sector_rotation/`, `tests/test_fund_execution.py`, `tests/test_fund_allocation_backtest.py`

- [ ] **Step 1: Merge both completed feature branches into the new worktree branch**

Run: `git merge --no-ff feature/alipay-fund-allocation`

Run: `git merge --no-ff feature/etf-sector-rotation`

Expected: both implementations are present; resolve only overlapping README/docs additions without dropping either research report.

- [ ] **Step 2: Run the integrated baseline tests**

Run: `python -m pytest -q tests/sector_rotation tests/test_fund_execution.py tests/test_fund_allocation_backtest.py tests/test_simple_fund_allocation.py`

Expected: PASS with zero failures.

- [ ] **Step 3: Commit conflict resolutions if Git did not create merge commits automatically**

Run: `git add README.md docs src tests experiments && git commit -m "merge: integrate ETF and Alipay research foundations"`

### Task 2: Retail-Accessible Direction Universe

**Files:**
- Create: `src/fully_self_capitalism/alipay_momentum/__init__.py`
- Create: `src/fully_self_capitalism/alipay_momentum/models.py`
- Create: `src/fully_self_capitalism/alipay_momentum/universe.py`
- Create: `tests/alipay_momentum/__init__.py`
- Create: `tests/alipay_momentum/test_universe.py`

- [ ] **Step 1: Write failing retail-access and de-duplication tests**

```python
def test_retail_filter_excludes_leverage_inverse_and_derivative_only_products():
    result = build_direction_universe(sample_products())
    assert set(result.symbol) == {"510300", "510500", "512000", "518880", "511010"}


def test_same_index_etfs_form_one_direction_and_cannot_repeat_in_top_k():
    result = build_direction_universe(two_csi300_etfs())
    assert result.direction.nunique() == 1
    assert set(result.symbol) == {"510300", "159919"}
```

- [ ] **Step 2: Run and verify missing-module failure**

Run: `python -m pytest tests/alipay_momentum/test_universe.py -v`

Expected: FAIL with `ModuleNotFoundError: fully_self_capitalism.alipay_momentum`.

- [ ] **Step 3: Implement models and deterministic grouping**

Create frozen `ProductSpec`, `DirectionSpec`, `MomentumCandidate`, `WalkForwardWindow`, and `OptimizationDecision`. Filter names/metadata containing leverage, inverse, short, futures-enhanced, margin-only, or qualified-investor restrictions. Normalize index names by removing fund-company and share-class tokens; use explicit aliases for CSI 300, CSI 500, CSI 1000, ChiNext, STAR 50, dividend, low-volatility, bond, gold, and major sector/theme families. Keep asset groups `a_share`, `bond`, `gold_commodity`, and `cross_border` separate.

- [ ] **Step 4: Run tests and Ruff**

Run: `python -m pytest tests/alipay_momentum/test_universe.py -v && ruff check src/fully_self_capitalism/alipay_momentum tests/alipay_momentum`

Expected: PASS and no diagnostics.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/alipay_momentum tests/alipay_momentum && git commit -m "feat: build retail-accessible fund directions"`

### Task 3: Long-History Point-in-Time Proxies

**Files:**
- Create: `src/fully_self_capitalism/alipay_momentum/history.py`
- Create: `tests/alipay_momentum/test_history.py`

- [ ] **Step 1: Write failing historical eligibility tests**

```python
def test_future_etf_never_backfills_direction_history():
    proxy = build_direction_history(sample_history(), minimum_history=120)
    assert not proxy.loc[proxy.date < pd.Timestamp("2020-01-01"), "new_etf"].any()


def test_history_reports_insufficient_early_breadth_instead_of_shortening_test():
    with pytest.raises(InsufficientCoverage, match="2015"):
        require_regime_coverage(narrow_history(), start_year=2015, minimum_directions=6)
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/alipay_momentum/test_history.py -v`

Expected: FAIL because history functions do not exist.

- [ ] **Step 3: Implement direction proxies and coverage manifest**

For each date/direction, include only products already listed for 120 sessions and passing lagged liquidity. Equal-weight eligible returns, select the representative by prior 20-day liquidity, and record product count, source type (`etf` or `index_proxy`), first tradeable date, estimated amount flag, and Alipay mapping class. Require six directions from 2015 onward for the coarse model and record narrower sector breadth separately.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/alipay_momentum/test_history.py tests/sector_rotation/test_proxies.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/alipay_momentum/history.py tests/alipay_momentum/test_history.py && git commit -m "feat: build long-history investment directions"`

### Task 4: Multi-Horizon Signals and Nested Walk-Forward

**Files:**
- Create: `src/fully_self_capitalism/alipay_momentum/signals.py`
- Create: `src/fully_self_capitalism/alipay_momentum/walk_forward.py`
- Create: `tests/alipay_momentum/test_walk_forward.py`

- [ ] **Step 1: Write failing leakage and window tests**

```python
def test_signals_include_all_declared_horizons_without_future_mutation():
    original = build_momentum_features(history, (5, 10, 20, 40, 60, 120))
    mutated = build_momentum_features(change_after(history, cutoff), (5, 10, 20, 40, 60, 120))
    pd.testing.assert_frame_equal(before(original, cutoff), before(mutated, cutoff))


def test_outer_test_never_selects_candidate_parameters():
    result = run_nested_walk_forward(features, candidates, windows)
    assert set(result.selection_rows.split) <= {"train", "validation"}
    assert not result.outer_test_rows.empty
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/alipay_momentum/test_walk_forward.py -v`

Expected: FAIL because signals and walk-forward functions do not exist.

- [ ] **Step 3: Implement signals, windows, and purging**

Compute relative momentum for 5/10/20/40/60/120 sessions and 120/200-day absolute trend using information through date t. Build expanding training windows, trailing validation windows, and approximately one-year outer tests. Purge the maximum lookback/label overlap at boundaries. Persist candidate scores and the exact split used for every choice.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/alipay_momentum/test_walk_forward.py -v`

Expected: PASS, including future-price mutation and boundary assertions.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/alipay_momentum/signals.py src/fully_self_capitalism/alipay_momentum/walk_forward.py tests/alipay_momentum/test_walk_forward.py && git commit -m "feat: add nested momentum walk-forward"`

### Task 5: Bounded Strategy Optimization and Stop Gate

**Files:**
- Create: `src/fully_self_capitalism/alipay_momentum/strategy.py`
- Create: `src/fully_self_capitalism/alipay_momentum/evaluation.py`
- Create: `tests/alipay_momentum/test_optimization.py`

- [ ] **Step 1: Write failing candidate-grid and stop tests**

```python
def test_candidate_grid_stays_inside_preregistered_space():
    grid = candidate_grid()
    assert set(c.lookback for c in grid) == {20, 40, 60, 120}
    assert set(c.top_k for c in grid) == {1, 2, 3, 4}
    assert set(c.frequency for c in grid) == {"monthly", "bimonthly"}


def test_two_rounds_without_material_improvement_request_review():
    ledger = [decision(delta_excess=0.01), decision(delta_calmar=0.05)]
    result = optimization_stop_decision(ledger)
    assert result.stop
    assert result.reason == "two_rounds_without_material_improvement"
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/alipay_momentum/test_optimization.py -v`

Expected: FAIL because optimization functions do not exist.

- [ ] **Step 3: Implement one-structure-at-a-time optimization**

Generate only the spec grid: lookbacks 20/40/60/120, Top-K 1–4, monthly/bimonthly, trend off/120/200, buffers 0/2/5, stock budgets 30/40/50/60%, and risk reduction off/on. Rank validation candidates by drawdown gate, then Calmar, median excess, and turnover. Mark material improvement only for the three exact thresholds in the design. Stop after two consecutive non-material rounds and serialize all decisions.

- [ ] **Step 4: Run optimization tests**

Run: `python -m pytest tests/alipay_momentum/test_optimization.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/alipay_momentum/strategy.py src/fully_self_capitalism/alipay_momentum/evaluation.py tests/alipay_momentum/test_optimization.py && git commit -m "feat: optimize momentum within fixed bounds"`

### Task 6: Alipay Execution and Recommendation Mapping

**Files:**
- Create: `src/fully_self_capitalism/alipay_momentum/execution.py`
- Create: `src/fully_self_capitalism/alipay_momentum/recommendation.py`
- Create: `tests/alipay_momentum/test_alipay_mapping.py`

- [ ] **Step 1: Write failing execution and mapping tests**

```python
def test_monthly_strategy_does_not_redeem_under_thirty_days_without_risk_exit():
    result = execute_alipay_targets(positions(age=20), new_targets(), risk_exit=False)
    assert result.redemptions.empty


def test_recommendation_contains_direction_not_unverified_product_name():
    sheet = build_action_sheet(targets, execution_state, as_of=date(2026, 7, 10))
    assert "沪深300指数/ETF联接" in set(sheet.mapping_class)
    assert "target_weight" in sheet
    assert "estimated_redemption_fee" in sheet
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/alipay_momentum/test_alipay_mapping.py -v`

Expected: FAIL because execution adapter and renderer do not exist.

- [ ] **Step 3: Implement conservative Alipay semantics**

Adapt the existing fund execution engine to monthly direction targets. Use next-confirmation NAV, two-session redemption settlement, 1.5% under seven days, 0.5% for 7–29 days, configured subscription/service fees, and no ordinary redemption under 30 days. Render direction, mapping class, current/target weight, manual amount, reason, estimated confirmation/settlement, holding age, estimated fee, and no-action conditions.

- [ ] **Step 4: Run execution tests**

Run: `python -m pytest tests/alipay_momentum/test_alipay_mapping.py tests/test_fund_execution.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/alipay_momentum/execution.py src/fully_self_capitalism/alipay_momentum/recommendation.py tests/alipay_momentum/test_alipay_mapping.py && git commit -m "feat: map momentum targets to Alipay actions"`

### Task 7: Real Long-History Experiment and User Review Gate

**Files:**
- Create: `experiments/alipay_accessible_momentum.py`
- Create: `tests/alipay_momentum/test_experiment.py`
- Create: `docs/research/alipay-accessible-momentum.md`
- Generated: `data/raw/alipay-accessible-momentum/` (Git ignored)
- Generated: `data/curated/alipay-accessible-momentum/` (Git ignored)
- Generated: `experiments/results/alipay-accessible-momentum/` (Git ignored)

- [ ] **Step 1: Write failing end-to-end artifact test**

```python
def test_experiment_writes_windows_regimes_optimization_and_action_sheet(tmp_path):
    paths = run_experiment(compact_long_history(), tmp_path, fast=True)
    assert {"window_metrics", "regime_metrics", "optimization_ledger", "locked_metrics", "actions", "manifest"} <= set(paths)
    assert pd.read_parquet(paths.actions).mapping_class.notna().all()
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/alipay_momentum/test_experiment.py -v`

Expected: FAIL because the experiment command does not exist.

- [ ] **Step 3: Implement reproducible orchestration**

Download/cache the current retail ETF master and histories, build direction proxies, enforce 2015 coverage, run nested walk-forward candidates and fixed baselines, execute each outer window with Alipay fees, and apply optimization rounds until the stop gate. Write Parquet tables for directions, windows, regimes, candidates, ledger, equity, fees, locked results, and actions plus a JSON manifest containing hashes, Git commit, dates, assumptions, and survivorship warning.

- [ ] **Step 4: Run real optimization and stop only at the declared gate**

Run: `python experiments/alipay_accessible_momentum.py --start 2015-01-01 --end 2026-07-10 --output experiments/results/alipay-accessible-momentum`

Expected: complete walk-forward windows through multiple declared regimes. Continue declared optimization rounds while the ledger marks material improvement; stop and request user review only after two consecutive non-material rounds.

- [ ] **Step 5: Write the evidence-backed report**

Document coverage, survivorship, all bull/bear windows, every optimization round, fixed baselines, fee stress, parameter neighbors, locked-test result, fallback decision, and the exact direction-level Alipay action sheet. Do not present index-proxy performance as guaranteed fund performance.

- [ ] **Step 6: Run final verification**

Run: `python -m pytest -q tests/alipay_momentum tests/sector_rotation tests/test_fund_execution.py tests/test_fund_allocation_backtest.py`

Expected: PASS with zero failures.

Run: `ruff check src tests experiments/alipay_accessible_momentum.py && git diff --check`

Expected: no diagnostics and no whitespace errors.

- [ ] **Step 7: Commit**

Run: `git add experiments/alipay_accessible_momentum.py tests/alipay_momentum docs/research/alipay-accessible-momentum.md README.md && git commit -m "docs: report Alipay momentum optimization"`
