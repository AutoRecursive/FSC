# ETF Sector Rotation Statistics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible A-share ETF study that detects stable self-momentum and cross-sector lead-lag relationships, then tests whether they improve net out-of-sample ETF portfolios over momentum-only and passive benchmarks.

**Architecture:** Extend the existing Tencent daily cache with a checked-in ETF-to-sector catalog, then use focused pure modules for point-in-time eligibility, sector proxies, lagged features, bootstrap/FDR relationship discovery, scoring, and portfolio evaluation. A single experiment command downloads missing bars, freezes train/validation relationships, runs untouched 5/10/20-day test portfolios, and writes machine-readable outputs plus a Chinese report.

**Tech Stack:** Python 3.12, pandas, NumPy, SciPy, scikit-learn, PyArrow/Parquet, requests, pytest, Ruff

---

## File Map

- `src/fully_self_capitalism/sector_rotation/models.py`: immutable ETF, settings, split, and relationship records.
- `src/fully_self_capitalism/sector_rotation/catalog.py`: checked-in broad sector/theme ETF catalog and validation.
- `src/fully_self_capitalism/sector_rotation/data.py`: Tencent cache orchestration and canonical long-table assembly.
- `src/fully_self_capitalism/sector_rotation/proxies.py`: point-in-time eligibility, representative ETF, and sector proxy returns.
- `src/fully_self_capitalism/sector_rotation/features.py`: lagged 5/10/20-day signals, forward labels, and split-safe rows.
- `src/fully_self_capitalism/sector_rotation/relationships.py`: regressions, moving-block bootstrap, BH-FDR, and rolling stability.
- `src/fully_self_capitalism/sector_rotation/scoring.py`: momentum-only, transmission-only, and combined scores.
- `src/fully_self_capitalism/sector_rotation/backtest.py`: next-open, long-only Top-3 ETF portfolio simulation.
- `src/fully_self_capitalism/sector_rotation/evaluation.py`: model/baseline metrics and incremental comparisons.
- `experiments/etf_sector_rotation.py`: deterministic end-to-end CLI and artifact writer.
- `tests/sector_rotation/`: focused unit, leakage, statistical, execution, and end-to-end tests.
- `docs/research/etf-sector-rotation.md`: generated-result interpretation and limitations.

### Task 1: Domain Models and Broad ETF Catalog

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/__init__.py`
- Create: `src/fully_self_capitalism/sector_rotation/models.py`
- Create: `src/fully_self_capitalism/sector_rotation/catalog.py`
- Create: `tests/sector_rotation/test_models_catalog.py`

- [ ] **Step 1: Write failing model and catalog tests**

```python
from fully_self_capitalism.sector_rotation.catalog import DEFAULT_CATALOG, validate_catalog
from fully_self_capitalism.sector_rotation.models import RotationSettings


def test_catalog_has_at_least_eight_distinct_sectors_and_unique_symbols():
    validate_catalog(DEFAULT_CATALOG)
    assert len({item.sector for item in DEFAULT_CATALOG}) >= 8
    assert len({item.symbol for item in DEFAULT_CATALOG}) == len(DEFAULT_CATALOG)


def test_settings_fix_three_parallel_horizons():
    settings = RotationSettings()
    assert settings.horizons == (5, 10, 20)
    assert settings.minimum_history == 120
    assert settings.minimum_average_amount == 20_000_000
    assert settings.top_k == 3
```

- [ ] **Step 2: Run the tests and verify missing-module failure**

Run: `python -m pytest tests/sector_rotation/test_models_catalog.py -v`
Expected: FAIL with `ModuleNotFoundError: fully_self_capitalism.sector_rotation`.

- [ ] **Step 3: Implement frozen records, settings validation, and catalog**

Create `ETFSpec(symbol, exchange, sector, name)`, `TimeSplit(train_end, validation_end, test_end)`, `Relationship(source, target, horizon, coefficient, q_value, effect_bps, rolling_consistency)`, and `RotationSettings`. Defaults must be horizons `(5, 10, 20)`, 120 observations, 20-day liquidity lookback, CNY 20 million minimum average amount, 8 minimum sectors, Top 3, 20-day bootstrap blocks, 2,000 resamples, seed 20260711, FDR 0.10, 10 bps minimum effect, and 60% rolling consistency. Reject duplicate/empty symbols, sectors with no ETF, non-positive windows, and invalid proportions.

Populate `DEFAULT_CATALOG` with multiple liquid A-share ETFs across at least securities, banks, real estate, consumer, liquor, medicine, semiconductor, communications, computing, media, military, new-energy vehicles, photovoltaic, batteries, agriculture, coal, steel, non-ferrous metals, chemicals, home appliances, construction materials, and environmental themes. Do not include broad-market, bond, gold, leveraged, or inverse ETFs as candidate sectors.

- [ ] **Step 4: Run focused tests**

Run: `python -m pytest tests/sector_rotation/test_models_catalog.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/sector_rotation tests/sector_rotation/test_models_catalog.py && git commit -m "feat: define ETF sector rotation universe"`

### Task 2: Canonical Tencent ETF Dataset

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/data.py`
- Create: `tests/sector_rotation/test_data.py`
- Modify: `src/fully_self_capitalism/research/tencent.py`

- [ ] **Step 1: Write failing canonical-data tests**

```python
import pandas as pd
from fully_self_capitalism.sector_rotation.data import canonicalize_etf_bars
from fully_self_capitalism.sector_rotation.models import ETFSpec


def test_canonical_data_has_amount_and_catalog_metadata():
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
        "open": [1.0, 1.1], "close": [1.1, 1.2], "high": [1.1, 1.2],
        "low": [1.0, 1.1], "volume": [100.0, 200.0], "amount": [10_000.0, 22_000.0],
    })
    result = canonicalize_etf_bars(bars, ETFSpec("512000", "sh", "证券", "证券ETF"))
    assert result[["symbol", "sector", "amount"]].iloc[-1].to_dict() == {
        "symbol": "512000", "sector": "证券", "amount": 22_000.0,
    }
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/sector_rotation/test_data.py -v`
Expected: FAIL because `canonicalize_etf_bars` does not exist.

- [ ] **Step 3: Extend Tencent rows and implement cache assembly**

Add `amount` to `KLINE_FIELDS`, while allowing old six-field cache rows by deriving `amount = close * volume` and marking `amount_estimated=True`. Implement `canonicalize_etf_bars`, `load_or_download_catalog`, duplicate date/symbol rejection, positive-price validation, raw cache paths under `data/raw/tencent-sector-rotation/`, and curated output at `data/curated/tencent-sector-rotation/daily.parquet`. Write metadata with source, adjustment, catalog hash, download timestamp, start/end, and code-level row counts.

- [ ] **Step 4: Run data and existing Tencent/pairs tests**

Run: `python -m pytest tests/sector_rotation/test_data.py tests/test_pairs.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/research/tencent.py src/fully_self_capitalism/sector_rotation/data.py tests/sector_rotation/test_data.py && git commit -m "feat: assemble canonical sector ETF data"`

### Task 3: Point-in-Time Eligibility and Sector Proxies

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/proxies.py`
- Create: `tests/sector_rotation/test_proxies.py`

- [ ] **Step 1: Write leakage-focused failing tests**

```python
def test_etf_is_ineligible_before_120_rows_and_liquidity_is_lagged(sample_bars):
    result = build_sector_proxies(sample_bars, RotationSettings(minimum_average_amount=100))
    first_eligible = result.loc[result.symbol.eq("A") & result.eligible, "date"].min()
    assert first_eligible == sample_bars.loc[sample_bars.symbol.eq("A"), "date"].iloc[120]


def test_representative_uses_prior_twenty_day_amount(sample_bars):
    changed = sample_bars.copy()
    changed.loc[changed.date.eq(changed.date.max()), "amount"] = 10**12
    assert representative_on_last_signal(changed) == representative_on_last_signal(sample_bars)
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/sector_rotation/test_proxies.py -v`
Expected: FAIL because proxy functions do not exist.

- [ ] **Step 3: Implement historical eligibility and proxies**

For each ETF compute prior-observation count and `amount.shift(1).rolling(20).mean()`. Eligibility requires at least 120 prior rows, valid current close, and lagged average amount at least CNY 20 million. Compute close-to-close ETF returns, then equal-weight only eligible constituent returns by date/sector. Record `constituent_count`, `single_etf_proxy`, and the lagged-liquidity representative symbol. Reject any date with fewer than 8 valid sectors at experiment evaluation time.

- [ ] **Step 4: Run focused tests**

Run: `python -m pytest tests/sector_rotation/test_proxies.py -v`
Expected: PASS, including future-liquidity perturbation invariance.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/sector_rotation/proxies.py tests/sector_rotation/test_proxies.py && git commit -m "feat: build point-in-time ETF sector proxies"`

### Task 4: Lagged Features, Labels, and Time Splits

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/features.py`
- Create: `tests/sector_rotation/test_features.py`

- [ ] **Step 1: Write failing horizon and leakage tests**

```python
def test_features_contain_all_parallel_horizons(proxy_frame):
    result = build_features(proxy_frame, market_returns(proxy_frame), (5, 10, 20))
    assert {"relative_return_5", "relative_return_10", "relative_return_20"} <= set(result)
    assert {"forward_relative_5", "forward_relative_10", "forward_relative_20"} <= set(result)


def test_future_mutation_does_not_change_past_features(proxy_frame):
    cutoff = proxy_frame.date.iloc[-30]
    original = build_features(proxy_frame, market_returns(proxy_frame), (5, 10, 20))
    changed = proxy_frame.copy()
    changed.loc[changed.date > cutoff, "sector_return"] += 1
    mutated = build_features(changed, market_returns(changed), (5, 10, 20))
    pd.testing.assert_frame_equal(original[original.date <= cutoff], mutated[mutated.date <= cutoff])
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/sector_rotation/test_features.py -v`
Expected: FAIL because feature functions do not exist.

- [ ] **Step 3: Implement features and deterministic split boundaries**

Compute compounded past relative returns, realized volatility, and amount z-scores using only rows through signal date. Compute future compounded relative returns with an explicit forward shift. Generate common-date 60%/20%/20% `TimeSplit`; purge the last 20 observations before each boundary so no forward label crosses into the next split. Ensure every horizon remains present in output and all market controls are lag-safe.

- [ ] **Step 4: Run focused tests**

Run: `python -m pytest tests/sector_rotation/test_features.py -v`
Expected: PASS, including split-boundary purge assertions.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/sector_rotation/features.py tests/sector_rotation/test_features.py && git commit -m "feat: compute split-safe sector rotation features"`

### Task 5: Lead-Lag Discovery, Bootstrap, FDR, and Stability

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/relationships.py`
- Create: `tests/sector_rotation/test_relationships.py`

- [ ] **Step 1: Write failing synthetic-recovery tests**

```python
def test_recovers_positive_diffusion_and_negative_seesaw(synthetic_relationships):
    found = discover_relationships(synthetic_relationships, RotationSettings(bootstrap_resamples=200))
    signs = {(row.source, row.target): np.sign(row.coefficient) for row in found.itertuples()}
    assert signs[("A", "B")] == 1
    assert signs[("A", "C")] == -1


def test_bh_filter_controls_null_discoveries(null_relationships):
    found = discover_relationships(null_relationships, RotationSettings(bootstrap_resamples=200))
    assert found.accepted.mean() <= 0.15
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/sector_rotation/test_relationships.py -v`
Expected: FAIL because discovery functions do not exist.

- [ ] **Step 3: Implement controlled regressions and selection**

For every directed source/target pair and horizon, regress target forward relative return on standardized source abnormal return while controlling target self-return, market return, and market volatility. Estimate coefficient p-values by 20-day moving-block bootstrap with 2,000 production resamples and seed 20260711. Apply one BH correction across all directed pairs and horizons. Compute effect bps per one-standard-deviation source signal and coefficient-sign consistency across three-year rolling windows. Accept only validation-direction-consistent rows with `q <= 0.10`, `abs(effect_bps) >= 10`, and consistency at least 0.60. Exclude self-pairs from transmission results.

- [ ] **Step 4: Run statistical tests**

Run: `python -m pytest tests/sector_rotation/test_relationships.py -v`
Expected: PASS with both known signs recovered and bounded null false discoveries.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/sector_rotation/relationships.py tests/sector_rotation/test_relationships.py && git commit -m "feat: discover stable ETF sector relationships"`

### Task 6: Frozen Scores and Next-Open ETF Backtest

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/scoring.py`
- Create: `src/fully_self_capitalism/sector_rotation/backtest.py`
- Create: `tests/sector_rotation/test_scoring_backtest.py`

- [ ] **Step 1: Write failing scoring and execution tests**

```python
def test_negative_relationship_penalizes_target_score(score_fixture):
    scores = score_sectors(score_fixture.features, score_fixture.relationships, horizon=5)
    assert scores.loc[scores.sector.eq("B"), "transmission_score"].iloc[0] < 0


def test_signal_trades_next_open_in_lots_and_keeps_failed_cash(backtest_fixture):
    result = backtest_rotation(backtest_fixture, horizon=5, capital=100_000)
    first_fill = result.fills.iloc[0]
    assert first_fill.date == backtest_fixture.signal_date + pd.offsets.BDay(1)
    assert first_fill.quantity % 100 == 0
    assert result.equity.cash.min() >= 0
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/sector_rotation/test_scoring_backtest.py -v`
Expected: FAIL because scoring and backtest functions do not exist.

- [ ] **Step 3: Implement three frozen model variants and execution state**

Rank standardized own-momentum and sum standardized accepted incoming transmission contributions. Produce `momentum`, `transmission`, and `combined` model scores without reading test labels. On each 5/10/20-session rebalance, select Top 3 sectors and each sector's point-in-time representative ETF, equally weight targets, and execute at next valid open in 100-share lots. Reuse the existing `CostModel` semantics but configure ETF stamp tax to zero; retain commission, minimum commission, transfer fee if applicable, and slippage. Failed buys retain cash and failed sells retain position. Record targets, orders, fills, holdings, turnover, fees, and daily equity.

- [ ] **Step 4: Run focused and existing execution tests**

Run: `python -m pytest tests/sector_rotation/test_scoring_backtest.py tests/a_share/test_execution.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/sector_rotation/scoring.py src/fully_self_capitalism/sector_rotation/backtest.py tests/sector_rotation/test_scoring_backtest.py && git commit -m "feat: backtest ETF sector rotation scores"`

### Task 7: Evaluation and End-to-End Experiment

**Files:**
- Create: `src/fully_self_capitalism/sector_rotation/evaluation.py`
- Create: `experiments/etf_sector_rotation.py`
- Create: `tests/sector_rotation/test_experiment.py`

- [ ] **Step 1: Write failing artifact and comparison test**

```python
def test_experiment_reports_every_model_horizon_and_baseline(tmp_path, compact_market):
    artifacts = run_experiment(compact_market, tmp_path, bootstrap_resamples=50)
    metrics = pd.read_parquet(artifacts.metrics)
    assert set(metrics.horizon) == {5, 10, 20}
    assert {"momentum", "transmission", "combined", "sector_equal_weight", "csi300"} <= set(metrics.model)
    assert {"annual_return", "sharpe", "max_drawdown", "information_ratio", "turnover"} <= set(metrics)
```

- [ ] **Step 2: Run and verify failure**

Run: `python -m pytest tests/sector_rotation/test_experiment.py -v`
Expected: FAIL because the experiment entry point does not exist.

- [ ] **Step 3: Implement deterministic experiment orchestration**

Add CLI arguments `--start`, `--end`, `--capital`, `--data`, `--output`, and `--download`. Freeze relationships using training and validation only, then run each model and both baselines on identical locked-test dates and availability masks. Run CNY 100k/300k/500k plus doubled-cost scenarios. Write `manifest.json`, `relationships.parquet`, `relationship_matrix.parquet`, `rank_ic.parquet`, `metrics.parquet`, `equity.parquet`, `fills.parquet`, and `report.md`. Include Git commit, data/catalog hashes, split dates, seed, parameters, single-ETF proxy share, missing-data exclusions, and a three-level conclusion.

- [ ] **Step 4: Run end-to-end tests and lint**

Run: `python -m pytest tests/sector_rotation/test_experiment.py -v`
Expected: PASS with all required artifacts.

Run: `ruff check src tests experiments/etf_sector_rotation.py`
Expected: PASS with no diagnostics.

- [ ] **Step 5: Commit**

Run: `git add src/fully_self_capitalism/sector_rotation/evaluation.py experiments/etf_sector_rotation.py tests/sector_rotation/test_experiment.py && git commit -m "feat: run reproducible ETF rotation study"`

### Task 8: Real Data Run, Research Report, and Full Verification

**Files:**
- Create: `docs/research/etf-sector-rotation.md`
- Generated: `data/raw/tencent-sector-rotation/` (Git ignored)
- Generated: `data/curated/tencent-sector-rotation/daily.parquet` (Git ignored)
- Generated: `experiments/results/etf-sector-rotation/` (Git ignored)

- [ ] **Step 1: Run the complete test suite before downloading data**

Run: `python -m pytest -q`
Expected: PASS with zero failures.

- [ ] **Step 2: Download and validate real ETF data**

Run: `python experiments/etf_sector_rotation.py --download --start 2010-01-01 --end 2026-07-10 --capital 300000 --output experiments/results/etf-sector-rotation`
Expected: cached raw files, canonical Parquet, at least 8 simultaneously valid sectors, and all declared artifacts. If fewer than 8 sectors survive the fixed rules, stop and report data insufficiency without reducing thresholds.

- [ ] **Step 3: Inspect statistical and economic evidence without retuning**

Run: `python -c "import pandas as pd; p='experiments/results/etf-sector-rotation/'; r=pd.read_parquet(p+'relationships.parquet'); m=pd.read_parquet(p+'metrics.parquet'); print(r.groupby(['horizon','accepted']).size()); print(m.to_string(index=False))"`
Expected: one complete table for all three horizons and all five model/baseline names. Record failures and null findings exactly as produced; do not alter catalog, thresholds, score weights, or horizons after viewing locked-test metrics.

- [ ] **Step 4: Write the evidence-backed Chinese research report**

Create `docs/research/etf-sector-rotation.md` with data coverage, split dates, accepted positive and negative relationships, corrected significance, rolling stability, all 5/10/20-day portfolios, momentum-only incremental comparison, passive benchmarks, costs, market regimes, limitations, and one of the three exact conclusion levels from the design. State prominently that Tencent data and manual ETF mapping make the result exploratory and not investment advice.

- [ ] **Step 5: Run final verification**

Run: `python -m pytest -q`
Expected: PASS with zero failures.

Run: `ruff check src tests experiments/etf_sector_rotation.py`
Expected: PASS with no diagnostics.

Run: `git diff --check`
Expected: no output.

- [ ] **Step 6: Commit report and any reproducibility documentation**

Run: `git add docs/research/etf-sector-rotation.md README.md && git commit -m "docs: report ETF sector rotation evidence"`

