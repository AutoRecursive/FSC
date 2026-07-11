"""Directed ETF-sector relationship estimation with bootstrap and FDR control."""

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .models import RotationSettings


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return monotone Benjamini-Hochberg adjusted p-values."""
    values = np.asarray(p_values, dtype=float)
    if values.size == 0:
        return values.copy()
    order = np.argsort(values)
    ranked = values[order]
    adjusted_ranked = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0, 1)
    return adjusted


def _pair_data(frame: pd.DataFrame, source: str, target: str, horizon: int) -> pd.DataFrame:
    signal = frame.loc[frame["sector"].eq(source), ["date", f"relative_return_{horizon}"]].rename(
        columns={f"relative_return_{horizon}": "source_signal"}
    )
    target_rows = frame.loc[
        frame["sector"].eq(target),
        [
            "date",
            f"relative_return_{horizon}",
            f"forward_relative_{horizon}",
            "market_return",
            "market_volatility",
        ],
    ].rename(
        columns={
            f"relative_return_{horizon}": "target_self",
            f"forward_relative_{horizon}": "target_forward",
        }
    )
    return signal.merge(target_rows, on="date", validate="one_to_one").dropna()


def _coefficient(data: pd.DataFrame) -> float:
    columns = ["source_signal", "target_self", "market_return", "market_volatility"]
    predictors = data[columns].astype(float)
    means = predictors.mean()
    scales = predictors.std(ddof=0).replace(0, 1)
    design = (predictors - means) / scales
    matrix = np.column_stack([np.ones(len(design)), design.to_numpy()])
    return float(np.linalg.lstsq(matrix, data["target_forward"], rcond=None)[0][1])


def _analytic_p_value(data: pd.DataFrame) -> float:
    columns = ["source_signal", "target_self", "market_return", "market_volatility"]
    predictors = data[columns].astype(float)
    scales = predictors.std(ddof=0).replace(0, 1)
    design = (predictors - predictors.mean()) / scales
    matrix = np.column_stack([np.ones(len(design)), design.to_numpy()])
    target = data["target_forward"].to_numpy()
    coefficients, _, _, _ = np.linalg.lstsq(matrix, target, rcond=None)
    residuals = target - matrix @ coefficients
    degrees = max(len(target) - matrix.shape[1], 1)
    covariance = np.linalg.pinv(matrix.T @ matrix) * (residuals @ residuals / degrees)
    standard_error = float(np.sqrt(max(covariance[1, 1], 0)))
    if standard_error == 0:
        return 0.0 if coefficients[1] else 1.0
    statistic = abs(float(coefficients[1]) / standard_error)
    return float(2 * student_t.sf(statistic, degrees))


def _requires_bootstrap(analytic_p_value: float) -> bool:
    """Conservatively reserve expensive block bootstrap for plausible relationships."""
    return analytic_p_value <= 0.10


def _bootstrap_p_value(
    data: pd.DataFrame, observed: float, settings: RotationSettings, seed_offset: int
) -> float:
    rng = np.random.default_rng(settings.random_seed + seed_offset)
    count = len(data)
    block = min(settings.bootstrap_block, count)
    controls = data[["target_self", "market_return", "market_volatility"]].astype(float)
    controls = (controls - controls.mean()) / controls.std(ddof=0).replace(0, 1)
    control_matrix = np.column_stack([np.ones(count), controls.to_numpy()])
    source = data["source_signal"].to_numpy(dtype=float)
    source = (source - source.mean()) / (source.std() or 1)
    target = data["target_forward"].to_numpy(dtype=float)
    source_residual = (
        source - control_matrix @ np.linalg.lstsq(control_matrix, source, rcond=None)[0]
    )
    target_residual = (
        target - control_matrix @ np.linalg.lstsq(control_matrix, target, rcond=None)[0]
    )

    blocks_needed = int(np.ceil(count / block))
    starts = rng.integers(0, count, size=(settings.bootstrap_resamples, blocks_needed))
    offsets = np.arange(block)
    indices = (starts[..., None] + offsets) % count
    indices = indices.reshape(settings.bootstrap_resamples, -1)[:, :count]
    sampled_source = source_residual[indices]
    numerator = (sampled_source * target_residual[indices]).sum(axis=1)
    denominator = (sampled_source * sampled_source).sum(axis=1)
    values = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    opposite = np.mean(values <= 0) if observed > 0 else np.mean(values >= 0)
    return float(min(1.0, 2 * (opposite + 1 / (len(values) + 1))))


def _rolling_consistency(data: pd.DataFrame, sign: float) -> float:
    if len(data) < 60:
        return 0.0
    window = min(756, max(60, len(data) // 3))
    starts = range(0, max(len(data) - window + 1, 1), max(window // 2, 1))
    coefficients = [_coefficient(data.iloc[start : start + window]) for start in starts]
    return float(np.mean(np.sign(coefficients) == sign))


def discover_relationships(
    train: pd.DataFrame, validation: pd.DataFrame, settings: RotationSettings
) -> pd.DataFrame:
    """Discover directed relationships without reading locked-test labels."""
    sectors = sorted(set(train["sector"]).intersection(validation["sector"]))
    rows: list[dict[str, object]] = []
    seed_offset = 0
    for horizon in settings.horizons:
        for source in sectors:
            for target in sectors:
                if source == target:
                    continue
                train_pair = _pair_data(train, source, target, horizon)
                validation_pair = _pair_data(validation, source, target, horizon)
                if len(train_pair) < 60 or len(validation_pair) < 60:
                    continue
                coefficient = _coefficient(train_pair)
                validation_coefficient = _coefficient(validation_pair)
                analytic_p_value = _analytic_p_value(train_pair)
                if _requires_bootstrap(analytic_p_value):
                    p_value = _bootstrap_p_value(train_pair, coefficient, settings, seed_offset)
                    seed_offset += 1
                else:
                    p_value = 1.0
                rows.append(
                    {
                        "source": source,
                        "target": target,
                        "horizon": horizon,
                        "coefficient": coefficient,
                        "validation_coefficient": validation_coefficient,
                        "p_value": p_value,
                        "analytic_p_value": analytic_p_value,
                        "effect_bps": coefficient * 10_000,
                        "rolling_consistency": _rolling_consistency(
                            validation_pair, np.sign(coefficient)
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result.assign(q_value=pd.Series(dtype=float), accepted=pd.Series(dtype=bool))
    result["q_value"] = benjamini_hochberg(result["p_value"].to_numpy())
    result["accepted"] = (
        np.sign(result["coefficient"]).eq(np.sign(result["validation_coefficient"]))
        & result["q_value"].le(settings.fdr_alpha)
        & result["effect_bps"].abs().ge(settings.minimum_effect_bps)
        & result["rolling_consistency"].ge(settings.minimum_rolling_consistency)
    )
    return result.sort_values(["horizon", "q_value", "source", "target"]).reset_index(drop=True)
