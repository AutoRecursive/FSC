"""Frozen momentum and cross-sector transmission scores."""

import pandas as pd


def score_sectors(
    features: pd.DataFrame, relationships: pd.DataFrame, *, horizon: int
) -> pd.DataFrame:
    """Score sectors using only current predictors and pre-frozen relationships."""
    signal_column = f"relative_return_{horizon}"
    frame = features[["date", "sector", signal_column]].copy()
    frame["momentum_score"] = frame.groupby("date")[signal_column].rank(pct=True) - 0.5
    accepted = relationships.loc[relationships["accepted"] & relationships["horizon"].eq(horizon)]
    transmission: list[pd.DataFrame] = []
    for row in accepted.itertuples():
        source = frame.loc[frame["sector"].eq(row.source), ["date", signal_column]].copy()
        source["sector"] = row.target
        source["contribution"] = source[signal_column] * row.coefficient
        transmission.append(source[["date", "sector", "contribution"]])
    if transmission:
        totals = (
            pd.concat(transmission)
            .groupby(["date", "sector"], as_index=False)["contribution"]
            .sum()
            .rename(columns={"contribution": "transmission_score"})
        )
        frame = frame.merge(totals, on=["date", "sector"], how="left")
    else:
        frame["transmission_score"] = 0.0
    frame["transmission_score"] = frame["transmission_score"].fillna(0.0)
    frame["combined_score"] = frame["momentum_score"] + frame["transmission_score"]
    return frame
