"""Per-series scores for one test window: point accuracy and forecast uncertainty.

Every model returns the same columns: unique_id, ds, mean, q0.1 ... q0.9.
"""

import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
Q_COLS = [f"q{q:g}" for q in QUANTILES]


def scales(train: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """In-sample errors of naive forecasts, used to make scores comparable across series of different size.

    mase_scale: mean |y_t - y_(t-season)|  (seasonal naive, as in M4)
    rmsse_scale: mean (y_t - y_(t-1))^2    (one-step naive, as in M5)
    A scale of 0 (a flat training history, e.g. all zeros) makes the scaled score undefined; it becomes NaN.
    """
    y = train.sort_values(["unique_id", "ds"]).groupby("unique_id")["y"]
    seasonal_diff = (train["y"] - y.shift(season_length)).abs()
    one_step_sq = (train["y"] - y.shift(1)) ** 2
    out = pd.DataFrame({
        "mase_scale": seasonal_diff.groupby(train["unique_id"]).mean(),
        "rmsse_scale": one_step_sq.groupby(train["unique_id"]).mean(),
    })
    return out.replace(0, np.nan)


def evaluate(train: pd.DataFrame, test: pd.DataFrame, forecast: pd.DataFrame, season_length: int) -> pd.DataFrame:
    """One row per series with MASE, RMSSE, sMAPE, scaled quantile loss, 80% interval coverage and width."""
    df = test.merge(forecast, on=["unique_id", "ds"], how="left", validate="one_to_one")
    if df[["mean", *Q_COLS]].isna().any().any():
        raise ValueError("forecast is missing rows or values for some test steps")

    err = df["y"] - df["mean"]
    denom = df["y"].abs() + df["mean"].abs()
    df["abs_err"] = err.abs()
    df["sq_err"] = err**2
    df["smape"] = np.where(denom == 0, 0.0, 200 * err.abs() / denom.where(denom != 0, 1))  # 0/0 counts as perfect

    # pinball loss averaged over the nine quantiles; twice its mean approximates CRPS
    pinball = 0
    for q, col in zip(QUANTILES, Q_COLS):
        diff = df["y"] - df[col]
        pinball = pinball + np.maximum(q * diff, (q - 1) * diff)
    df["qloss"] = 2 * pinball / len(QUANTILES)
    df["covered80"] = (df["y"] >= df["q0.1"]) & (df["y"] <= df["q0.9"])
    df["width80"] = df["q0.9"] - df["q0.1"]

    per_series = df.groupby("unique_id")[["abs_err", "sq_err", "smape", "qloss", "covered80", "width80"]].mean()
    s = scales(train, season_length).reindex(per_series.index)

    return pd.DataFrame({
        "mase": per_series["abs_err"] / s["mase_scale"],
        "rmsse": np.sqrt(per_series["sq_err"] / s["rmsse_scale"]),
        "smape": per_series["smape"],
        "sql": per_series["qloss"] / s["mase_scale"],       # scaled quantile loss, same scale as MASE
        "coverage80": per_series["covered80"],
        "width80": per_series["width80"] / s["mase_scale"],
    }).reset_index()
