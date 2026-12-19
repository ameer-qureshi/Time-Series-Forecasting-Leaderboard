"""The one interface every model implements, so the runner never needs to know which library is behind it."""

import numpy as np
import pandas as pd

from fleader.metrics import Q_COLS, QUANTILES

# central prediction intervals whose ends are the nine quantiles: 80% -> q0.1/q0.9, 60% -> q0.2/q0.8, ...
LEVELS = (20, 40, 60, 80)


class Forecaster:
    name: str
    family: str        # "statistical", "ml" or "foundation"
    uncertainty: str   # where the quantiles come from

    def load(self) -> None:
        """One-off setup that is not part of fitting (e.g. loading pretrained weights). Timed separately."""

    def forecast(self, train: pd.DataFrame, horizon: int, freq, season_length: int) -> pd.DataFrame:
        """Return unique_id, ds, mean, q0.1 ... q0.9 for the `horizon` steps after each series' last observation."""
        raise NotImplementedError


def intervals_to_quantiles(fc: pd.DataFrame, alias: str) -> pd.DataFrame:
    """Turn Nixtla-style columns (alias, alias-lo-80, alias-hi-80, ...) into mean + q0.1 ... q0.9."""
    out = fc[["unique_id", "ds"]].copy()
    out["mean"] = fc[alias].to_numpy()
    for level in LEVELS:
        lo_q = round((1 - level / 100) / 2, 1)
        out[f"q{lo_q:g}"] = fc[f"{alias}-lo-{level}"].to_numpy()
        out[f"q{1 - lo_q:g}"] = fc[f"{alias}-hi-{level}"].to_numpy()
    out["q0.5"] = out["mean"]  # all intervals here are centred on the point forecast
    return out[["unique_id", "ds", "mean", *Q_COLS]]


def clip_at_zero(fc: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible negative forecasts and quantiles by 0 (applied to every model alike)."""
    fc = fc.copy()
    cols = ["mean", *Q_COLS]
    fc[cols] = fc[cols].clip(lower=0)
    return fc


def future_ds(train: pd.DataFrame, horizon: int, freq) -> pd.DataFrame:
    """unique_id and ds for the `horizon` steps after each series' last observation."""
    last = train.groupby("unique_id")["ds"].max()
    if isinstance(freq, int):
        ds = (last.to_numpy()[:, None] + freq * np.arange(1, horizon + 1)).ravel()
    else:
        ds = np.concatenate([pd.date_range(t, periods=horizon + 1, freq=freq)[1:] for t in last])
    return pd.DataFrame({"unique_id": np.repeat(last.index.to_numpy(), horizon), "ds": ds})


__all__ = ["Forecaster", "LEVELS", "QUANTILES", "Q_COLS", "intervals_to_quantiles", "clip_at_zero", "future_ds"]
