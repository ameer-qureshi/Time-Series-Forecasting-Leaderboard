"""Global ML models from mlforecast: one model trained on all series of a dataset, split-conformal intervals."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences, LocalStandardScaler
from sklearn.linear_model import Ridge

from fleader.metrics import Q_COLS, scales
from fleader.models.base import LEVELS, Forecaster


class MLForecastModel(Forecaster):
    family = "ml"
    uncertainty = "split conformal: held-out horizon residuals, scaled per series, pooled across series"

    def __init__(self, name: str, n_jobs: int, seed: int = 0, features: str = "seasdiff"):
        self.name = name
        self.n_jobs = n_jobs
        self.seed = seed
        self.features = features

    def _estimator(self):
        if self.name == "LightGBM":
            return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31,
                                     n_jobs=self.n_jobs, random_state=self.seed, verbosity=-1)
        if self.name == "Ridge":
            return Ridge(alpha=1.0)
        raise ValueError(self.name)

    def _point(self, train: pd.DataFrame, horizon: int, freq, season_length: int) -> pd.DataFrame:
        transforms = [LocalStandardScaler()]  # series of very different size share one model
        if self.features == "seasdiff":
            transforms = [Differences([season_length]), LocalStandardScaler()]  # learn the change vs last season
        fcst = MLForecast(models={self.name: self._estimator()}, freq=freq,
                          lags=range(1, season_length + 1),
                          lag_transforms={1: [RollingMean(window_size=season_length)]},
                          target_transforms=transforms, num_threads=self.n_jobs)
        fcst.fit(train)
        return fcst.predict(h=horizon).rename(columns={self.name: "mean"})

    def calibration_residuals(self, train, horizon, freq, season_length) -> pd.DataFrame:
        """Refit without each series' last `horizon` steps and score that held-out block. Uses training data only."""
        min_len = horizon + 2 * season_length + 1  # enough left over for the lags and the seasonal difference
        lengths = train.groupby("unique_id").size()
        cal = train[train["unique_id"].isin(lengths[lengths >= min_len].index)]
        steps_from_end = cal.groupby("unique_id").cumcount(ascending=False)
        fit_part, held_out = cal[steps_from_end >= horizon], cal[steps_from_end < horizon]

        df = held_out.merge(self._point(fit_part, horizon, freq, season_length), on=["unique_id", "ds"])
        df["step"] = df.groupby("unique_id").cumcount()
        df["resid"] = (df["y"] - df["mean"]).abs() / df["unique_id"].map(scales(fit_part, season_length)["mase_scale"])
        return df.dropna(subset=["resid"])

    def forecast(self, train, horizon, freq, season_length):
        resid = self.calibration_residuals(train, horizon, freq, season_length)
        out = self._point(train, horizon, freq, season_length)
        out["step"] = out.groupby("unique_id").cumcount()
        scale = out["unique_id"].map(scales(train, season_length)["mase_scale"]).fillna(0)  # flat history -> width 0

        for level in LEVELS:
            # conformal quantile (with finite-sample correction) of the pooled residuals, per forecast step
            q = resid.groupby("step")["resid"].apply(
                lambda r: np.quantile(r, min(1.0, np.ceil((len(r) + 1) * level / 100) / len(r))))
            half_width = out["step"].map(q) * scale
            lo_q = round((1 - level / 100) / 2, 1)
            out[f"q{lo_q:g}"] = out["mean"] - half_width
            out[f"q{1 - lo_q:g}"] = out["mean"] + half_width
        out["q0.5"] = out["mean"]
        return out[["unique_id", "ds", "mean", *Q_COLS]]
