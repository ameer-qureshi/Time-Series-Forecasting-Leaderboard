"""Classical local models from statsforecast: one model fitted per series, native prediction intervals."""

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, SeasonalNaive

from fleader.models.base import LEVELS, Forecaster, intervals_to_quantiles

BUILDERS = {
    "SeasonalNaive": lambda s: SeasonalNaive(season_length=s),
    "AutoETS": lambda s: AutoETS(season_length=s),
    "AutoTheta": lambda s: AutoTheta(season_length=s),
    "AutoARIMA": lambda s: AutoARIMA(season_length=s),
}


class StatsForecastModel(Forecaster):
    family = "statistical"
    uncertainty = "native prediction intervals"

    def __init__(self, name: str, n_jobs: int):
        self.name = name
        self.n_jobs = n_jobs

    def load(self) -> None:
        # statsforecast compiles its numba code on first use; do that here so it is not counted as fit time
        warmup = pd.DataFrame({"unique_id": "w", "ds": range(1, 61), "y": [float(i % 12) for i in range(60)]})
        StatsForecast(models=[BUILDERS[self.name](12)], freq=1, n_jobs=1).forecast(df=warmup, h=3, level=list(LEVELS))

    def forecast(self, train, horizon, freq, season_length):
        sf = StatsForecast(models=[BUILDERS[self.name](season_length)], freq=freq, n_jobs=self.n_jobs)
        fc = sf.forecast(df=train, h=horizon, level=list(LEVELS))
        return intervals_to_quantiles(fc, self.name)
