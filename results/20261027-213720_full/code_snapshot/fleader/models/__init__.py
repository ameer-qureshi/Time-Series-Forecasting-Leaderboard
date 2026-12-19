"""The one place that lists every model. Adding a model = write a Forecaster subclass, then add one entry here."""

from fleader.models.base import Forecaster
from fleader.models.foundation import CHECKPOINTS, ChronosModel
from fleader.models.ml import MLForecastModel
from fleader.models.statistical import BUILDERS, StatsForecastModel

MODELS = {
    **{name: (lambda n_jobs, name=name: StatsForecastModel(name, n_jobs)) for name in BUILDERS},
    **{name: (lambda n_jobs, name=name: MLForecastModel(name, n_jobs)) for name in ("Ridge", "LightGBM")},
    **{name: (lambda n_jobs, name=name: ChronosModel(name, n_jobs)) for name in CHECKPOINTS},
}


def build_model(name: str, n_jobs: int) -> Forecaster:
    return MODELS[name](n_jobs)
