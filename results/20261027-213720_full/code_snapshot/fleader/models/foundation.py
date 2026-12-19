"""Pretrained time-series foundation models (Chronos family): zero-shot, no fitting, native quantile output."""

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from fleader.metrics import QUANTILES, Q_COLS
from fleader.models.base import Forecaster, future_ds

CHECKPOINTS = {
    "Chronos-Bolt-tiny": "amazon/chronos-bolt-tiny",
    "Chronos-Bolt-small": "amazon/chronos-bolt-small",
    "Chronos-2": "amazon/chronos-2",
}


class ChronosModel(Forecaster):
    family = "foundation"
    uncertainty = "native quantile output"

    def __init__(self, name: str, n_jobs: int, batch_size: int = 256):
        self.name = name
        self.n_jobs = n_jobs
        self.batch_size = batch_size
        self.pipeline = None

    def load(self) -> None:
        torch.set_num_threads(self.n_jobs)
        self.pipeline = BaseChronosPipeline.from_pretrained(CHECKPOINTS[self.name], device_map="cpu")

    def forecast(self, train, horizon, freq, season_length):
        train = train.sort_values(["unique_id", "ds"])
        series = [torch.tensor(g.to_numpy(), dtype=torch.float32) for _, g in train.groupby("unique_id")["y"]]

        quantiles = []
        with torch.inference_mode():
            for start in range(0, len(series), self.batch_size):
                q, _ = self.pipeline.predict_quantiles(series[start:start + self.batch_size],
                                                       prediction_length=horizon, quantile_levels=list(QUANTILES))
                # Chronos-Bolt returns one tensor (batch, horizon, Q); Chronos-2 a list of (1, horizon, Q)
                q = torch.cat([t.reshape(1, horizon, -1) for t in q]) if isinstance(q, list) else q
                quantiles.append(q.numpy())
        quantiles = np.concatenate(quantiles).reshape(-1, len(QUANTILES))  # rows: series by series, step by step

        out = future_ds(train, horizon, freq)
        out[Q_COLS] = quantiles
        out["mean"] = out["q0.5"]  # the median is the point forecast
        return out[["unique_id", "ds", "mean", *Q_COLS]]
