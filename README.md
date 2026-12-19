# Forecasting Leaderboard

A benchmarking framework that compares **classical statistical, machine learning and time-series foundation models**
on four public datasets under **one rolling-origin backtesting protocol**, and scores every method on
**point accuracy, forecast uncertainty and practical cost (runtime)** together. A second study uses the results to
measure **whether model rankings transfer between datasets** and which series characteristics explain where they change.

All numbers below come from the result files in [`results/`](results/) and were measured on one CPU-only laptop
(see [Hardware](#hardware)).

## Key results

Relative scores are the geometric mean, over series and test windows, of model score / SeasonalNaive score
(below 1 = better than the baseline). SQL = scaled quantile loss, the uncertainty score. Full tables:
[`leaderboard.md`](results/20261027-213720_full/leaderboard.md).

| Model | Family | rel. MASE, all 4 datasets | rel. MASE, unseen datasets\* | rel. SQL, unseen\* | 80% coverage, unseen\* | Runtime, all 4 datasets (s) |
|---|---|---|---|---|---|---|
| Chronos-2 | foundation | **0.680** | **0.701** | **0.621** | 0.76 | 858 |
| Chronos-Bolt-small | foundation | 0.699 | 0.714 | 0.640 | 0.78 | 180 |
| Chronos-Bolt-tiny | foundation | 0.722 | 0.720 | 0.650 | 0.74 | 43 |
| AutoARIMA | statistical | 0.799 | 0.864 | 0.785 | 0.87 | 51,441 |
| LightGBM | ml | 0.885 | 0.962 | 0.860 | 0.79 | 86 |
| AutoETS | statistical | 0.894 | 0.854 | 0.789 | 0.87 | 878 |
| Ridge | ml | 0.899 | 0.945 | 0.874 | 0.79 | 19 |
| AutoTheta | statistical | 0.975 | 0.852 | 0.780 | 0.86 | 1,917 |
| SeasonalNaive | statistical | 1.000 | 1.000 | 1.000 | 0.88 | 5 |

\*M5 and Tourism: datasets not in the documented pretraining data of the Chronos models (see [Limitations](#limitations)).

![Accuracy vs runtime per dataset](results/20261027-213720_full/accuracy_vs_cost.png)

- **Accuracy.** Chronos-2 ranks first on every dataset. The three Chronos models take ranks 1–3 on M4 Hourly, M5 and
  Tourism, including the two datasets they were not trained on; on M4 Monthly, AutoARIMA ranks second.
- **Cost.** Chronos-Bolt-tiny is more accurate than AutoARIMA overall (0.722 vs 0.799) and needed 43 s instead of
  51,441 s. Chronos-2 is the most accurate model, at 20× the runtime of Bolt-tiny for a 6% lower relative MASE.
- **Uncertainty.** Chronos has the lowest quantile loss, but its 80% intervals are too narrow (coverage 0.74–0.78
  on unseen data). Statistical intervals are too wide (0.86–0.88). The ML models' conformal intervals are closest to 0.80.
- **No family of classical/ML models wins everywhere.** AutoETS and AutoTheta are worse than SeasonalNaive on
  M4 Hourly; LightGBM is worse than SeasonalNaive on M5.
- **Pretraining contamination matters.** M4 is in the Chronos training data. On M4 Monthly, Chronos-2's lead over
  AutoARIMA shrinks from 0.034 (earliest window) to 0.003 in the official M4 test period. That fits memorisation,
  but it is a single window and not proof.

## Benchmark transferability study

Does the ranking of methods on one dataset predict the ranking on another? Models are ranked per dataset and
compared with Spearman and Kendall rank correlation. Then every series gets five characteristics
(seasonality, trend, intermittency, length, noise) and the models are re-ranked within low / medium / high groups.
Full output: [`transfer.md`](results/20261027-213720_full/transfer/transfer.md).

![Rank correlation between datasets](results/20261027-213720_full/transfer/rank_correlation.png)

- All rank correlations are positive; **M5 and Tourism agree most (Spearman 0.93), M4 Hourly least (0.55–0.62)**.
- Rankings change most on **highly intermittent and highly noisy series** (Spearman 0.75 vs the overall ranking):
  LightGBM drops to last, AutoTheta rises to 4th. AutoARIMA ranks first on high-trend and low-noise series.
- **Caveat:** some groups are mostly one dataset (high intermittency = 93% M5; high trend = 100% M4), so for those
  the characteristic cannot be separated from the dataset. The composition of every group is reported.
- With 9 models, each dataset-to-dataset correlation rests on 9 ranks, so small differences between pairs are not meaningful.

![Model ranks by series characteristic](results/20261027-213720_full/transfer/ranks_by_feature_group.png)

## M5 breakdowns

M5 (Walmart daily unit sales) is the most industrial-like dataset: intermittent, segmented and hierarchical.
Full output: [`breakdowns.md`](results/20261027-213720_full/breakdowns/breakdowns.md).

- **Segments.** The ranking is stable across 3 categories, 3 states and 10 stores (Chronos 1–3, LightGBM last).
- **History length.** Chronos also ranks first on products with under one year of history (only 39 series × windows).
- **Silent products.** Removing products with no sale in the last 90 days of training (68 of 3,000) changes no rank.
- **Aggregation level.** The same 1,000 products summed into 30 store × category series (separate run,
  [`20261028-162329_m5_store`](results/20261028-162329_m5_store/)). The ranking is nearly the same (Spearman 0.95),
  but the gap closes: Chronos-2 vs AutoETS is 0.710 vs 0.914 at product level and 0.783 vs 0.809 at store level.
  Forecasts are made directly at each level, without reconciliation.

## Method

**Datasets** (loaded by [`src/fleader/data/`](src/fleader/data/); subsets drawn with a fixed seed after the length filter):

| Dataset | Series | Length (min–max) | Season | Horizon |
|---|---|---|---|---|
| M4 Monthly | 1,000 sampled from 48,000 | 78–1,032 | 12 | 18 |
| M4 Hourly | all 414 | 748–1,008 | 24 | 48 |
| M5 | 1,000 product-store series sampled from 30,490 | 114–1,941 | 7 | 28 |
| Tourism (TourismLarge, bottom level) | 304 region × purpose | 228 | 12 | 12 |
| M5 store level (separate run) | 30 store × category sums of the M5 sample | 1,941 | 7 | 28 |

M5 series start on each product's first price week (before that it was not on the shelf). Zero sales after that are
kept, because stock-outs and zero demand cannot be told apart.

**Protocol** ([`protocol.py`](src/fleader/protocol.py)): 3 test windows per series, each one horizon long, cutoffs
moving forward by one horizon, counted from each series' end. Every model gets exactly the same training data and
test windows. Series must be at least 3 horizons + 2 seasons long. Unit tests check that no training row lies after
its cutoff. Forecasts are clipped at 0 for every model, since all datasets are non-negative.

**Metrics** ([`metrics.py`](src/fleader/metrics.py)): MASE (main point metric, scaled by the in-sample seasonal naive
error), RMSSE, sMAPE; scaled quantile loss over the quantiles 0.1–0.9 (an approximation of CRPS); coverage and width
of the 80% interval; wall-clock fit + predict time and peak RAM per window; model size on disk.

**Models** ([`src/fleader/models/`](src/fleader/models/)):

| Family | Models | Uncertainty |
|---|---|---|
| Statistical (statsforecast) | SeasonalNaive, AutoETS, AutoTheta, AutoARIMA (library defaults) | native prediction intervals → quantiles |
| ML (mlforecast, global) | Ridge, LightGBM; lags 1…season, seasonal differencing + per-series scaling | split conformal on the last horizon of training data |
| Foundation (chronos-forecasting) | Chronos-Bolt-tiny (9M), Chronos-Bolt-small (48M), Chronos-2 (120M); zero-shot | native quantiles; median = point forecast |

**Fair compute budget.** Every model gets the same 4 cores. statsforecast starts worker processes on every call
(about 12 s on Windows), which only pays off for heavy models, so each model uses its faster setting, measured with
[`scripts/check_statsforecast_jobs.py`](scripts/check_statsforecast_jobs.py): SeasonalNaive and AutoTheta 1 job,
all others 4 jobs/threads. The setting changes runtime only, not the forecasts.

## Hardware

All runtimes were measured on one machine, recorded in each run's `meta.json`:

- Dell Latitude, Intel Core i7-1165G7 (4 cores / 8 threads), 15.7 GB RAM, **CPU only** (no GPU used)
- Windows 11 (build 26200), Python 3.11.6, torch 2.14.1+cpu, statsforecast 2.1.1, mlforecast 1.1.0,
  lightgbm 4.7.0, chronos-forecasting 2.3.2
- Plugged in, other applications closed; the main run was one uninterrupted session of about 15.5 hours

Absolute runtimes are specific to this laptop; the relative cost between models is the comparable part.

## How to rerun

```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt          # exact versions: requirements.lock
pip install -e . --no-build-isolation
pytest                                    # protocol, metric and clipping tests

python -m fleader.runner --config configs/main.yaml --tag full                    # main benchmark
python -m fleader.runner --config configs/main.yaml --datasets m5_store --tag m5_store
python -m fleader.report results/<run>                                             # leaderboard + plot
python -m fleader.transfer results/<run>                                           # transferability study
python -m fleader.breakdowns results/<run> --store-run results/<m5_store run>      # M5 breakdowns
```

Datasets download to `data/` and Chronos weights from Hugging Face on first use. An interrupted run continues with
`python -m fleader.runner --resume results/<run>`. Each run saves a copy of its code and config.

**Adding a model or dataset** = one adapter or loader file plus one registry entry
([`models/__init__.py`](src/fleader/models/__init__.py), [`data/registry.py`](src/fleader/data/registry.py));
the protocol, metrics and reports do not change.

## Limitations

- **Pretraining contamination.** M4 Hourly and Monthly are in the documented training data of Chronos and Chronos-2.
  M5 is documented as unseen; TourismLarge is not listed. For Chronos-Bolt the training datasets are not published,
  so M4 is assumed seen. Sources are in [`models/pretraining.py`](src/fleader/models/pretraining.py).
- **Public data only.** Four datasets, one run, one machine. No industrial data, no external covariates.
- **Defaults, not tuning.** Statistical models use library defaults (AutoARIMA's stepwise search hit its 94-model cap
  on some hourly series); ML models use one feature setup for all datasets.
- **M5 zeros.** Stock-outs cannot be separated from zero demand.
- **Series features.** STL uses one season per dataset, so the weekly cycle of hourly data is not measured.
- **Store level.** Only 30 series, and no reconciliation between levels.
- **Two foundation-model families from one vendor** (Chronos). TimesFM and Moirai were left out to keep CPU cost manageable.

## Next step

The open question is whether these public-benchmark rankings hold on real industrial data: segmented, hierarchical,
with short histories and external drivers. The framework is built for that step: an internal dataset is one more
loader, evaluated under the same protocol, and the transferability study then shows whether, and on which kinds of
series, the public rankings carry over.

## Repository structure

```
configs/main.yaml          models, datasets, windows, core budget
src/fleader/
  data/                    one loader per dataset + registry
  models/                  one adapter per model family + registry; pretraining.py (contamination table)
  protocol.py              rolling-origin splitter
  metrics.py               MASE, RMSSE, sMAPE, quantile loss, coverage
  runner.py                models × datasets × windows, timed; saves scores + metadata
  report.py                leaderboard tables + accuracy-vs-cost plot
  transfer.py              transferability study
  breakdowns.py            M5 segments, history length, silent products, aggregation level
  hardware.py              machine info recorded with every run
tests/                     unit tests (leakage, metrics by hand, clipping)
scripts/                   n_jobs timing check
notebooks/                 data exploration and a step-by-step pipeline walkthrough
results/                   run outputs: scores, runtimes, metadata, reports
```
