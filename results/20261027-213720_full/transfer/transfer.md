# Benchmark transferability

Run: 20261027-213720_full. Models ranked per dataset (1 = best); rank correlation compares every dataset pair: 1 = identical order, 0 = unrelated, -1 = reversed.
Each correlation rests on 9 ranked models, so small differences between pairs are not meaningful.

## Ranks by rel_MASE (point accuracy)

| model | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| AutoARIMA | 4 | 2 | 6 | 6 |
| AutoETS | 8 | 4 | 4 | 5 |
| AutoTheta | 9 | 6 | 5 | 4 |
| Chronos-2 | 1 | 1 | 1 | 1 |
| Chronos-Bolt-small | 2 | 3 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 5 | 3 | 3 |
| LightGBM | 5 | 7 | 9 | 7 |
| Ridge | 6 | 8 | 7 | 8 |
| SeasonalNaive | 7 | 9 | 8 | 9 |

### Spearman correlation, rel_MASE

| dataset | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| m4_hourly | 1.00 | 0.62 | 0.55 | 0.58 |
| m4_monthly | 0.62 | 1.00 | 0.77 | 0.78 |
| m5 | 0.55 | 0.77 | 1.00 | 0.93 |
| tourism | 0.58 | 0.78 | 0.93 | 1.00 |

### Kendall correlation, rel_MASE

| dataset | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| m4_hourly | 1.00 | 0.50 | 0.44 | 0.50 |
| m4_monthly | 0.50 | 1.00 | 0.61 | 0.67 |
| m5 | 0.44 | 0.61 | 1.00 | 0.83 |
| tourism | 0.50 | 0.67 | 0.83 | 1.00 |

## Ranks by rel_SQL (uncertainty)

| model | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| AutoARIMA | 4 | 5 | 6 | 5 |
| AutoETS | 8 | 4 | 5 | 6 |
| AutoTheta | 9 | 6 | 4 | 4 |
| Chronos-2 | 1 | 1 | 1 | 1 |
| Chronos-Bolt-small | 2 | 2 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 3 | 3 | 3 |
| LightGBM | 5 | 7 | 8 | 7 |
| Ridge | 6 | 8 | 7 | 8 |
| SeasonalNaive | 7 | 9 | 9 | 9 |

### Spearman correlation, rel_SQL

| dataset | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| m4_hourly | 1.00 | 0.68 | 0.57 | 0.65 |
| m4_monthly | 0.68 | 1.00 | 0.93 | 0.93 |
| m5 | 0.57 | 0.93 | 1.00 | 0.97 |
| tourism | 0.65 | 0.93 | 0.97 | 1.00 |

### Kendall correlation, rel_SQL

| dataset | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| m4_hourly | 1.00 | 0.61 | 0.44 | 0.56 |
| m4_monthly | 0.61 | 1.00 | 0.83 | 0.83 |
| m5 | 0.44 | 0.83 | 1.00 | 0.89 |
| tourism | 0.56 | 0.83 | 0.89 | 1.00 |

![rank correlation](rank_correlation.png)

## Series characteristics (median per dataset)

Computed per series and test window on the training data only. seasonality / trend: strength 0-1 (STL); intermittency: share of zeros; length: training observations; noise: std(remainder) / std(y).

| dataset | seasonality | trend | intermittency | length | noise |
| --- | --- | --- | --- | --- | --- |
| m4_hourly | 0.98 | 0.90 | 0.00 | 864.00 | 0.13 |
| m4_monthly | 0.57 | 0.97 | 0.00 | 182.00 | 0.17 |
| m5 | 0.37 | 0.34 | 0.66 | 1787.00 | 0.69 |
| tourism | 0.46 | 0.17 | 0.03 | 204.00 | 0.69 |

## Where rankings change

Series grouped low / medium / high on each characteristic (tertiles pooled over all datasets; intermittency: no zeros / under 50% / 50%+ zeros). Models ranked by relative MASE inside each group.

### Agreement of each group's ranking with the overall ranking (Spearman)

| group | spearman_vs_overall | best_model |
| --- | --- | --- |
| seasonality low | 0.88 | Chronos-2 |
| seasonality medium | 0.93 | Chronos-2 |
| seasonality high | 0.93 | Chronos-2 |
| trend low | 0.8 | Chronos-2 |
| trend medium | 0.88 | Chronos-2 |
| trend high | 0.88 | AutoARIMA |
| intermittency low | 0.97 | Chronos-2 |
| intermittency medium | 0.85 | Chronos-2 |
| intermittency high | 0.75 | Chronos-2 |
| length low | 0.93 | Chronos-2 |
| length medium | 0.93 | Chronos-2 |
| length high | 0.9 | Chronos-2 |
| noise low | 0.85 | AutoARIMA |
| noise medium | 0.9 | Chronos-2 |
| noise high | 0.75 | Chronos-2 |

### Rank of every model in every group (1 = best)

| model | seasonality low | seasonality medium | seasonality high | trend low | trend medium | trend high | intermittency low | intermittency medium | intermittency high | length low | length medium | length high | noise low | noise medium | noise high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 |
| Chronos-Bolt-small | 2 | 2 | 2 | 2 | 2 | 3 | 2 | 3 | 2 | 2 | 2 | 2 | 3 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 3 | 3 | 3 | 3 | 4 | 4 | 2 | 3 | 3 | 3 | 3 | 4 | 3 | 3 |
| AutoARIMA | 4 | 5 | 4 | 6 | 4 | 1 | 3 | 6 | 6 | 5 | 4 | 4 | 1 | 4 | 6 |
| AutoETS | 5 | 4 | 7 | 4 | 6 | 6 | 6 | 4 | 5 | 4 | 7 | 5 | 7 | 6 | 5 |
| LightGBM | 9 | 7 | 5 | 9 | 8 | 5 | 5 | 7 | 9 | 7 | 5 | 9 | 5 | 7 | 9 |
| Ridge | 7 | 8 | 6 | 7 | 7 | 7 | 7 | 8 | 7 | 8 | 6 | 6 | 6 | 8 | 7 |
| AutoTheta | 6 | 6 | 9 | 5 | 5 | 8 | 8 | 5 | 4 | 6 | 9 | 7 | 8 | 5 | 4 |
| SeasonalNaive | 8 | 9 | 8 | 8 | 9 | 9 | 9 | 9 | 8 | 9 | 8 | 8 | 9 | 9 | 8 |

### Which datasets make up each group (share of series)

A group made mostly of one dataset cannot separate the characteristic from the dataset.

|  | m4_hourly | m4_monthly | m5 | tourism |
| --- | --- | --- | --- | --- |
| seasonality low | 0.00 | 0.23 | 0.68 | 0.09 |
| seasonality medium | 0.00 | 0.39 | 0.42 | 0.18 |
| seasonality high | 0.45 | 0.48 | 0.00 | 0.07 |
| trend low | 0.04 | 0.04 | 0.59 | 0.33 |
| trend medium | 0.19 | 0.29 | 0.51 | 0.01 |
| trend high | 0.23 | 0.77 | 0.00 | 0.00 |
| intermittency low | 0.27 | 0.66 | 0.00 | 0.07 |
| intermittency medium | 0.00 | 0.00 | 0.67 | 0.33 |
| intermittency high | 0.00 | 0.00 | 0.93 | 0.07 |
| length low | 0.00 | 0.66 | 0.01 | 0.34 |
| length medium | 0.37 | 0.44 | 0.19 | 0.00 |
| length high | 0.09 | 0.00 | 0.91 | 0.00 |
| noise low | 0.29 | 0.70 | 0.00 | 0.00 |
| noise medium | 0.16 | 0.38 | 0.34 | 0.12 |
| noise high | 0.00 | 0.02 | 0.76 | 0.21 |

![ranks by feature group](ranks_by_feature_group.png)
