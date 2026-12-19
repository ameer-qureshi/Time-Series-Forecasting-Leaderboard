# Leaderboard: 20261027-213720_full

Relative scores are geometric means of model / SeasonalNaive per series and window (below 1 = better).
SQL = scaled quantile loss (uncertainty). coverage80 should be close to 0.80. Runtime = fit + predict over all test windows.
seen_in_pretraining: whether a foundation model's documented training data includes the dataset (sources in src/fleader/models/pretraining.py).

## Overall (all datasets)

| model | family | rel_MASE | rel_SQL | mean_rank | coverage80 | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | foundation | 0.680 | 0.620 | 1.0 | 0.75 | 857.6 |
| Chronos-Bolt-small | foundation | 0.699 | 0.648 | 2.2 | 0.79 | 179.6 |
| Chronos-Bolt-tiny | foundation | 0.722 | 0.674 | 3.5 | 0.77 | 43.0 |
| AutoARIMA | statistical | 0.799 | 0.756 | 4.5 | 0.84 | 51440.8 |
| LightGBM | ml | 0.885 | 0.829 | 7.0 | 0.80 | 86.4 |
| AutoETS | statistical | 0.894 | 0.854 | 5.2 | 0.80 | 877.9 |
| Ridge | ml | 0.899 | 0.853 | 7.2 | 0.80 | 18.6 |
| AutoTheta | statistical | 0.975 | 0.926 | 6.0 | 0.82 | 1917.0 |
| SeasonalNaive | statistical | 1.000 | 1.000 | 8.2 | 0.85 | 4.8 |

## Overall, datasets not seen in pretraining (m5, tourism)

| model | family | rel_MASE | rel_SQL | mean_rank | coverage80 | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | foundation | 0.701 | 0.621 | 1.0 | 0.76 | 508.7 |
| Chronos-Bolt-small | foundation | 0.714 | 0.640 | 2.0 | 0.78 | 110.7 |
| Chronos-Bolt-tiny | foundation | 0.720 | 0.650 | 3.0 | 0.74 | 27.5 |
| AutoTheta | statistical | 0.852 | 0.780 | 4.5 | 0.86 | 1691.4 |
| AutoETS | statistical | 0.854 | 0.789 | 4.5 | 0.87 | 417.7 |
| AutoARIMA | statistical | 0.864 | 0.785 | 6.0 | 0.87 | 14482.6 |
| Ridge | ml | 0.945 | 0.874 | 7.5 | 0.79 | 8.9 |
| LightGBM | ml | 0.962 | 0.860 | 8.0 | 0.79 | 49.8 |
| SeasonalNaive | statistical | 1.000 | 1.000 | 8.5 | 0.88 | 2.5 |

## m4_hourly

| model | rel_MASE | rel_SQL | MASE | coverage80 | seconds | peak_RAM_MB | family | rank | seen_in_pretraining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 0.615 | 0.571 | 0.805 | 0.74 | 100.2 | 1758 | foundation | 1 | yes |
| Chronos-Bolt-small | 0.639 | 0.611 | 0.853 | 0.81 | 20.0 | 1284 | foundation | 2 | yes |
| Chronos-Bolt-tiny | 0.696 | 0.678 | 0.937 | 0.82 | 4.6 | 868 | foundation | 3 | yes |
| AutoARIMA | 0.751 | 0.725 | 0.953 | 0.84 | 34184.7 | 2496 | statistical | 4 | - |
| LightGBM | 0.794 | 0.776 | 1.015 | 0.80 | 27.9 | 765 | ml | 5 | - |
| Ridge | 0.831 | 0.808 | 1.064 | 0.80 | 7.3 | 755 | ml | 6 | - |
| SeasonalNaive | 1.000 | 1.000 | 1.232 | 0.83 | 0.8 | 643 | statistical | 7 | - |
| AutoETS | 1.189 | 1.185 | 1.654 | 0.67 | 285.1 | 2528 | statistical | 8 | - |
| AutoTheta | 1.627 | 1.609 | 2.419 | 0.79 | 140.4 | 621 | statistical | 9 | - |

## m4_monthly

| model | rel_MASE | rel_SQL | MASE | coverage80 | seconds | peak_RAM_MB | family | rank | seen_in_pretraining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 0.708 | 0.672 | 1.036 | 0.77 | 248.7 | 1764 | foundation | 1 | yes |
| AutoARIMA | 0.727 | 0.731 | 1.070 | 0.78 | 2773.5 | 2459 | statistical | 2 | - |
| Chronos-Bolt-small | 0.732 | 0.705 | 1.061 | 0.80 | 48.8 | 1450 | foundation | 3 | yes |
| AutoETS | 0.736 | 0.722 | 1.067 | 0.77 | 175.1 | 2520 | statistical | 4 | - |
| Chronos-Bolt-tiny | 0.754 | 0.721 | 1.082 | 0.79 | 11.0 | 894 | foundation | 5 | yes |
| AutoTheta | 0.764 | 0.753 | 1.090 | 0.74 | 85.2 | 609 | statistical | 6 | - |
| LightGBM | 0.835 | 0.821 | 1.170 | 0.81 | 8.6 | 624 | ml | 7 | - |
| Ridge | 0.882 | 0.856 | 1.206 | 0.81 | 2.3 | 606 | ml | 8 | - |
| SeasonalNaive | 1.000 | 1.000 | 1.372 | 0.79 | 1.6 | 657 | statistical | 9 | - |

## m5

| model | rel_MASE | rel_SQL | MASE | coverage80 | seconds | peak_RAM_MB | family | rank | seen_in_pretraining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 0.710 | 0.581 | 0.864 | 0.79 | 489.4 | 2704 | foundation | 1 | no |
| Chronos-Bolt-small | 0.725 | 0.603 | 0.877 | 0.77 | 106.9 | 1983 | foundation | 2 | no |
| Chronos-Bolt-tiny | 0.731 | 0.620 | 0.879 | 0.71 | 26.3 | 1160 | foundation | 3 | no |
| AutoETS | 0.914 | 0.782 | 1.033 | 0.86 | 349.7 | 2598 | statistical | 4 | - |
| AutoTheta | 0.915 | 0.779 | 1.041 | 0.86 | 1666.2 | 697 | statistical | 5 | - |
| AutoARIMA | 0.924 | 0.789 | 1.039 | 0.86 | 13721.7 | 2200 | statistical | 6 | - |
| Ridge | 0.978 | 0.869 | 1.126 | 0.79 | 7.7 | 1028 | ml | 7 | - |
| SeasonalNaive | 1.000 | 1.000 | 1.178 | 0.91 | 2.0 | 720 | statistical | 8 | - |
| LightGBM | 1.052 | 0.894 | 1.178 | 0.79 | 45.6 | 1026 | ml | 9 | - |

## tourism

| model | rel_MASE | rel_SQL | MASE | coverage80 | seconds | peak_RAM_MB | family | rank | seen_in_pretraining |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 0.692 | 0.665 | 0.855 | 0.72 | 19.3 | 1524 | foundation | 1 | not listed |
| Chronos-Bolt-small | 0.703 | 0.680 | 0.849 | 0.79 | 3.9 | 1533 | foundation | 2 | not listed |
| Chronos-Bolt-tiny | 0.709 | 0.681 | 0.851 | 0.77 | 1.1 | 893 | foundation | 3 | not listed |
| AutoTheta | 0.794 | 0.780 | 0.911 | 0.87 | 25.2 | 525 | statistical | 4 | - |
| AutoETS | 0.798 | 0.797 | 0.895 | 0.88 | 68.0 | 2499 | statistical | 5 | - |
| AutoARIMA | 0.807 | 0.781 | 0.899 | 0.87 | 760.9 | 2114 | statistical | 6 | - |
| LightGBM | 0.880 | 0.828 | 0.972 | 0.78 | 4.3 | 559 | ml | 7 | - |
| Ridge | 0.912 | 0.880 | 1.025 | 0.78 | 1.2 | 547 | ml | 8 | - |
| SeasonalNaive | 1.000 | 1.000 | 1.140 | 0.86 | 0.5 | 621 | statistical | 9 | - |

![accuracy vs cost](accuracy_vs_cost.png)
