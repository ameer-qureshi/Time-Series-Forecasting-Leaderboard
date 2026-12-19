# M5 breakdowns

Run: 20261027-213720_full. Relative MASE = geometric mean of model / SeasonalNaive over series and windows (below 1 = better). Groups are measured on training data only.

## A. By product category

Relative MASE:

| model | FOODS | HOBBIES | HOUSEHOLD |
| --- | --- | --- | --- |
| Chronos-2 | 0.76 | 0.65 | 0.69 |
| Chronos-Bolt-small | 0.77 | 0.66 | 0.71 |
| Chronos-Bolt-tiny | 0.77 | 0.67 | 0.71 |
| AutoETS | 0.87 | 0.98 | 0.93 |
| AutoTheta | 0.88 | 0.98 | 0.92 |
| AutoARIMA | 0.89 | 0.99 | 0.94 |
| Ridge | 0.96 | 1.01 | 0.98 |
| SeasonalNaive | 1.00 | 1.00 | 1.00 |
| LightGBM | 0.99 | 1.15 | 1.07 |

Series x windows per group: FOODS 1299, HOBBIES 609, HOUSEHOLD 1092

Rank (1 = best):

| model | FOODS | HOBBIES | HOUSEHOLD |
| --- | --- | --- | --- |
| Chronos-2 | 1 | 1 | 1 |
| Chronos-Bolt-small | 2 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 3 | 3 |
| AutoETS | 4 | 5 | 5 |
| AutoTheta | 5 | 4 | 4 |
| AutoARIMA | 6 | 6 | 6 |
| Ridge | 7 | 8 | 7 |
| SeasonalNaive | 9 | 7 | 8 |
| LightGBM | 8 | 9 | 9 |

## A. By state

Relative MASE:

| model | CA | TX | WI |
| --- | --- | --- | --- |
| Chronos-2 | 0.72 | 0.69 | 0.71 |
| Chronos-Bolt-small | 0.73 | 0.71 | 0.73 |
| Chronos-Bolt-tiny | 0.74 | 0.72 | 0.73 |
| AutoETS | 0.90 | 0.93 | 0.92 |
| AutoTheta | 0.90 | 0.93 | 0.92 |
| AutoARIMA | 0.91 | 0.94 | 0.93 |
| Ridge | 0.97 | 0.98 | 0.98 |
| SeasonalNaive | 1.00 | 1.00 | 1.00 |
| LightGBM | 1.04 | 1.08 | 1.05 |

Series x windows per group: CA 1200, TX 930, WI 870

Rank (1 = best):

| model | CA | TX | WI |
| --- | --- | --- | --- |
| Chronos-2 | 1 | 1 | 1 |
| Chronos-Bolt-small | 2 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 3 | 3 |
| AutoETS | 4 | 4 | 4 |
| AutoTheta | 5 | 5 | 5 |
| AutoARIMA | 6 | 6 | 6 |
| Ridge | 7 | 7 | 7 |
| SeasonalNaive | 8 | 8 | 8 |
| LightGBM | 9 | 9 | 9 |

## A. By store

Relative MASE:

| model | CA_1 | CA_2 | CA_3 | CA_4 | TX_1 | TX_2 | TX_3 | WI_1 | WI_2 | WI_3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 0.74 | 0.73 | 0.74 | 0.69 | 0.68 | 0.70 | 0.69 | 0.74 | 0.71 | 0.69 |
| Chronos-Bolt-small | 0.75 | 0.75 | 0.74 | 0.70 | 0.70 | 0.72 | 0.72 | 0.75 | 0.73 | 0.70 |
| Chronos-Bolt-tiny | 0.76 | 0.75 | 0.75 | 0.71 | 0.71 | 0.72 | 0.72 | 0.76 | 0.74 | 0.71 |
| AutoETS | 0.87 | 0.90 | 0.91 | 0.91 | 0.95 | 0.92 | 0.93 | 0.93 | 0.93 | 0.89 |
| AutoTheta | 0.87 | 0.90 | 0.91 | 0.92 | 0.95 | 0.92 | 0.93 | 0.93 | 0.92 | 0.90 |
| AutoARIMA | 0.88 | 0.92 | 0.92 | 0.91 | 0.95 | 0.93 | 0.94 | 0.94 | 0.94 | 0.90 |
| Ridge | 0.95 | 0.97 | 0.98 | 0.98 | 0.99 | 0.98 | 0.98 | 0.99 | 0.98 | 0.98 |
| SeasonalNaive | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| LightGBM | 1.00 | 1.05 | 1.04 | 1.05 | 1.10 | 1.09 | 1.05 | 1.06 | 1.04 | 1.03 |

Series x windows per group: CA_1 279, CA_2 261, CA_3 312, CA_4 348, TX_1 291, TX_2 330, TX_3 309, WI_1 297, WI_2 288, WI_3 285

Rank (1 = best):

| model | CA_1 | CA_2 | CA_3 | CA_4 | TX_1 | TX_2 | TX_3 | WI_1 | WI_2 | WI_3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Chronos-Bolt-small | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| AutoETS | 5 | 5 | 5 | 4 | 4 | 5 | 5 | 5 | 5 | 4 |
| AutoTheta | 4 | 4 | 4 | 6 | 6 | 4 | 4 | 4 | 4 | 6 |
| AutoARIMA | 6 | 6 | 6 | 5 | 5 | 6 | 6 | 6 | 6 | 5 |
| Ridge | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| SeasonalNaive | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| LightGBM | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |

## B. By history length at the forecast cutoff

Relative MASE:

| model | under 1 year | 1-3 years | 3+ years |
| --- | --- | --- | --- |
| Chronos-2 | 0.68 | 0.69 | 0.72 |
| Chronos-Bolt-small | 0.69 | 0.70 | 0.73 |
| Chronos-Bolt-tiny | 0.69 | 0.71 | 0.74 |
| AutoETS | 0.86 | 0.95 | 0.91 |
| AutoTheta | 0.87 | 0.94 | 0.91 |
| AutoARIMA | 0.88 | 0.95 | 0.92 |
| Ridge | 0.95 | 0.99 | 0.98 |
| SeasonalNaive | 1.00 | 1.00 | 1.00 |
| LightGBM | 1.04 | 1.08 | 1.04 |

Series x windows per group: under 1 year 39, 1-3 years 643, 3+ years 2318

Rank (1 = best):

| model | under 1 year | 1-3 years | 3+ years |
| --- | --- | --- | --- |
| Chronos-2 | 1 | 1 | 1 |
| Chronos-Bolt-small | 2 | 2 | 2 |
| Chronos-Bolt-tiny | 3 | 3 | 3 |
| AutoETS | 4 | 5 | 4 |
| AutoTheta | 5 | 4 | 5 |
| AutoARIMA | 6 | 6 | 6 |
| Ridge | 7 | 7 | 7 |
| SeasonalNaive | 8 | 8 | 8 |
| LightGBM | 9 | 9 | 9 |

## C. Robustness: without long-silent products (no sale in the last 90 days of training)

Silent series x windows: 68 of 3000. The main results keep them (a silent product may still sell again); this check shows whether they change the ranking.

| model | with silent | without silent | rank with | rank without |
| --- | --- | --- | --- | --- |
| Chronos-2 | 0.710 | 0.706 | 1 | 1 |
| Chronos-Bolt-small | 0.725 | 0.721 | 2 | 2 |
| Chronos-Bolt-tiny | 0.731 | 0.727 | 3 | 3 |
| AutoETS | 0.914 | 0.913 | 4 | 4 |
| AutoTheta | 0.915 | 0.914 | 5 | 5 |
| AutoARIMA | 0.924 | 0.922 | 6 | 6 |
| Ridge | 0.978 | 0.978 | 7 | 7 |
| SeasonalNaive | 1.000 | 1.000 | 8 | 8 |
| LightGBM | 1.052 | 1.047 | 9 | 9 |

## D. Aggregation level: product vs store x category totals

Product level: 1,000 product-store series (20261027-213720_full). Store level: the same products summed to 30 store x category series (20261028-162329_m5_store). Same protocol, models and laptop. Forecasts are made directly at each level; no reconciliation between levels.

| model | rel_MASE product | rank product | seconds product | rel_MASE store | rank store | seconds store |
| --- | --- | --- | --- | --- | --- | --- |
| Chronos-2 | 0.710 | 1 | 489 | 0.783 | 1 | 15 |
| Chronos-Bolt-small | 0.725 | 2 | 107 | 0.793 | 2 | 3 |
| Chronos-Bolt-tiny | 0.731 | 3 | 26 | 0.806 | 3 | 1 |
| AutoETS | 0.914 | 4 | 350 | 0.809 | 4 | 47 |
| AutoTheta | 0.915 | 5 | 1666 | 0.824 | 5 | 82 |
| AutoARIMA | 0.924 | 6 | 13722 | 0.862 | 6 | 546 |
| Ridge | 0.978 | 7 | 8 | 0.902 | 8 | 2 |
| SeasonalNaive | 1.000 | 8 | 2 | 1.000 | 9 | 0 |
| LightGBM | 1.052 | 9 | 46 | 0.892 | 7 | 4 |

Spearman correlation of the two rankings: 0.95
