"""Investigation: is statsforecast with n_jobs=4 slow because of the models, or because of worker start-up?

Background: in the first runner test, SeasonalNaive took ~12 s per window on Tourism inside the runner,
but ~0.2 s in a direct test with n_jobs=1. With n_jobs > 1, statsforecast starts worker processes for
every forecast call; on Windows each worker starts a fresh Python. This script times each model with 1 and 4
jobs, twice, to see whether the extra cost is paid on every call or only once.

    python -u scripts/check_statsforecast_jobs.py --datasets tourism --models AutoTheta

Results (27 Oct 2026, i7-1165G7, plugged in), seconds for one test window, two repeats:
    tourism     SeasonalNaive  1 job:   0.2 /   0.2    4 jobs:  12.5 /  12.2   peak  505 vs 2398 MB
    tourism     AutoETS        1 job:  22.9 /  22.2    4 jobs:  19.0 /  20.3   peak  506 vs 2401 MB
    tourism     AutoARIMA      1 job: 548.6 / 528.7    4 jobs: 222.3 / 229.9   peak  507 vs 2409 MB
    m4_monthly  SeasonalNaive  1 job:   0.5 /   0.5    4 jobs:  14.5 /  13.7   peak 1009 vs 2903 MB
    tourism     AutoTheta      1 job:   7.4 /   8.2    4 jobs:  13.9 /  14.9   peak  504 vs 2399 MB
Chosen (configs/main.yaml): SeasonalNaive 1, AutoTheta 1, AutoETS 4, AutoARIMA 4.
Caveat: measured on one dataset/window each; the AutoETS gap (22 s vs 19 s) is small.
Conclusion: the ~12 s worker start-up is paid on every call; it only pays off for heavy models.
Each statistical model uses whichever setting is faster, within the same 4-core budget as every other model.
"""

import argparse
import time

from fleader.data.registry import DATASETS, load_dataset
from fleader.models.statistical import StatsForecastModel
from fleader.protocol import rolling_origin
from fleader.runner import PeakMemory

if __name__ == "__main__":  # required on Windows: worker processes re-import this file
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=["tourism", "m4_monthly"])
    p.add_argument("--models", nargs="*", default=["SeasonalNaive", "AutoETS", "AutoARIMA"])
    args = p.parse_args()

    for ds in args.datasets:
        spec = DATASETS[ds]
        w = next(rolling_origin(load_dataset(ds), spec.horizon, 3))
        for name in args.models:
            for n_jobs in (1, 4):
                m = StatsForecastModel(name, n_jobs)
                m.load()
                times = []
                for _ in range(2):
                    with PeakMemory() as mem:
                        t = time.perf_counter()
                        m.forecast(w.train, spec.horizon, spec.freq, spec.season_length)
                        times.append(time.perf_counter() - t)
                print(f"{ds:11} {name:13} n_jobs={n_jobs}  1st={times[0]:6.1f}s  2nd={times[1]:6.1f}s  "
                      f"peak={mem.peak_mb:5.0f} MB", flush=True)
