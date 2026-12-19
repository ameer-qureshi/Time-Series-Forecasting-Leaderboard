"""Milestone 5: M5 results broken down the way industrial data is organised.

    python -m fleader.breakdowns results/<run folder>

A. by segment: product category, state, store (parsed from the M5 id, e.g. FOODS_1_051_TX_2)
B. by history length: how long the product had been on sale at the forecast cutoff
C. robustness: leaderboard with and without long-silent products (no sale in the last 90 days of training)
D. aggregation level: the same products summed per store x category (dataset m5_store, a separate run),
   compared with product level. Needs --store-run.
Built from the run's saved scores; history length and silence are measured on training data only.
Writes into <run folder>/breakdowns/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fleader.data.registry import DATASETS, load_dataset
from fleader.protocol import rolling_origin
from fleader.report import leaderboard
from fleader.transfer import markdown

KEYS = ["dataset", "window", "unique_id"]
SILENT_DAYS = 90
LENGTH_BINS = [0, 365, 3 * 365, np.inf]
LENGTH_LABELS = ["under 1 year", "1-3 years", "3+ years"]


def relative_by(scores: pd.DataFrame, labels: pd.DataFrame, col: str) -> pd.DataFrame:
    """Relative MASE (geometric mean of model / SeasonalNaive) of every model in every group of `col`."""
    base = scores.loc[scores["model"] == "SeasonalNaive", KEYS + ["mase"]].rename(columns={"mase": "base"})
    df = scores[KEYS + ["model", "mase"]].merge(base, on=KEYS).merge(labels[KEYS + [col]], on=KEYS)
    df = df[(df["mase"] > 0) & (df["base"] > 0)]
    rel = np.exp(np.log(df["mase"] / df["base"]).groupby([df[col], df["model"]], observed=True).mean())
    return rel.unstack(col)


def counts_line(rel: pd.DataFrame, labels: pd.DataFrame, col: str) -> str:
    """Number of series x windows behind every group, so small groups are not over-read."""
    counts = labels[col].value_counts().reindex(rel.columns)
    return "Series x windows per group: " + ", ".join(f"{g} {n}" for g, n in counts.items())


def m5_labels(n_windows: int) -> pd.DataFrame:
    """Segment, history length and silence of every M5 series in every test window (training data only)."""
    spec = DATASETS["m5"]
    df = load_dataset("m5", n_windows=n_windows)
    rows = []
    for w in rolling_origin(df, spec.horizon, n_windows):
        for uid, g in w.train.groupby("unique_id", sort=False):
            y = g["y"].to_numpy()
            rows.append({"dataset": "m5", "window": w.index, "unique_id": uid, "length": len(y),
                         "silent": bool((y[-SILENT_DAYS:] == 0).all())})
    labels = pd.DataFrame(rows)
    parts = labels["unique_id"].str.split("_")  # e.g. FOODS_1_051_TX_2 -> category FOODS, store TX_2
    labels["category"] = parts.str[0]
    labels["state"] = parts.str[-2]
    labels["store"] = parts.str[-2] + "_" + parts.str[-1]
    labels["history"] = pd.cut(labels["length"], LENGTH_BINS, labels=LENGTH_LABELS)
    return labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--store-run", type=Path, help="run folder with the m5_store dataset, for part D")
    args = p.parse_args()
    run_dir = args.run_dir
    out = run_dir / "breakdowns"
    out.mkdir(exist_ok=True)

    config = json.loads((run_dir / "meta.json").read_text())["config"]
    scores = pd.read_parquet(run_dir / "scores.parquet")
    scores = scores[scores["dataset"] == "m5"]
    labels_path = out / "m5_labels.parquet"
    if labels_path.exists():
        labels = pd.read_parquet(labels_path)
    else:
        labels = m5_labels(config["n_windows"])
        labels.to_parquet(labels_path)

    overall = relative_by(scores, labels.assign(all="all M5"), "all")
    order = overall["all M5"].sort_values().index  # models listed best-first on all of M5
    lines = ["# M5 breakdowns", "",
             f"Run: {run_dir.name}. Relative MASE = geometric mean of model / SeasonalNaive over series and "
             "windows (below 1 = better). Groups are measured on training data only.", ""]

    for col, title in [("category", "A. By product category"), ("state", "A. By state"),
                       ("store", "A. By store"), ("history", "B. By history length at the forecast cutoff")]:
        rel = relative_by(scores, labels, col).reindex(order)
        rel.to_csv(out / f"by_{col}.csv")
        ranks = rel.rank()
        lines += [f"## {title}", "", "Relative MASE:", "", markdown(rel), "", counts_line(rel, labels, col), "",
                  "Rank (1 = best):", "", markdown(ranks, "{:.0f}"), ""]

    # C: drop products that sold nothing in the last 90 days of training, then re-score
    keep = labels.loc[~labels["silent"], KEYS]
    rel_all = overall["all M5"]
    rel_kept = relative_by(scores.merge(keep, on=KEYS), keep.assign(all="all"), "all")["all"]
    robust = pd.DataFrame({"with silent": rel_all, "without silent": rel_kept}).reindex(order)
    robust["rank with"] = robust["with silent"].rank().astype(int)
    robust["rank without"] = robust["without silent"].rank().astype(int)
    robust.to_csv(out / "silent_robustness.csv")
    robust[["with silent", "without silent"]] = robust[["with silent", "without silent"]].map("{:.3f}".format)
    lines += [f"## C. Robustness: without long-silent products (no sale in the last {SILENT_DAYS} days of training)",
              "", f"Silent series x windows: {int(labels['silent'].sum())} of {len(labels)}. "
              "The main results keep them (a silent product may still sell again); this check shows whether they "
              "change the ranking.",
              "", markdown(robust, "{}"), ""]

    # D: same products, one level up the hierarchy (store x category totals), from a separate run
    if args.store_run:
        def level(run, ds):
            t = leaderboard(run).query("dataset == @ds").set_index("model")
            return t[["rel_MASE", "rank", "seconds"]]
        product, store = level(run_dir, "m5"), level(args.store_run, "m5_store")
        both = product.join(store, lsuffix=" product", rsuffix=" store").reindex(order)
        both.to_csv(out / "aggregation_level.csv")
        rho = spearmanr(both["rank product"], both["rank store"]).statistic
        table = both.copy()
        for c in table:
            table[c] = table[c].map("{:.3f}".format if c.startswith("rel") else "{:.0f}".format)
        lines += ["## D. Aggregation level: product vs store x category totals", "",
                  f"Product level: 1,000 product-store series ({run_dir.name}). Store level: the same products summed "
                  f"to 30 store x category series ({args.store_run.name}). Same protocol, models and laptop. "
                  "Forecasts are made directly at each level; no reconciliation between levels.", "",
                  markdown(table, "{}"), "",
                  f"Spearman correlation of the two rankings: {rho:.2f}", ""]

    (out / "breakdowns.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
