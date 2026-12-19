"""Benchmark Transferability Study: does the ranking of methods on one dataset predict the ranking on another?

    python -m fleader.transfer results/<run folder>

Part A: rank the models on every dataset, then compare the rankings of every dataset pair with rank correlation
(Spearman and Kendall). Built only from the run's saved scores; nothing is re-run.
Part B: characteristics of every series (seasonality, trend, intermittency, length, noise), computed per test
window on that window's training data only, i.e. what the models saw.
Part C: where rankings change. Series are grouped low / medium / high on each characteristic, the models are
ranked inside every group, and each group's ranking is compared with the overall ranking.
Writes into <run folder>/transfer/.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from statsmodels.tsa.seasonal import STL

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fleader.data.registry import DATASETS, load_dataset  # noqa: E402
from fleader.protocol import rolling_origin  # noqa: E402
from fleader.report import leaderboard  # noqa: E402

FEATURES = ["seasonality", "trend", "intermittency", "length", "noise"]

METRICS = {"rel_MASE": "point accuracy", "rel_SQL": "uncertainty"}
CORRELATIONS = {"spearman": spearmanr, "kendall": kendalltau}
# diverging: red = rankings disagree, grey = unrelated, blue = rankings agree
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list("agree", ["#e34948", "#f0efec", "#256abf"])


def markdown(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    """Markdown table with the index as first column (no tabulate dependency)."""
    rows = [[df.index.name or "", *df.columns], ["---"] * (len(df.columns) + 1),
            *[[str(i), *(fmt.format(v) for v in row)] for i, row in zip(df.index, df.to_numpy())]]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def rankings(table: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Models x datasets, 1 = best on that dataset."""
    return table.pivot(index="model", columns="dataset", values=metric).rank()


def rank_correlation(ranks: pd.DataFrame, method: str) -> pd.DataFrame:
    """Correlation of the model rankings for every pair of datasets (1 = same order, -1 = reversed)."""
    func = CORRELATIONS[method]
    cols = ranks.columns
    return pd.DataFrame([[func(ranks[a], ranks[b]).statistic for b in cols] for a in cols], index=cols, columns=cols)


def features_of(y: np.ndarray, season_length: int) -> dict:
    """Five characteristics of one training series, all scale-free so series and datasets are comparable.

    STL splits y into trend + seasonal + remainder. Strengths follow Wang, Smith & Hyndman (2006):
    1 - var(remainder) / var(component + remainder), clipped at 0; 1 = the component explains everything.
    noise = std(remainder) / std(y): share of the variation that neither trend nor seasonality explains.
    Constant series (std 0) get NaN for the STL-based features.
    """
    out = {"intermittency": float(np.mean(y == 0)), "length": len(y)}
    if np.std(y) == 0:
        return out | {"seasonality": np.nan, "trend": np.nan, "noise": np.nan}
    stl = STL(y, period=season_length).fit()
    r, t, s = stl.resid, stl.trend, stl.seasonal
    return out | {
        "seasonality": max(0.0, 1 - np.var(r) / np.var(s + r)),
        "trend": max(0.0, 1 - np.var(r) / np.var(t + r)),
        "noise": float(np.std(r) / np.std(y)),
    }


def series_features(datasets: list[str], n_windows: int) -> pd.DataFrame:
    """Features for every series x test window, on the same splits the benchmark used."""
    rows = []
    for name in datasets:
        spec = DATASETS[name]
        df = load_dataset(name, n_windows=n_windows)
        for w in rolling_origin(df, spec.horizon, n_windows):
            for uid, g in w.train.groupby("unique_id", sort=False):
                rows.append({"dataset": name, "window": w.index, "unique_id": uid,
                             **features_of(g["y"].to_numpy(dtype=float), spec.season_length)})
        print(f"features: {name} done ({df['unique_id'].nunique()} series x {n_windows} windows)", flush=True)
    return pd.DataFrame(rows)[["dataset", "window", "unique_id", *FEATURES]]


def feature_groups(features: pd.DataFrame) -> pd.DataFrame:
    """low / medium / high per feature, with cut points pooled over all datasets.

    Tertiles for most features. Intermittency is 0 for most series, so tertiles would collapse;
    it gets fixed groups instead: no zeros / under half zeros / half or more zeros.
    """
    labels = ["low", "medium", "high"]
    groups = features[["dataset", "window", "unique_id"]].copy()
    for f in FEATURES:
        if f == "intermittency":
            groups[f] = pd.cut(features[f], [-np.inf, 0, 0.5, np.inf], labels=labels)
        else:
            groups[f] = pd.qcut(features[f], 3, labels=labels)
    return groups


def where_rankings_change(scores: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Relative MASE (geometric mean of model / SeasonalNaive) and rank of every model inside every feature group."""
    keys = ["dataset", "window", "unique_id"]
    base = scores.loc[scores["model"] == "SeasonalNaive", keys + ["mase"]].rename(columns={"mase": "base"})
    df = scores[keys + ["model", "mase"]].merge(base, on=keys).merge(groups, on=keys)
    df = df[(df["mase"] > 0) & (df["base"] > 0)]
    df["log_ratio"] = np.log(df["mase"] / df["base"])
    rows = []
    for f in FEATURES:
        g = df.groupby([f, "model"], observed=True)["log_ratio"].mean().map(np.exp).rename("rel_MASE").reset_index()
        g = g.rename(columns={f: "group"}).assign(feature=f)
        g["rank"] = g.groupby("group", observed=True)["rel_MASE"].rank()
        rows.append(g)
    return pd.concat(rows)[["feature", "group", "model", "rel_MASE", "rank"]]


def group_composition(groups: pd.DataFrame) -> pd.DataFrame:
    """Share of each dataset inside every group, so a group that is really 'one dataset' is visible."""
    rows = []
    for f in FEATURES:
        share = pd.crosstab(groups[f], groups["dataset"], normalize="index")
        rows.append(share.rename(index=lambda g: f"{f} {g}"))
    return pd.concat(rows)


def plot_group_ranks(by_group: pd.DataFrame, model_order: list[str], path: Path) -> None:
    """One panel per characteristic: models x (low, medium, high); colour = relative MASE, number = rank."""
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(2.3 * len(FEATURES) + 1.5, 4.4), sharey=True)
    norm = matplotlib.colors.TwoSlopeNorm(vmin=0.5, vcenter=1.0, vmax=1.5)
    cmap = DIVERGING.reversed()  # blue = better than SeasonalNaive, red = worse
    for ax, f in zip(axes, FEATURES):
        d = by_group[by_group["feature"] == f]
        rel = d.pivot(index="model", columns="group", values="rel_MASE").reindex(model_order)
        rank = d.pivot(index="model", columns="group", values="rank").reindex(model_order)
        im = ax.imshow(rel.to_numpy(dtype=float), cmap=cmap, norm=norm, aspect="auto")
        for i in range(rel.shape[0]):
            for j in range(rel.shape[1]):
                v = rel.iat[i, j]
                ax.text(j, i, f"{rank.iat[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v - 1) > 0.3 else "#2b2a27")
        ax.set_xticks(range(rel.shape[1]), rel.columns)
        ax.set_yticks(range(len(model_order)), model_order)
        ax.set_title(f, fontsize=10.5)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="relative MASE (vs SeasonalNaive); number = rank")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_correlations(matrices: dict[str, pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.6 * len(matrices), 4.2), squeeze=False, sharey=True)
    for ax, (title, m) in zip(axes[0], matrices.items()):
        im = ax.imshow(m.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(m)), m.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(m)), m.index)
        for i in range(len(m)):
            for j in range(len(m)):
                v = m.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.6 else "#2b2a27")  # light text on the dark ends of the scale
        ax.set_title(title, fontsize=10.5)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Spearman rank correlation")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    run_dir = p.parse_args().run_dir
    out = run_dir / "transfer"
    out.mkdir(exist_ok=True)

    table = leaderboard(run_dir)
    lines = ["# Benchmark transferability", "",
             f"Run: {run_dir.name}. Models ranked per dataset (1 = best); rank correlation compares every dataset "
             "pair: 1 = identical order, 0 = unrelated, -1 = reversed.",
             f"Each correlation rests on {table['model'].nunique()} ranked models, so small differences "
             "between pairs are not meaningful.", ""]
    heatmaps = {}
    for metric, label in METRICS.items():
        ranks = rankings(table, metric)
        ranks.to_csv(out / f"ranks_{metric}.csv")
        lines += [f"## Ranks by {metric} ({label})", "", markdown(ranks, "{:.0f}"), ""]
        for method in CORRELATIONS:
            corr = rank_correlation(ranks, method)
            corr.to_csv(out / f"{method}_{metric}.csv")
            lines += [f"### {method.capitalize()} correlation, {metric}", "", markdown(corr), ""]
            if method == "spearman":
                heatmaps[f"{label} ({metric})"] = corr
    plot_correlations(heatmaps, out / "rank_correlation.png")
    lines += ["![rank correlation](rank_correlation.png)", ""]

    # Part B: computed once, then reused (loading M5 and fitting thousands of STLs takes a few minutes)
    feat_path = out / "features.parquet"
    if feat_path.exists():
        features = pd.read_parquet(feat_path)
    else:
        config = json.loads((run_dir / "meta.json").read_text())["config"]
        features = series_features(config["datasets"], config["n_windows"])
        features.to_parquet(feat_path)
    summary = features.groupby("dataset")[FEATURES].median()
    lines += ["## Series characteristics (median per dataset)", "",
              "Computed per series and test window on the training data only. seasonality / trend: strength 0-1 "
              "(STL); intermittency: share of zeros; length: training observations; noise: std(remainder) / std(y).",
              "", markdown(summary), ""]

    # Part C: rank the models inside each low / medium / high group and compare with the overall ranking
    scores = pd.read_parquet(run_dir / "scores.parquet")
    groups = feature_groups(features)
    by_group = where_rankings_change(scores, groups)
    by_group.to_csv(out / "ranks_by_feature_group.csv", index=False)
    overall_rank = where_rankings_change(scores, groups.assign(**{f: "all" for f in FEATURES}))
    overall_rank = overall_rank[overall_rank["feature"] == FEATURES[0]].set_index("model")["rank"]
    model_order = overall_rank.sort_values().index.tolist()

    agreement = []
    for (f, g), d in by_group.groupby(["feature", "group"], observed=True, sort=False):
        r = d.set_index("model")["rank"].reindex(model_order)
        agreement.append({"group": f"{f} {g}", "spearman_vs_overall": round(spearmanr(r, overall_rank[model_order]).statistic, 2),
                          "best_model": r.idxmin()})
    agreement = pd.DataFrame(agreement).set_index("group")
    agreement.to_csv(out / "group_agreement.csv")

    rank_table = by_group.assign(column=by_group["feature"] + " " + by_group["group"].astype(str))
    rank_table = rank_table.pivot(index="model", columns="column", values="rank")
    rank_table = rank_table.reindex(index=model_order, columns=agreement.index)  # CV order: seasonality, trend, ...
    plot_group_ranks(by_group, model_order, out / "ranks_by_feature_group.png")
    lines += ["## Where rankings change", "",
              "Series grouped low / medium / high on each characteristic (tertiles pooled over all datasets; "
              "intermittency: no zeros / under 50% / 50%+ zeros). Models ranked by relative MASE inside each group.",
              "", "### Agreement of each group's ranking with the overall ranking (Spearman)", "",
              markdown(agreement, "{}"), "",
              "### Rank of every model in every group (1 = best)", "", markdown(rank_table, "{:.0f}"), "",
              "### Which datasets make up each group (share of series)", "",
              "A group made mostly of one dataset cannot separate the characteristic from the dataset.", "",
              markdown(group_composition(groups)), "",
              "![ranks by feature group](ranks_by_feature_group.png)", ""]

    (out / "transfer.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
