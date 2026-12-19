"""Turn one run's raw scores into the leaderboard: accuracy, uncertainty and cost side by side.

    python -m fleader.report results/<run folder>

Writes leaderboard.md, leaderboard.csv and accuracy_vs_cost.png into the run folder.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fleader.models.pretraining import seen_in_pretraining  # noqa: E402

BASELINE = "SeasonalNaive"
FAMILY_STYLE = {  # colour + marker, so families stay distinguishable without colour
    "statistical": ("#2a78d6", "o"),
    "ml": ("#eb6834", "s"),
    "foundation": ("#1baf7a", "^"),
}


def relative_to_baseline(scores: pd.DataFrame, metric: str) -> pd.Series:
    """Geometric mean, over series and windows, of model score / SeasonalNaive score on the same series and window.

    Below 1 = better than the baseline. Pairs where either score is undefined (NaN) or zero are skipped,
    because a ratio with 0 cannot enter a geometric mean.
    """
    keys = ["dataset", "window", "unique_id"]
    base = scores.loc[scores["model"] == BASELINE, keys + [metric]].rename(columns={metric: "base"})
    df = scores[keys + ["model", metric]].merge(base, on=keys)
    df = df[(df[metric] > 0) & (df["base"] > 0)]
    return np.exp(np.log(df[metric] / df["base"]).groupby([df["dataset"], df["model"]]).mean())


def leaderboard(run_dir: Path) -> pd.DataFrame:
    scores = pd.read_parquet(run_dir / "scores.parquet")
    runs = pd.read_parquet(run_dir / "runs.parquet")
    models = pd.read_parquet(run_dir / "models.parquet").set_index("model")

    by = scores.groupby(["dataset", "model"])
    table = pd.DataFrame({
        "rel_MASE": relative_to_baseline(scores, "mase"),
        "rel_SQL": relative_to_baseline(scores, "sql"),
        "MASE": by["mase"].mean(),
        "coverage80": by["coverage80"].mean(),
        "seconds": runs.groupby(["dataset", "model"])["seconds"].sum(),   # fit + predict, all windows
        "peak_RAM_MB": runs.groupby(["dataset", "model"])["peak_ram_mb"].max(),
    }).reset_index()
    table["family"] = table["model"].map(models["family"])
    table["rank"] = table.groupby("dataset")["rel_MASE"].rank()
    table["seen_in_pretraining"] = [seen_in_pretraining(m, d) for m, d in zip(table["model"], table["dataset"])]
    return table.sort_values(["dataset", "rank"])


def unseen_datasets(table: pd.DataFrame) -> list[str]:
    """Datasets no pretrained model is documented to have trained on: the fair ground for foundation models."""
    seen = table.loc[table["seen_in_pretraining"] == "yes", "dataset"].unique()
    return sorted(set(table["dataset"]) - set(seen))


def overall(table: pd.DataFrame) -> pd.DataFrame:
    """Across datasets: geometric mean of the relative scores, mean rank, total runtime."""
    g = table.groupby(["model", "family"])
    out = pd.DataFrame({
        "rel_MASE": np.exp(g["rel_MASE"].apply(lambda s: np.log(s).mean())),
        "rel_SQL": np.exp(g["rel_SQL"].apply(lambda s: np.log(s).mean())),
        "mean_rank": g["rank"].mean(),
        "coverage80": g["coverage80"].mean(),
        "seconds": g["seconds"].sum(),
    }).reset_index()
    return out.sort_values("rel_MASE")


def _label_points(ax, d: pd.DataFrame, fontsize: float = 7.5) -> None:
    """Write each model name next to its point, moving a label down when it would overlap one already placed."""
    to_pt = 72 / ax.figure.dpi  # display pixels -> points, the unit of the label offsets
    placed = []  # (x0, x1, y0, y1) of labels already written, in points
    for _, r in d.sort_values("rel_MASE", ascending=False).iterrows():
        px, py = ax.transData.transform((r["seconds"], r["rel_MASE"])) * to_pt
        width, height = 0.55 * fontsize * len(r["model"]), fontsize + 1
        dy = 4
        while any(px + 5 < b[1] and b[0] < px + 5 + width and py + dy < b[3] and b[2] < py + dy + height
                  for b in placed):
            dy -= 2
        placed.append((px + 5, px + 5 + width, py + dy, py + dy + height))
        ax.annotate(r["model"], (r["seconds"], r["rel_MASE"]), xytext=(5, dy), textcoords="offset points",
                    fontsize=fontsize, color="#52514e")


def plot_accuracy_vs_cost(table: pd.DataFrame, path: Path) -> None:
    datasets = sorted(table["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = table[table["dataset"] == ds].sort_values("seconds")
        # models no other model beats on both accuracy and cost
        frontier = d[d["rel_MASE"] <= d["rel_MASE"].cummin()]
        ax.step(frontier["seconds"], frontier["rel_MASE"], where="post", color="#b5b4ae", linewidth=1, zorder=1)
        for _, r in d.iterrows():
            colour, marker = FAMILY_STYLE[r["family"]]
            ax.scatter(r["seconds"], r["rel_MASE"], color=colour, marker=marker, s=60, zorder=2,
                       edgecolor="white", linewidth=1.5)
        ax.axhline(1, color="#8a8984", linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.margins(x=0.08, y=0.08)
        ax.autoscale_view()
        _label_points(ax, d)
        # labels only at powers of ten (1, 10, 100, ...); the in-between ticks stay as unlabelled marks
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(ds, fontsize=11)
        ax.set_xlabel("runtime, fit + predict, 3 windows (s, log)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e6e5e1", linewidth=0.8)
    axes[0][0].set_ylabel(f"relative MASE (vs {BASELINE}, lower = better)")
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=8, label=f)
               for f, (c, m) in FAMILY_STYLE.items()]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    run_dir = p.parse_args().run_dir

    table = leaderboard(run_dir)
    total = overall(table)
    clean = unseen_datasets(table)
    total_clean = overall(table[table["dataset"].isin(clean)])
    table.to_csv(run_dir / "leaderboard.csv", index=False)
    plot_accuracy_vs_cost(table, run_dir / "accuracy_vs_cost.png")

    fmt = {"rel_MASE": "{:.3f}", "rel_SQL": "{:.3f}", "MASE": "{:.3f}", "coverage80": "{:.2f}",
           "seconds": "{:.1f}", "peak_RAM_MB": "{:.0f}", "rank": "{:.0f}", "mean_rank": "{:.1f}"}
    def md(df):
        df = df.copy()
        for col, f in fmt.items():
            if col in df:
                df[col] = df[col].map(f.format)
        rows = [list(df.columns), ["---"] * len(df.columns), *df.astype(str).to_numpy().tolist()]
        return "\n".join("| " + " | ".join(r) + " |" for r in rows)

    lines = [f"# Leaderboard: {run_dir.name}", "",
             f"Relative scores are geometric means of model / {BASELINE} per series and window (below 1 = better).",
             "SQL = scaled quantile loss (uncertainty). coverage80 should be close to 0.80. "
             "Runtime = fit + predict over all test windows.",
             "seen_in_pretraining: whether a foundation model's documented training data includes the dataset "
             "(sources in src/fleader/models/pretraining.py).", "",
             "## Overall (all datasets)", "", md(total), "",
             f"## Overall, datasets not seen in pretraining ({', '.join(clean)})", "", md(total_clean), ""]
    for ds, d in table.groupby("dataset"):
        lines += [f"## {ds}", "", md(d.drop(columns="dataset")), ""]
    lines += ["![accuracy vs cost](accuracy_vs_cost.png)", ""]
    (run_dir / "leaderboard.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:15 + len(total) + len(total_clean)]))
    print(f"\nwritten: {run_dir / 'leaderboard.md'}, leaderboard.csv, accuracy_vs_cost.png")


if __name__ == "__main__":
    main()
