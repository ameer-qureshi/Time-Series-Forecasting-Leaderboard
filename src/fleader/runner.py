
"""Run models x datasets x test windows, time every forecast, and save scores plus run metadata.

    python -m fleader.runner --config configs/main.yaml [--datasets tourism] [--models SeasonalNaive] [--tag smoke]
    python -m fleader.runner --resume results/<run folder>     # continue after an interruption
"""

import argparse
import gc
import json
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import psutil
import yaml

from fleader.data.registry import DATASETS, load_dataset
from fleader.hardware import get_hardware_info
from fleader.metrics import evaluate
from fleader.models import build_model
from fleader.models.base import clip_at_zero
from fleader.models.foundation import CHECKPOINTS
from fleader.protocol import rolling_origin


class PeakMemory:
    """Highest resident memory of this process plus its child processes (statsforecast uses workers)."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak_mb = 0.0

    def _sample(self):
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                rss = me.memory_info().rss + sum(c.memory_info().rss for c in me.children(recursive=True))
                self.peak_mb = max(self.peak_mb, rss / 2**20)
            except psutil.Error:
                pass  # a worker exited between listing and reading it
            self._stop.wait(self.interval)

    def __enter__(self):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def model_size_mb(name: str) -> float | None:
    """Size of pretrained weights on disk; None for models fitted from scratch."""
    if name not in CHECKPOINTS:
        return None
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(CHECKPOINTS[name], local_files_only=True))
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 2**20


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}


def make_logger(path: Path):
    """Print a line and append it to the run's log file, so a run can be followed live or read afterwards."""
    def log(msg: str) -> None:
        print(msg, flush=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def snapshot_code(config: dict, dest: Path) -> None:
    """Exact code and settings of this session, so results stay traceable even without a git commit."""
    shutil.copytree(Path(__file__).parent, dest / "fleader", ignore=shutil.ignore_patterns("__pycache__"))
    (dest / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def run(config: dict, run_dir: Path, resume: bool = False) -> Path:
    """Run every model not finished yet. Each model's results are saved as soon as it finishes (in parts/),
    so an interrupted run loses at most the model in progress and can continue with resume=True."""
    parts = run_dir / "parts"
    parts.mkdir(parents=True, exist_ok=resume)
    log = make_logger(run_dir / "run.log")
    now = datetime.now()
    snapshot_code(config, run_dir / ("code_snapshot" if not resume else f"code_snapshot_resumed_{now:%Y%m%d-%H%M%S}"))

    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if resume else {"config": config, "sessions": []}
    # every start or resume is a session with its own hardware state, so mixed conditions stay visible
    meta["sessions"].append({"started": now.isoformat(timespec="seconds"), "hardware_at_start": get_hardware_info(),
                             "git": git_state()})
    meta_path.write_text(json.dumps(meta, indent=2))

    done = {p.name.removesuffix(".model.json") for p in parts.glob("*.model.json")}
    todo = [m for m in config["models"] if m not in done]
    overrides = config.get("n_jobs_override", {})
    log(f"{'resume' if resume else 'run'} {run_dir.name}: {len(todo)} of {len(config['models'])} models to do "
        f"x {len(config['datasets'])} datasets x {config['n_windows']} windows, n_jobs={config['n_jobs']}"
        + (f" except {', '.join(f'{m}={n}' for m, n in overrides.items())}" if overrides else "")
        + (f" (already done: {', '.join(sorted(done))})" if done else ""))

    data = {name: load_dataset(name, n_windows=config["n_windows"]) for name in config["datasets"]}

    for model_name in todo:
        scores, runs = [], []
        n_jobs = overrides.get(model_name, config["n_jobs"])
        model = build_model(model_name, n_jobs)
        t0 = time.perf_counter()
        model.load()
        model_row = {"model": model_name, "family": model.family, "uncertainty": model.uncertainty, "n_jobs": n_jobs,
                     "load_seconds": time.perf_counter() - t0, "size_on_disk_mb": model_size_mb(model_name),
                     "session": len(meta["sessions"])}

        for ds_name, df in data.items():
            spec = DATASETS[ds_name]
            for w in rolling_origin(df, spec.horizon, config["n_windows"]):
                with PeakMemory() as mem:
                    t0 = time.perf_counter()
                    fc = model.forecast(w.train, spec.horizon, spec.freq, spec.season_length)  # fit + predict
                    seconds = time.perf_counter() - t0
                if spec.non_negative:
                    fc = clip_at_zero(fc)
                s = evaluate(w.train, w.test, fc, spec.season_length)
                s[["dataset", "model", "family", "window"]] = ds_name, model_name, model.family, w.index
                scores.append(s)
                runs.append({"dataset": ds_name, "model": model_name, "family": model.family, "window": w.index,
                             "n_series": len(s), "seconds": seconds, "peak_ram_mb": mem.peak_mb})
                log(f"{datetime.now():%H:%M:%S}  {model_name:18} {ds_name:11} w{w.index}  n_jobs={n_jobs}  {seconds:7.1f}s  "
                    f"{mem.peak_mb:6.0f} MB  MASE={s['mase'].mean():.3f}")
        # save this model's results now; the .model.json file is written last and marks the model as done
        pd.concat(scores).to_parquet(parts / f"{model_name}.scores.parquet")
        pd.DataFrame(runs).to_parquet(parts / f"{model_name}.runs.parquet")
        (parts / f"{model_name}.model.json").write_text(json.dumps(model_row, indent=2))
        log(f"{datetime.now():%H:%M:%S}  saved {model_name}")
        del model
        gc.collect()

    # combine all models into the final tables
    order = config["models"]
    tables = {
        "scores": pd.concat(pd.read_parquet(parts / f"{m}.scores.parquet") for m in order),
        "runs": pd.concat(pd.read_parquet(parts / f"{m}.runs.parquet") for m in order),
        "models": pd.DataFrame([json.loads((parts / f"{m}.model.json").read_text()) for m in order]),
    }
    for name, table in tables.items():
        table.to_parquet(run_dir / f"{name}.parquet")       # exact types, for the report code
        table.to_csv(run_dir / f"{name}.csv", index=False)  # readable in VS Code or Excel
    meta["sessions"][-1]["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["sessions"][-1]["hardware_at_end"] = get_hardware_info()
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"finished; results in {run_dir}")
    return run_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/main.yaml")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--models", nargs="*")
    p.add_argument("--tag")
    p.add_argument("--out", default="results")
    p.add_argument("--resume", type=Path, help="continue an interrupted run folder with its original settings")
    args = p.parse_args()

    if args.resume:
        config = yaml.safe_load((args.resume / "code_snapshot" / "config.yaml").read_text())
        print("results saved to", run(config, args.resume, resume=True))
        return

    config = yaml.safe_load(Path(args.config).read_text())
    config["datasets"] = args.datasets or config["datasets"]
    config["models"] = args.models or config["models"]
    config["tag"] = args.tag
    run_dir = Path(args.out) / (datetime.now().strftime("%Y%m%d-%H%M%S") + (f"_{args.tag}" if args.tag else ""))
    print("results saved to", run(config, run_dir))


if __name__ == "__main__":
    main()
