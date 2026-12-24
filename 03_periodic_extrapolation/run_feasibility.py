"""Feasibility check (Experiment 1 in NOTES.md). Finished jobs are skipped.

Usage: python run_feasibility.py JOB [JOB ...], where a job is TASK:MODEL or TASK:MODEL:small,
or `references` for the classical methods.
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import extrap_lib as L

RESULTS = Path(__file__).with_name("results")
SEEDS = range(200, 204)
GRID = [dict(lr=a, w0=b, init=c, wd=d) for a, b, c, d in itertools.product([0.001, 0.004], [0.5, 1.0, 2.5], [0.3, 1.0], [0.1, 1.0])]
SIZES = {"main": 96, "small": 24}
JOBS = [f"{t}:{k}" for t in L.OUT for k in L.KINDS]
LIMIT = {"1A": 0.5, "1B": 0.5, "2": 45.0}


def choose(df):
    """Setting with the lowest median near-future error. Never looks at the far window."""
    return int(df.groupby("setting").near.median().idxmin())


def run_job(job, steps=4000):
    task, kind, size = (job.split(":") + ["main"])[:3]
    stem = RESULTS / f"{task}_{kind}_{size}"
    if stem.with_suffix(".json").exists():
        return
    t0 = time.time()
    signals = {s: L.make_signal(task, s) for s in SEEDS}
    h = L.matched_widths(L.OUT[task], SIZES[size])[kind]
    configs = [dict(seed=s, setting=i, **g) for i, g in enumerate(GRID) for s in SEEDS]
    p, _ = L.train_batch(task, kind, h, configs, signals, steps)
    df, pred = pd.DataFrame(configs), {}
    for k, t in L.windows(task).items():
        pred[k] = L.predict(task, kind, p, t)
        target = torch.tensor(np.stack([signals[c["seed"]][k] for c in configs]), dtype=torch.float32)
        df[k] = np.nan_to_num(L.error(task, pred[k], target).numpy(), nan=np.inf, posinf=np.inf)
    df.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.6g")
    best = choose(df)
    rows = np.flatnonzero(df.setting == best)
    np.savez_compressed(stem.with_suffix(".npz"), **{k: v[rows].numpy() for k, v in pred.items()})
    info = dict(GRID[best], setting=best, width=h, params=L.n_params(kind, h, L.OUT[task]), seconds=round(time.time() - t0))
    stem.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(job, info, flush=True)


def references():
    rows = [dict(task=t, seed=s, **L.reference_error(t, L.make_signal(t, s))) for t in L.OUT for s in SEEDS]
    pd.DataFrame(rows).to_csv(RESULTS / "references.csv", index=False, float_format="%.6g")


def summary(size="main"):
    """Median errors of the chosen setting for every finished job, and whether the task limit is met."""
    ref = pd.read_csv(RESULTS / "references.csv", dtype={"task": str}).groupby("task").far.median()
    rows = []
    for f in sorted(RESULTS.glob(f"*_{size}.csv")):
        task, kind = f.stem[:-len(size) - 1].split("_", 1)
        df = pd.read_csv(f)
        d = df[df.setting == choose(df)]
        far = d.far.median()
        limit = min(LIMIT[task], ref[task]) if task == "2" else LIMIT[task]
        rows.append(dict(task=task, model=kind, **{k: d[k].median() for k in ("train", "interp", "near", "far")},
                         far_min=d.far.min(), far_max=d.far.max(), best_any=df.groupby("setting").far.median().min(),
                         reference=ref[task], feasible=bool(far < limit)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    for job in sys.argv[1:] or ["references"] + JOBS:
        references() if job == "references" else run_job(job)
