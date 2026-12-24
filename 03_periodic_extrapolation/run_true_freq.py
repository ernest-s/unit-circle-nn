"""True-frequency check (NOTES.md section 9). Finished jobs are skipped.

Usage: python run_true_freq.py JOB [JOB ...], where a job is TASK:MODEL:VERSION and VERSION is
trainable, frozen, or random (the control, with random frequencies and the full Experiment 1 grid).
"""

import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import extrap_lib as L
from run_feasibility import GRID as FULL_GRID
from run_feasibility import RESULTS as BASE
from run_feasibility import choose

RESULTS = BASE / "true_freq"
SEEDS = range(210, 214)
KINDS = ["s1_res", "cos_rand", "lff_relu"]
GRID = [dict(lr=a, init=b, wd=c) for a, b, c in itertools.product([0.001, 0.004], [0.3, 1.0], [0.1, 1.0])]
JOBS = [f"{t}:{k}:{v}" for t in ("1B", "1A") for k in KINDS for v in ("trainable", "frozen")]
LIMIT = 0.5


def least_squares_error(seed):
    """Far-future error on Task 1A of a linear fit on cos and sin at the true frequencies."""
    w, sig, win = L.wave_params("1A", seed)["w"], L.make_signal("1A", seed), L.windows("1A")
    basis = lambda t: np.concatenate([np.cos(np.outer(t, w)), np.sin(np.outer(t, w))], 1)
    coef = np.linalg.lstsq(basis(win["train"]), sig["train"], rcond=None)[0]
    return L.error("1A", torch.tensor(basis(win["far"]) @ coef), torch.tensor(sig["far"])).item()


def run_job(job, steps=4000):
    task, kind, version = job.split(":")
    stem = RESULTS / f"{task}_{kind}_{version}"
    if stem.with_suffix(".json").exists():
        return
    t0 = time.time()
    signals = {s: L.make_signal(task, s) for s in SEEDS}
    freqs = None if version == "random" else {s: L.wave_params(task, s)["w"] for s in SEEDS}
    grid = FULL_GRID if version == "random" else [dict(g, w0=1.0) for g in GRID]  # w0 is overwritten by the true values
    h = L.matched_widths(L.OUT[task])[kind]
    configs = [dict(seed=s, setting=i, **g) for i, g in enumerate(grid) for s in SEEDS]
    p, _ = L.train_batch(task, kind, h, configs, signals, steps, freqs=freqs, frozen=version == "frozen")
    df, pred = pd.DataFrame(configs), {}
    for k, t in L.windows(task).items():
        pred[k] = L.predict(task, kind, p, t)
        target = torch.tensor(np.stack([signals[c["seed"]][k] for c in configs]), dtype=torch.float32)
        df[k] = np.nan_to_num(L.error(task, pred[k], target).numpy(), nan=np.inf, posinf=np.inf)
    if freqs is not None:  # mean distance of first-layer frequencies from their starting values
        start = torch.stack([L.shared_out(freqs[c["seed"]], h, c["seed"]) for c in configs])
        df["moved"] = (p["w"].cpu() - start).abs().mean((1, 2)).numpy()
        df = df.drop(columns="w0")
    df.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.6g")
    rows = np.flatnonzero(df.setting == choose(df))
    np.savez_compressed(stem.with_suffix(".npz"), **{k: v[rows].numpy() for k, v in pred.items()})
    info = dict(configs[rows[0]], width=h, seconds=round(time.time() - t0))
    stem.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(job, info, flush=True)


def summary():
    """Median errors of the chosen setting for every finished job."""
    rows = []
    for f in sorted(RESULTS.glob("*.csv")):
        task, rest = f.stem.split("_", 1)
        kind, version = rest.rsplit("_", 1)
        df = pd.read_csv(f)
        d = df[df.setting == choose(df)]
        rows.append(dict(task=task, model=kind, version=version, **{k: d[k].median() for k in ("train", "interp", "near", "far")},
                         far_min=d.far.min(), far_max=d.far.max(), best_any=df.groupby("setting").far.median().min(),
                         moved=d.moved.median() if "moved" in d else np.nan, below_limit=bool(d.far.median() < LIMIT)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[1:] or JOBS:
        run_job(job)
