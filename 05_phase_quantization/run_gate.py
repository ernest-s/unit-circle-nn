"""Tune and evaluate Task A models, saving CSVs in results/. Finished work is skipped.

Usage: python run_gate.py JOB [JOB ...], where a job is fp32:BASE or qat:MODEL.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

from quant_lib import (BASES, MODELS, accuracy, activation_stats, matched_width, n_params, ptq, train_batch, tune)

RESULTS = Path(__file__).with_name("results")
JOBS = [f"fp32:{b}" for b in BASES] + [f"qat:{m}" for m in MODELS]
SEEDS = range(5)
MARGIN = 0.5  # percentage points
# activation -> post-training variants: name -> (quantizer, calibration)
PTQ = {"s1": {"s1_phase": ("p", None)}, "cos": {"cos_fixed": ("f", None)},
       "relu": {"relu_mse": ("u", "mse"), "relu_minmax": ("u", "minmax")},
       "gelu": {"gelu_mse": ("a", "mse"), "gelu_minmax": ("a", "minmax")},
       "tanh": {"tanh_mse": ("s", "mse"), "tanh_minmax": ("s", "minmax"), "tanh_fixed": ("f", None)}}
BASELINES = {"ptq": ["relu_mse", "gelu_mse", "tanh_mse", "tanh_fixed", "cos_fixed"],
             "qat": ["relu_lsq", "gelu_lsq", "tanh_lsq", "tanh_fixed", "cos_fixed"]}


def run_job(job):
    regime, name = job.split(":")
    stem = f"{regime}_{name}"
    done = RESULTS / f"{stem}_best.json"  # written last
    if done.exists():
        return
    RESULTS.mkdir(exist_ok=True)
    t = time.time()
    base, q = (name, None) if regime == "fp32" else MODELS[name]
    bits, width = (None if regime == "fp32" else 2), matched_width(base)
    tuning, best = tune(base, width, q, bits)
    cfg = [dict(seed=s, **{k: best[k] for k in ("lr", "wd", "init", "phase")}) for s in SEEDS]
    p = train_batch(base, cfg, width, q, bits)
    info = dict(params=n_params(base, width, q), width=width)
    rows = []

    def add(regime, model, bits, params, q):
        train = accuracy(base, params, "train", q, bits)
        for s, a, b in zip(SEEDS, accuracy(base, params, "test", q, bits), train):
            rows.append(dict(regime=regime, model=model, bits=bits, seed=s, test_acc=a, train_acc=b, **info))

    add(regime, name, bits or 32, p, q)
    if regime == "fp32":
        for model, (pq, method) in PTQ[base].items():
            for b in (4, 3, 2):
                add("ptq", model, b, ptq(base, p, pq, b, method), pq)
        activation_stats(base, p).assign(model=base).to_csv(RESULTS / f"{stem}_stats.csv", index=False, float_format="%.6g")
    tuning.to_csv(RESULTS / f"{stem}_tune.csv", index=False, float_format="%.6g")
    pd.DataFrame(rows).to_csv(RESULTS / f"{stem}_eval.csv", index=False, float_format="%.6g")
    done.write_text(json.dumps(best, default=float, indent=1))
    print(f"{job}: {time.time() - t:.0f}s, {best['settings']} settings, interior {best['interior']}", flush=True)


def load(what="eval"):
    return pd.concat([pd.read_csv(RESULTS / f"{j.replace(':', '_')}_{what}.csv") for j in JOBS], ignore_index=True)


def compare(df, regime, bits, a, b):
    """Is model a 'better' than b, as defined in NOTES.md section 5?"""
    e = df[(df.regime == regime) & (df.bits == bits)].pivot(index="seed", columns="model", values="test_acc")
    ma, mb, wins = e[a].median(), e[b].median(), int((e[a] > e[b]).sum())
    return {"regime": regime, "bits": bits, "model": a, "vs": b, "model acc": ma, "baseline acc": mb,
            "gap": ma - mb, "wins": f"{wins}/{len(e)}", "better": bool(ma - mb >= MARGIN - 1e-9 and wins >= 4)}


def gate(df):
    """Returns ({test: passed}, table of comparisons) for P1 and P2."""
    p1 = [compare(df, "ptq", 3, "s1_phase", b) for b in BASELINES["ptq"]]
    p2 = [compare(df, "qat", 2, "s1_phase", b) for b in BASELINES["qat"]]
    fp = df[df.regime == "fp32"].groupby("model").test_acc.median()
    near = bool(fp.max() - fp["s1"] <= 1.0)
    passed = {"P1": near and all(r["better"] for r in p1), "P1 FP32 condition": near, "P2": all(r["better"] for r in p2)}
    return passed, pd.DataFrame([dict(test="P1", **r) for r in p1] + [dict(test="P2", **r) for r in p2])


if __name__ == "__main__":
    for job in sys.argv[1:] or JOBS:
        run_job(job)
