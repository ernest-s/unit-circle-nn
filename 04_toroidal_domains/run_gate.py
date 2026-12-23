"""Tune and evaluate gate models, saving CSVs in results/. Finished models are skipped.

Usage: python run_gate.py arm|flow|followup
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

from toroidal_lib import GATE_KINDS, TASK_DIM, matched_widths, subset_sums, train_batch, tune

RESULTS = Path(__file__).with_name("results")
LONG_STEPS = 9000
H1_BASELINES = ["gelu_circ", "gelu_res", "quad_circ", "cos_rand"]


def run_model(name, kind):
    """name is 'arm', 'flow', or 'followup' (Task 1 with all subset sums as inputs)."""
    files = {q: RESULTS / f"{name}_{kind}_{q}" for q in ("tune.csv", "eval.csv", "long.csv", "curves.csv", "best.json")}
    if all(f.exists() for f in files.values()):
        return
    RESULTS.mkdir(exist_ok=True)
    t = time.time()
    task = "flow" if name == "flow" else "arm"
    lift = subset_sums() if name == "followup" else None
    seeds = range(5, 10) if name == "followup" else range(5)
    k = TASK_DIM[task] if lift is None else len(lift)
    width = matched_widths(2, k, TASK_DIM[task])[kind]
    tuning, best = tune(kind, task, width, lift=lift, eval_every=3000)
    cfg = [dict(seed=s, lr=best["lr"], wd=best["wd"], init=best["init"]) for s in seeds]
    gate, curves, _ = train_batch(kind, task, cfg, width, lift=lift)
    long, _, _ = train_batch(kind, task, cfg, width, lift=lift, steps=LONG_STEPS, eval_every=LONG_STEPS)
    for q, df in [("tune.csv", tuning), ("eval.csv", gate), ("long.csv", long), ("curves.csv", curves)]:
        df.to_csv(files[q], index=False, float_format="%.6g")
    files["best.json"].write_text(json.dumps(best, default=float, indent=1))
    print(f"{name}/{kind}: {time.time() - t:.0f}s, {best['settings']} settings", flush=True)


def load(name, what):
    return pd.concat([pd.read_csv(RESULTS / f"{name}_{k}_{what}.csv") for k in GATE_KINDS], ignore_index=True)


def compare(df, model, baselines):
    """'Better' as defined in NOTES.md: median error at least 15% lower and at least 4/5 paired wins."""
    e = df.pivot(index="seed", columns="kind", values="test_err")
    rows = []
    for b in baselines:
        ratio, wins = e[model].median() / e[b].median(), int((e[model] < e[b]).sum())
        rows.append({"model": model, "vs": b, "model err": e[model].median(), "baseline err": e[b].median(),
                     "change %": 100 * (ratio - 1), "wins": f"{wins}/{len(e)}", "better": ratio <= 0.85 and wins >= 4})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for kind in GATE_KINDS:
        run_model(sys.argv[1], kind)
