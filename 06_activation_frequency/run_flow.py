"""Tune and evaluate Experiment 2 models, saving CSVs in results/. Finished work is skipped.

Usage: python run_flow.py KIND [KIND ...]
"""

import json
import sys
import time

import numpy as np
import pandas as pd

from flow_lib import GAP04, KINDS, TIMES, engine_name, train_batch, tune
from run_gate import RESULTS

TIE_DEG = 0.05


def run_model(kind, t_end):
    if t_end == 1.0 and kind != "quad_plain":
        return  # already run in Gap 04
    files = {q: RESULTS / f"T{t_end}_{kind}_{q}" for q in ("tune.csv", "eval.csv", "curves.csv", "best.json")}
    if all(f.exists() for f in files.values()):
        return
    t = time.time()
    tuning, best = tune(kind, t_end, eval_every=3000)
    cfg = [dict(seed=s, lr=best["lr"], wd=best["wd"], init=best["init"]) for s in range(5)]
    rows, curves = train_batch(kind, t_end, cfg)
    for q, df in [("tune.csv", tuning), ("eval.csv", rows), ("curves.csv", curves)]:
        df.to_csv(files[q], index=False, float_format="%.6g")
    files["best.json"].write_text(json.dumps(best, default=float, indent=1))
    print(f"T={t_end} {kind}: {time.time() - t:.0f}s, {best['settings']} settings", flush=True)


def source(kind, t_end, what):
    if t_end == 1.0 and kind != "quad_plain":
        return GAP04 / "results" / f"flow_{engine_name(kind)}_{what}"
    return RESULTS / f"T{t_end}_{kind}_{what}"


def load(what="eval"):
    return pd.concat([pd.read_csv(source(k, t, what + ".csv")).assign(kind=k, T=t)
                      for t in TIMES for k in KINDS], ignore_index=True)


def compare(df, t_end, a, b):
    """Is model a 'better' than b, as defined in NOTES.md section 5?"""
    e = df[df["T"] == t_end].pivot(index="seed", columns="kind", values="test_err").fillna(np.inf)
    ma, mb, wins = e[a].median(), e[b].median(), int((e[a] < e[b]).sum())
    tie = ma < TIE_DEG and mb < TIE_DEG
    return {"T": t_end, "model": a, "vs": b, "model err": ma, "baseline err": mb,
            "wins": f"{wins}/{len(e)}", "better": bool(ma <= 0.85 * mb and wins >= 4 and not tie)}


if __name__ == "__main__":
    for t_end in TIMES:
        for kind in sys.argv[1:] or KINDS:
            run_model(kind, t_end)
