"""Tune and evaluate Experiment 1 models, saving CSVs in results/. Finished work is skipped.

Usage: python run_gate.py KIND [KIND ...]
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

from freq_lib import GATE_KINDS, matched_widths, train_batch, tune

RESULTS = Path(__file__).with_name("results")
ORDERS = [2, 4, 5, 6]
TIE = 0.001  # nRMSE below which float32 precision may limit the result


def run_model(kind, order):
    files = {q: RESULTS / f"M{order}_{kind}_{q}" for q in ("tune.csv", "eval.csv", "curves.csv", "best.json")}
    if all(f.exists() for f in files.values()):
        return
    RESULTS.mkdir(exist_ok=True)
    t = time.time()
    width = matched_widths(2)[kind]
    tuning, best = tune(kind, order, width, eval_every=3000)
    cfg = [dict(seed=s, lr=best["lr"], wd=best["wd"], init=best["init"]) for s in range(5)]
    rows, curves = train_batch(kind, order, cfg, width)
    for q, df in [("tune.csv", tuning), ("eval.csv", rows), ("curves.csv", curves)]:
        df.to_csv(files[q], index=False, float_format="%.6g")
    files["best.json"].write_text(json.dumps(best, default=float, indent=1))
    print(f"M={order} {kind}: {time.time() - t:.0f}s, {best['settings']} settings", flush=True)


def load(what="eval", kinds=GATE_KINDS):
    return pd.concat([pd.read_csv(RESULTS / f"M{m}_{k}_{what}.csv") for m in ORDERS for k in kinds], ignore_index=True)


def compare(df, order, a, b):
    """Is model a 'better' than b, as defined in NOTES.md section 5?"""
    e = df[df.order == order].pivot(index="seed", columns="kind", values="test_err")
    ma, mb, wins = e[a].median(), e[b].median(), int((e[a] < e[b]).sum())
    tie = ma < TIE and mb < TIE
    return {"order": order, "model": a, "vs": b, "model err": ma, "baseline err": mb,
            "wins": f"{wins}/{len(e)}", "better": bool(ma <= 0.85 * mb and wins >= 4 and not tie)}


if __name__ == "__main__":
    for order in ORDERS:
        for kind in sys.argv[1:] or GATE_KINDS:
            run_model(kind, order)
