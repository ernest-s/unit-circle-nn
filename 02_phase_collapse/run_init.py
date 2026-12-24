"""Run the initialization study (Experiment 1 in NOTES.md) and save CSVs in results/.

init_layers.csv: medians over 50 networks for every layer. init_runs.csv: one row per network.
"""

import time
from pathlib import Path

import pandas as pd
import torch

from deep_s1_lib import CRITICAL, DEFAULT, images, propagate

RESULTS = Path(__file__).with_name("results")
WIDTHS = [64, 128, 256, 512]
SIGMAS = [0.8, 1.1, CRITICAL, 1.8, 2.5]
N, CHUNK, SEED = 50, 10, 10_000  # the pilot used seeds 900 to 919
MATCHED = {"s1": 94, "cos": 128}


def settings():
    """(experiment, model, width, depth, sigma, normalization)"""
    for m in ("s1", "cos"):
        for h in WIDTHS:
            for s in SIGMAS:
                yield "sweep", m, h, 32, s, "none"
            yield "equal_width", m, h, 20, CRITICAL, "none"
        yield "matched", m, MATCHED[m], 20, CRITICAL, "none"
        yield "matched", m, MATCHED[m], 20, DEFAULT, "none"
        for norm in ("ln_before_bias", "ln_after_bias", "center"):
            yield "matched", m, MATCHED[m], 20, CRITICAL, norm


def main():
    RESULTS.mkdir(exist_ok=True)
    x, t0, layers, runs = images(64), time.time(), [], []
    for i, (exp, m, h, depth, sigma, norm) in enumerate(settings()):
        parts = [propagate(m, x, h, depth, sigma, CHUNK, SEED + 100 * i + j, norm) for j in range(N // CHUNK)]
        o = {k: torch.cat([p[k] for p in parts], -1) for k in parts[0]}
        assert all(v.isfinite().all() for v in o.values()), (exp, m, h, sigma, norm)
        key = dict(experiment=exp, model=m, width=h, depth=depth, sigma=round(sigma, 4), norm=norm)
        for layer in range(depth):
            layers.append(dict(**key, layer=layer + 1, **{k: o[k][layer].median().item() for k in ("c", "c_phase", "map", "r")}))
        mae = (o["c"] - o["map"]).abs().mean(0)
        runs += [dict(**key, network=n, mae=mae[n].item(), ratio=o["ratio"][n].item()) for n in range(N)]
    pd.DataFrame(layers).to_csv(RESULTS / "init_layers.csv", index=False, float_format="%.6g")
    pd.DataFrame(runs).to_csv(RESULTS / "init_runs.csv", index=False, float_format="%.6g")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
