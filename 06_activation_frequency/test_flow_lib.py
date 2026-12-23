"""Checks for Experiment 2. Run: python test_flow_lib.py (about a minute)."""

import json

import pandas as pd
import torch

import flow_lib as L
from run_flow import source

T4 = L.T4


def test_results_stay_in_this_study():
    assert source("cos_rand", 0.5, "eval.csv").parents[1].name == "06_activation_frequency"


def test_flow_time():
    """T changes the targets, and T = 0.5 applied twice equals T = 1."""
    x = torch.rand(50, 8, dtype=torch.float64) * T4.TWO_PI
    one = T4.flow_map(x, 1.0)
    assert torch.allclose(T4.flow_map(T4.flow_map(x, 0.5), 0.5), one, atol=1e-9)
    moves = [L.no_change_error(t, 0) for t in L.TIMES]
    assert moves == sorted(moves), moves
    print("  no-change error (deg):", [round(m, 1) for m in moves])


def test_params_matched():
    n = {k: T4.n_params(L.engine_name(k), h, 2, 8, 8) for k, h in L.WIDTHS.items()}
    assert max(n.values()) / min(n.values()) < 1.01, n
    print("  parameters:", n)


def test_quad_plain_is_degree_4_before_normalising():
    """Before normalisation, quad_plain is fitted exactly by the order-4 basis (2 angles varied)."""
    torch.manual_seed(0)
    p = {k: v.double()[None] for k, v in T4.init_params("quad_plain", 32, 2, 8, 8, 0, 1.0).items()}
    x = torch.rand(1, 8, dtype=torch.float64).repeat(400, 1)
    x[:, :2] = torch.rand(400, 2, dtype=torch.float64) * T4.TWO_PI
    z = T4.circ(x)[None]
    for i in range(2):
        z = torch.baddbmm(p[f"b{i}"], z, p[f"W{i}"]).square()
    u = torch.baddbmm(p["c"], z, p["R"])[0]
    v = L.forward("quad_plain", p, x[None], 2)[0]
    w = u.unflatten(-1, (2, 8)).transpose(-1, -2)
    assert torch.allclose(v, w / (w.square().sum(-1, keepdim=True) + 1e-8).sqrt(), atol=1e-12)  # same epsilon as Gap 04
    for order, exact in [(4, True), (3, False)]:
        b = L.basis(x[:, :2], order)
        r = (u - b @ torch.linalg.lstsq(b, u).solution).abs().max() / u.std(0).max()
        assert (r < 1e-10) == exact, (order, r)


def test_energy():
    assert [L.basis(torch.zeros(1, 8), k).shape[1] for k in (1, 2, 4)] == [17, 145, 3649]
    assert abs(L.energy_above(0.0001, 1, n=2000)) < 1e-6  # no movement: pure order 1
    assert L.order_fit_error(1, [0.0], n=2000, n_test=200)[0.0] < 1e-6
    assert L.order_fit_error(1, [0.5], n=2000, n_test=200)[0.5] > 1


def test_reproduces_gap04():
    """At T = 1 this wrapper gives the saved Gap 04 numbers, so they can be reused."""
    for kind in ("cos_rand", "quad_ln"):
        best = json.loads(source(kind, 1.0, "best.json").read_text())
        old = pd.read_csv(source(kind, 1.0, "eval.csv")).test_err
        new = L.train_batch(kind, 1.0, [dict(seed=s, **{q: best[q] for q in ("lr", "wd", "init")}) for s in range(5)])[0].test_err
        print(f"  {kind}: saved {old.round(3).tolist()} new {new.round(3).tolist()}")
        assert abs(new.median() / old.median() - 1) < 0.03


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
