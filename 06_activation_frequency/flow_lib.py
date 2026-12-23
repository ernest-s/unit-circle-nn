"""Study 06, Experiment 2: the Gap 04 oscillator flow at several integration times.

Reuses the Gap 04 engine (04_toroidal_domains/toroidal_lib.py) unchanged, adding only a
`quad_plain` model and a variable flow time, so Gap 04 results at T = 1 are directly comparable.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import torch

GAP04 = Path(__file__).resolve().parents[1] / "04_toroidal_domains"
sys.path.append(str(GAP04))  # last, because Gap 04 has its own run_gate.py
import toroidal_lib as T4  # noqa: E402

KINDS = ["quad_plain", "quad_ln", "cos_rand", "gelu_circ"]
TIMES = [0.1, 0.25, 0.5, 1.0, 2.0]
WIDTHS = {**{k: T4.matched_widths(2, 8, 8)[k] for k in ("cos_rand", "gelu_circ")},
          "quad_ln": T4.matched_widths(2, 8, 8)["quad_circ"],
          "quad_plain": T4.matched_widths(2, 8, 8)["gelu_circ"]}  # same shapes as gelu_circ
_forward, _time = T4.forward, {"T": 1.0}


def engine_name(kind):
    return "quad_circ" if kind == "quad_ln" else kind  # its name in Gap 04


def forward(kind, p, angles, depth):
    if kind != "quad_plain":
        return _forward(kind, p, angles, depth)
    z = T4.circ(angles)
    for i in range(depth):
        z = torch.baddbmm(p[f"b{i}"], z, p[f"W{i}"]).square()
    u = torch.baddbmm(p["c"], z, p["R"]).unflatten(-1, (2, -1)).transpose(-1, -2)
    return u / (u.square().sum(-1, keepdim=True) + 1e-8).sqrt()


# The engine looks these up by name, so replacing them here is enough.
T4.forward = forward
T4.targets = lambda task, theta: T4.flow_map(theta, _time["T"])


def train_batch(kind, t_end, configs, **kw):
    _time["T"] = t_end
    rows, curves, _ = T4.train_batch(engine_name(kind), "flow", configs, WIDTHS[kind], **kw)
    return rows.assign(kind=kind, T=t_end), curves.assign(kind=kind, T=t_end)


def tune(kind, t_end, **kw):
    _time["T"] = t_end
    df, best = T4.tune(engine_name(kind), "flow", WIDTHS[kind], max_rounds=10, **kw)
    return df.assign(kind=kind, T=t_end), best


def no_change_error(t_end, seed, n_test=4096):
    """Mean error in degrees of predicting that the angles do not move."""
    _time["T"] = t_end
    x, y = T4.sample("flow", n_test, 10_000 + seed)
    return torch.rad2deg(T4.wrap(y - x).abs()).mean().item()


def basis(theta, order):
    """Real trigonometric basis on the torus with every total harmonic order up to `order`."""
    d = theta.shape[1]
    ms = []
    for k in range(1, order + 1):
        for idx in itertools.combinations_with_replacement(range(d), k):
            used = sorted(set(idx))
            for signs in itertools.product([1, -1], repeat=len(used) - 1):
                m = np.zeros(d)
                for u, s in zip(used, (1, *signs)):
                    m[u] = s * idx.count(u)
                ms.append(m)
    a = theta @ torch.tensor(np.array(ms), dtype=theta.dtype).T
    return torch.cat([torch.ones(len(theta), 1, dtype=theta.dtype), torch.cos(a), torch.sin(a)], 1)


def energy_above(t_end, order, n=16_000, seed=77):
    """Share of the output unit vectors' energy above a total harmonic order (least squares)."""
    x = (torch.rand(n, 8, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) - 0.5) * T4.TWO_PI
    y, b = T4.circ(T4.flow_map(x, t_end)), basis(x, order)
    coef = torch.linalg.solve(b.T @ b, b.T @ y)
    return ((y - b @ coef).square().sum() / (n - b.shape[1]) / 8).item()


def order_fit_error(order, times=tuple(TIMES), n=22_000, n_test=4_000, seed=5):
    """Mean angle error (degrees, unseen data) of a trigonometric polynomial fitted with plentiful data.

    Shows roughly how well any model limited to this order can do. Slightly pessimistic, because n is finite.
    """
    x = (torch.rand(n + n_test, 8, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) - 0.5) * T4.TWO_PI
    b = basis(x, order)
    gram, out = b[:n].T @ b[:n], {}
    for t in times:
        y = T4.flow_map(x, t)
        coef = torch.linalg.solve(gram, b[:n].T @ T4.circ(y[:n]))
        u = (b[n:] @ coef).unflatten(-1, (2, -1)).transpose(-1, -2)
        out[t] = T4.angle_error(torch.nn.functional.normalize(u, dim=-1), y[n:]).mean().item()
    return out
