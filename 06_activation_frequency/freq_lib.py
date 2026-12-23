"""Targets, models and batched training for Study 06, Experiment 1 (see NOTES.md).

The training and tuning engine follows 04_toroidal_domains/toroidal_lib.py: many independent
runs are trained at once, each with its own target, data, initialisation and hyperparameters.
"""

import itertools
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
KINDS = ["quad_plain", "quad_ln", "cos_rand", "gelu_circ", "relu_circ", "hat_circ"]
GATE_KINDS = KINDS[:4]
DIM, N_TERMS = 4, 8
TWO_PI = 2 * math.pi


# ---------------------------------------------------------------- targets
def frequencies(order, dim=DIM):
    """All integer vectors with L1 norm `order`, keeping one of each +/- pair."""
    return [m for m in itertools.product(range(-order, order + 1), repeat=dim)
            if sum(map(abs, m)) == order and next(v for v in m if v) > 0]


def make_target(order, seed):
    """Random unit-variance target of exact harmonic order. Returns (frequencies, phases)."""
    pool = frequencies(order)
    if len(pool) < N_TERMS:
        raise ValueError(f"order {order} has only {len(pool)} distinct frequencies")
    g = torch.Generator().manual_seed(1_000_000 * order + seed)
    pick = torch.randperm(len(pool), generator=g)[:N_TERMS]
    m = torch.tensor([pool[i] for i in pick], dtype=torch.float64)
    return m, torch.rand(N_TERMS, generator=g, dtype=torch.float64) * TWO_PI


def evaluate(target, theta):
    m, phase = target
    return math.sqrt(2 / N_TERMS) * torch.cos(theta @ m.T + phase).sum(-1)


def sample(order, seed, n_train, n_test):
    g = torch.Generator().manual_seed(1_000_000 * order + 500_000 + seed)
    x = (torch.rand(n_train + n_test, DIM, generator=g, dtype=torch.float64) - 0.5) * TWO_PI
    y = evaluate(make_target(order, seed), x)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:]


# ---------------------------------------------------------------- models
def shapes(kind, h, depth):
    s, feats = {}, 2 * DIM
    for i in range(depth):
        s[f"W{i}"], s[f"b{i}"] = (feats, h), (1, h)
        if kind == "quad_ln":
            s[f"ln_a{i}"], s[f"ln_b{i}"] = (1, h), (1, h)
        feats = h
    s["R"], s["c"] = (feats, 1), (1, 1)
    return s


def n_params(kind, h, depth):
    return sum(a * b for a, b in shapes(kind, h, depth).values())


def matched_widths(depth, ref=140):
    target = n_params("gelu_circ", ref, depth)
    return {k: min(range(8, 2 * ref), key=lambda h: abs(n_params(k, h, depth) - target)) for k in KINDS}


def init_params(kind, h, depth, seed, scale):
    """Torch-default uniform init. `scale` multiplies hidden weights and biases, not random phases."""
    g = torch.Generator().manual_seed(50_000 + seed)
    unif = lambda shape, bound: (torch.rand(*shape, generator=g) * 2 - 1) * bound
    sh, p = shapes(kind, h, depth), {}
    for name, shape in sh.items():
        if name[0] == "W":
            p[name] = unif(shape, scale / math.sqrt(shape[0]))
        elif name[0] == "b":
            p[name] = (torch.rand(*shape, generator=g) * TWO_PI if kind == "cos_rand"
                       else unif(shape, scale / math.sqrt(sh["W" + name[1:]][0])))
        elif name.startswith("ln_a"):
            p[name] = torch.ones(shape)
        elif name.startswith("ln_b"):
            p[name] = torch.zeros(shape)
        else:
            p[name] = unif(shape, 1 / math.sqrt(sh["R"][0]))
    return p


def forward(kind, p, theta, depth):
    """theta: (runs, batch, 4). Returns (runs, batch)."""
    z = torch.cat([torch.cos(theta), torch.sin(theta)], -1)
    for i in range(depth):
        a = torch.baddbmm(p[f"b{i}"], z, p[f"W{i}"])
        if kind == "quad_plain":
            z = a.square()
        elif kind == "quad_ln":
            z = (F.layer_norm(a, a.shape[-1:]) * p[f"ln_a{i}"] + p[f"ln_b{i}"]).square()
        elif kind == "cos_rand":
            z = torch.cos(a)
        elif kind == "gelu_circ":
            z = F.gelu(a)
        elif kind == "relu_circ":
            z = F.relu(a)
        elif kind == "hat_circ":
            z = F.relu(1 - (a - 1).abs())
        else:
            raise ValueError(kind)
    return torch.baddbmm(p["c"], z, p["R"])[..., 0]


# ---------------------------------------------------------------- training
def train_batch(kind, order, configs, width, depth=2, n_train=2000, n_test=8192, steps=3000,
                eval_every=500, device=DEVICE):
    """Full-batch AdamW, cosine decay, MSE loss. Errors are nRMSE (predicting the mean scores 1)."""
    data = {s: sample(order, s, n_train, n_test) for s in {c["seed"] for c in configs}}
    x, y, xt, yt = (torch.stack([data[c["seed"]][i] for c in configs]).float().to(device) for i in range(4))
    init = [init_params(kind, width, depth, c["seed"], c["init"]) for c in configs]
    p = {q: torch.stack([i[q] for i in init]).float().to(device).requires_grad_() for q in init[0]}
    m1 = {q: torch.zeros_like(v) for q, v in p.items()}
    m2 = {q: torch.zeros_like(v) for q, v in p.items()}
    col = lambda q: torch.tensor([c[q] for c in configs], device=device, dtype=torch.float32).view(-1, 1, 1)
    lr0, wd = col("lr"), col("wd")
    nrmse = lambda a, b: ((forward(kind, p, a, depth) - b).square().mean(1)
                          / b.var(1, unbiased=False)).sqrt().cpu().numpy()
    curves = []
    for step in range(1, steps + 1):
        loss = (forward(kind, p, x, depth) - y).square().mean(1).sum()  # runs stay independent
        grads = torch.autograd.grad(loss, list(p.values()))
        lr = lr0 * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps))
        with torch.no_grad():
            c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            for (q, v), g in zip(p.items(), grads):
                m1[q].mul_(0.9).add_(g, alpha=0.1)
                m2[q].mul_(0.999).addcmul_(g, g, value=0.001)
                if q[0] in "WR":
                    v.mul_(1 - lr * wd)
                v.sub_(lr * (m1[q] / c1) / ((m2[q] / c2).sqrt() + 1e-8))
            if step % eval_every == 0 or step == steps:
                tr, te = nrmse(x, y), nrmse(xt, yt)
                curves += [(c["seed"], step, a, b) for c, a, b in zip(configs, tr, te)]
    clean = lambda v: float(v) if np.isfinite(v) else math.inf  # diverged runs count as infinite error
    rows = [dict(kind=kind, order=order, depth=depth, n_train=n_train, width=width,
                 params=n_params(kind, width, depth), **c, train_err=clean(tr[r]), test_err=clean(te[r]))
            for r, c in enumerate(configs)]
    curves = pd.DataFrame(curves, columns=["seed", "step", "train_err", "test_err"])
    return pd.DataFrame(rows), curves.assign(kind=kind, order=order)


# ---------------------------------------------------------------- tuning
# Lattice points are exponents: lr = 1e-3 * sqrt(10)^i, wd = 0.1 * 10^j, init = 2^l.
WD_FLOOR = -2  # wd = 1e-3 is effectively zero here, so it is a natural boundary


def lattice_config(pt):
    i, j, l = pt
    return dict(lr=1e-3 * 10 ** (i / 2), wd=0.1 * 10.0 ** j, init=2.0 ** l)


def tune(kind, order, width, seeds=(100, 101), max_rounds=10, max_batch=60, **kw):
    """3x3x3 grid, then untested neighbours of the best setting until it is surrounded."""
    tested, frames = {}, []
    todo = list(itertools.product([0, 1, 2], [-1, 0, 1], [-1, 0, 1]))
    for rnd in range(max_rounds):
        cfg = [dict(seed=s, **lattice_config(q)) for q in todo for s in seeds]
        parts = [train_batch(kind, order, cfg[a:a + max_batch], width, **kw)[0] for a in range(0, len(cfg), max_batch)]
        df = pd.concat(parts, ignore_index=True).assign(round=rnd)
        frames.append(df)
        scores = df.test_err.to_numpy().reshape(len(todo), len(seeds)).mean(1)
        tested.update(zip(todo, scores))
        best = min(tested, key=tested.get)
        around = [tuple(b + d for b, d in zip(best, step)) for step in itertools.product([-1, 0, 1], repeat=3)]
        todo = [q for q in around if q not in tested and q[1] >= WD_FLOOR]
        if not todo:
            break
    return (pd.concat(frames, ignore_index=True),
            dict(**lattice_config(best), tune_err=tested[best], settings=len(tested), interior=not todo))
