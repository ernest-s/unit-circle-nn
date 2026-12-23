"""Batched training engine and tasks for Gap 04 (see NOTES.md).

Many independent runs (seeds x hyperparameters) are trained at once: every parameter has a
leading "run" dimension and runs never interact.
"""

import itertools
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
GATE_KINDS = ["gelu_circ", "gelu_res", "quad_circ", "cos_rand", "s1_trig", "s1_res"]
TASK_DIM = {"arm": 4, "flow": 8}
TWO_PI = 2 * math.pi


def wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def circ(x):
    return torch.cat([torch.cos(x), torch.sin(x)], -1)


# ---------------------------------------------------------------- tasks
LINKS = torch.tensor([1.0, 0.5, 0.25, 0.125], dtype=torch.float64)


def arm_targets(theta):
    """Bearing from each joint to the end-effector (Task 1)."""
    alpha = theta.cumsum(-1)
    tail = lambda x: (LINKS * x).flip(-1).cumsum(-1).flip(-1)
    return torch.atan2(tail(torch.sin(alpha)), tail(torch.cos(alpha)))


def flow_system(k=1.0, seed=0):
    """Fixed Kuramoto-Sakaguchi system (Task 2)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(8, 8, generator=g, dtype=torch.float64) * k / math.sqrt(8)
    w.fill_diagonal_(0)
    omega = 0.5 * torch.randn(8, generator=g, dtype=torch.float64)
    gamma = (torch.rand(8, 8, generator=g, dtype=torch.float64) - 0.5) * math.pi
    return w, omega, gamma


SYSTEM = flow_system()
FLOW_T = 1.0


def flow_map(theta, t_end=FLOW_T, dt=0.01):
    """RK4 flow map. Returns unwrapped angles, so displacement = flow_map(x) - x."""
    w, omega, gamma = SYSTEM

    def f(x):
        return omega + (w * torch.sin(x[:, None, :] - x[:, :, None] + gamma)).sum(-1)

    for _ in range(round(t_end / dt)):
        a = f(theta)
        b = f(theta + dt / 2 * a)
        c = f(theta + dt / 2 * b)
        d = f(theta + dt * c)
        theta = theta + dt / 6 * (a + 2 * b + 2 * c + d)
    return theta


def targets(task, theta):
    return arm_targets(theta) if task == "arm" else flow_map(theta)


def trivial_prediction(task, theta):
    return theta.cumsum(-1) if task == "arm" else theta


def sample(task, n, seed):
    """Uniform inputs on the torus with exact targets, both float64 on the CPU."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand(n, TASK_DIM[task], generator=g, dtype=torch.float64) - 0.5) * TWO_PI
    return x, targets(task, x)


def subset_sums(d=4):
    """(15, 4) matrix of all non-empty subset sums, used only by the Task 1 follow-up."""
    return torch.tensor([s for s in itertools.product([0.0, 1.0], repeat=d) if any(s)])


# ---------------------------------------------------------------- models
def shapes(kind, h, depth, k, m):
    """Parameter shapes: k input angles (or sums), m output angles, h hidden units."""
    s = {}
    feats = 2 * k
    if kind == "s1_res":
        feats = 2 * h
    for layer in range(depth):
        s[f"W{layer}"], s[f"b{layer}"] = (feats, h), (1, h)
        if kind == "quad_circ":
            s[f"ln_a{layer}"], s[f"ln_b{layer}"] = (1, h), (1, h)
        if kind == "s1_res" or (kind == "gelu_res" and layer > 0):
            s[f"g{layer}"] = (1, 1)
        feats = 2 * h if kind in ("s1_trig", "s1_res") else h
    s["R"], s["c"] = (feats, 2 * m), (1, 2 * m)
    if kind == "gelu_res":
        s["S"] = (2 * k, 2 * m)
    return s


def n_params(kind, h, depth, k, m):
    return sum(a * b for a, b in shapes(kind, h, depth, k, m).values())


def matched_widths(depth, k, m, kinds=GATE_KINDS, around=128):
    """Widths with closest parameter counts, using the reference width near 128 that matches best."""
    best = None
    for ref in range(around - 16, around + 17):
        target = n_params("gelu_circ", ref, depth, k, m)
        w = {q: min(range(8, 2 * around), key=lambda h: abs(n_params(q, h, depth, k, m) - target)) for q in kinds}
        worst = max(abs(n_params(q, w[q], depth, k, m) / target - 1) for q in kinds)
        if best is None or worst < best[0]:
            best = (worst, w)
    return best[1]


def init_params(kind, h, depth, k, m, seed, scale):
    """Torch-default uniform init. `scale` multiplies hidden weights and biases only."""
    g = torch.Generator().manual_seed(50_000 + seed)
    unif = lambda shape, bound: (torch.rand(*shape, generator=g) * 2 - 1) * bound
    sh = shapes(kind, h, depth, k, m)
    p = {}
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
        elif name[0] == "g":
            p[name] = torch.full(shape, 1 / math.sqrt(depth))
        else:  # readout R, its bias c, and the skip matrix S
            p[name] = unif(shape, 1 / math.sqrt(sh["S" if name == "S" else "R"][0]))
    return p


def hidden_phases(p, angles, depth):
    """s1_res phases: each unit starts as one input angle and moves by a periodic update."""
    h = p["W0"].shape[-1]
    phase = angles[..., torch.arange(h, device=angles.device) % angles.shape[-1]]
    for i in range(depth):
        phase = phase + p[f"g{i}"] * torch.baddbmm(p[f"b{i}"], circ(phase), p[f"W{i}"])
    return phase


def forward(kind, p, angles, depth):
    """angles: (runs, batch, k). Returns unit vectors as (runs, batch, m, 2)."""
    x = circ(angles)
    if kind == "s1_res":
        z = circ(hidden_phases(p, angles, depth))
    else:
        z = x
        for i in range(depth):
            a = torch.baddbmm(p[f"b{i}"], z, p[f"W{i}"])
            if kind == "gelu_circ" or (kind == "gelu_res" and i == 0):
                z = F.gelu(a)
            elif kind == "gelu_res":
                z = z + p[f"g{i}"] * F.gelu(a)
            elif kind == "quad_circ":
                a = F.layer_norm(a, a.shape[-1:])
                z = (a * p[f"ln_a{i}"] + p[f"ln_b{i}"]).square()
            elif kind == "cos_rand":
                z = torch.cos(a)
            elif kind == "s1_trig":
                z = circ(a)
            else:
                raise ValueError(kind)
    u = torch.baddbmm(p["c"], z, p["R"])
    if kind == "gelu_res":
        u = u + torch.bmm(x, p["S"])
    u = u.unflatten(-1, (2, -1)).transpose(-1, -2)
    return u / (u.square().sum(-1, keepdim=True) + 1e-8).sqrt()


def angle_error(v, y):
    """Absolute angular error in degrees (atan2 form: accurate for tiny errors in float32)."""
    c, s = torch.cos(y), torch.sin(y)
    dot, cross = v[..., 0] * c + v[..., 1] * s, v[..., 0] * s - v[..., 1] * c
    return torch.rad2deg(torch.atan2(cross.abs(), dot))


# ---------------------------------------------------------------- training
def train_batch(kind, task, configs, width, depth=2, n_train=1000, n_test=4096, steps=3000,
                lift=None, eval_every=500, device=DEVICE):
    """Full-batch AdamW with cosine decay; the reported error is at the final step.

    configs: dicts with seed, lr, wd, init. Weight decay applies to weight matrices only.
    Training data depends only on (task, seed), so all models see the same data.
    """
    seeds = sorted({c["seed"] for c in configs})
    train = {s: sample(task, n_train, s) for s in seeds}
    test = {s: sample(task, n_test, 10_000 + s) for s in seeds}
    lift = torch.eye(TASK_DIM[task]) if lift is None else lift
    stack = lambda data, i: torch.stack([data[c["seed"]][i] for c in configs]).float().to(device)
    x, y, xt, yt = stack(train, 0), stack(train, 1), stack(test, 0), stack(test, 1)
    lift = lift.float().to(device)
    x, xt = x @ lift.T, xt @ lift.T
    k, m = x.shape[-1], y.shape[-1]
    init = [init_params(kind, width, depth, k, m, c["seed"], c["init"]) for c in configs]
    p = {q: torch.stack([i[q] for i in init]).float().to(device).requires_grad_() for q in init[0]}
    m1 = {q: torch.zeros_like(v) for q, v in p.items()}
    m2 = {q: torch.zeros_like(v) for q, v in p.items()}
    col = lambda q: torch.tensor([c[q] for c in configs], device=device, dtype=torch.float32).view(-1, 1, 1)
    lr0, wd = col("lr"), col("wd")
    tv = torch.stack([torch.cos(y), torch.sin(y)], -1)
    curves = []

    for step in range(1, steps + 1):
        loss = (1 - (forward(kind, p, x, depth) * tv).sum(-1)).mean((1, 2)).sum()
        grads = torch.autograd.grad(loss, list(p.values()))
        lr = lr0 * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps))
        with torch.no_grad():
            c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            for (q, v), g in zip(p.items(), grads):
                m1[q].mul_(0.9).add_(g, alpha=0.1)
                m2[q].mul_(0.999).addcmul_(g, g, value=0.001)
                if q[0] in "WRS":
                    v.mul_(1 - lr * wd)
                v.sub_(lr * (m1[q] / c1) / ((m2[q] / c2).sqrt() + 1e-8))
            if step % eval_every == 0 or step == steps:
                e_tr = angle_error(forward(kind, p, x, depth), y).mean((1, 2)).cpu().numpy()
                err = angle_error(forward(kind, p, xt, depth), yt).cpu().numpy()
                curves += [(r, c["seed"], step, a, b) for r, (c, a, b) in
                           enumerate(zip(configs, e_tr, err.mean((1, 2))))]

    rows = [dict(kind=kind, task=task, depth=depth, n_train=n_train, width=width,
                 params=n_params(kind, width, depth, k, m), **c, train_err=float(e_tr[r]),
                 test_err=float(err[r].mean()), test_p95=float(np.percentile(err[r], 95)),
                 **{f"err_{j + 1}": float(err[r, :, j].mean()) for j in range(m)})
            for r, c in enumerate(configs)]
    curves = pd.DataFrame(curves, columns=["run", "seed", "step", "train_err", "test_err"])
    return pd.DataFrame(rows), curves.assign(kind=kind, task=task), {q: v.detach() for q, v in p.items()}


# ---------------------------------------------------------------- tuning
# Lattice points are (lr, wd, init) exponents: lr = 1e-3 * sqrt(10)^i, wd = 0.1 * 10^j, init = 2^l.
WD_FLOOR = -2  # wd = 1e-3 is effectively zero here, so it is a natural boundary


def lattice_config(pt):
    i, j, l = pt
    return dict(lr=1e-3 * 10 ** (i / 2), wd=0.1 * 10.0 ** j, init=2.0 ** l)


def tune(kind, task, width, seeds=(100, 101), max_rounds=6, max_batch=60, **kw):
    """Grid search that keeps growing until the best setting is surrounded by tested ones.

    Starts from a 3x3x3 grid, then tests all untested neighbours of the current best. The
    same rule is used for every model, so none is stuck at the edge of its grid.
    """
    tested, frames = {}, []
    todo = list(itertools.product([0, 1, 2], [-1, 0, 1], [-1, 0, 1]))
    for rnd in range(max_rounds):
        cfg = [dict(seed=s, **lattice_config(q)) for q in todo for s in seeds]
        for a in range(0, len(cfg), max_batch):
            frames.append(train_batch(kind, task, cfg[a:a + max_batch], width, **kw)[0].assign(round=rnd))
        df = pd.concat(frames, ignore_index=True)
        for q in todo:
            c = lattice_config(q)
            hit = np.isclose(df.lr, c["lr"]) & np.isclose(df.wd, c["wd"]) & np.isclose(df.init, c["init"])
            tested[q] = df.test_err[hit].fillna(np.inf).mean()
        best = min(tested, key=tested.get)
        around = [tuple(b + d for b, d in zip(best, step)) for step in itertools.product([-1, 0, 1], repeat=3)]
        todo = [q for q in around if q not in tested and q[1] >= WD_FLOOR]
        if not todo:
            break
    return df, dict(**lattice_config(best), tune_err=tested[best], settings=len(tested), interior=not todo)
