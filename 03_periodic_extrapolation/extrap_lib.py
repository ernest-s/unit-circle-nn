"""Tasks, models, batched training and references for the extrapolation study (see NOTES.md).

Many independent runs (signals x settings) are trained at once: every parameter has a leading
"run" dimension and runs never interact.
"""

import itertools
import math

import numpy as np
import torch

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PI = math.pi
KINDS = ["s1_res", "cos_res", "s1_stack", "cos_rand", "lff_relu"]
PAIRED = {"s1_res", "s1_stack", "lff_relu"}  # layer 0 outputs both cos and sin
T_TRAIN = {"1A": 4 * PI, "1B": 4 * PI, "2": 12.0}
OUT = {"1A": 1, "1B": 1, "2": 8}


# ---------------------------------------------------------------- tasks
def windows(task):
    """Time points. Only train is used for fitting and only near for choosing settings."""
    end = T_TRAIN[task]
    d = end / 400
    return {"train": np.arange(400) * d, "interp": (np.arange(200) * 2 + 0.5) * d,
            "near": end + np.arange(1, 201) * end / 2 / 200, "far": 1.5 * end + np.arange(1, 801) * 2 * end / 800}


def spaced(rng, n, low, high, gap, integer_ratios=True):
    while True:
        w = rng.uniform(low, high, n)
        s = np.sort(w)
        ratios = np.array([b / a for a, b in itertools.combinations(s, 2)])
        if np.diff(s).min() >= gap and (integer_ratios or (abs(ratios - ratios.round()) > 0.02).all()):
            return w


def wave_params(task, seed):
    rng = np.random.default_rng(seed)
    if task == "1A":
        c = rng.uniform(0.5, 1, 4)
        return dict(w=spaced(rng, 4, 0.5, 4.0, 0.4, False), c=c / math.sqrt((c ** 2).sum() / 2), phi=rng.uniform(0, 2 * PI, 4))
    return dict(w=spaced(rng, 3, 0.6, 3.0, 0.2), beta=rng.uniform(1, 2.5, 2), phi=rng.uniform(0, 2 * PI, 3))


def fm_wave(p, t):
    w, b, f = p["w"], p["beta"], p["phi"]
    return (np.cos(w[0] * t + b[0] * np.sin(w[1] * t + f[1]) + f[0])
            + 0.5 * np.sin(w[2] * t + b[1] * np.cos(w[0] * t + f[0]) + f[2]))


def oscillator_path(p, x0, dt=0.015, end=42.0):
    """RK4 path of the Kuramoto-Sakaguchi system, unwrapped phases, shape (steps + 1, 4)."""
    f = lambda x: p["omega"] + (p["k"] * np.sin(x[None] - x[:, None] + p["gamma"])).sum(1)
    out = [x0]
    for _ in range(round(end / dt)):
        x = out[-1]
        a = f(x)
        b = f(x + dt / 2 * a)
        c = f(x + dt / 2 * b)
        d = f(x + dt * c)
        out.append(x + dt / 6 * (a + 2 * b + 2 * c + d))
    return np.array(out)


def oscillator_system(seed):
    """Draw until the system is predictable (growth <= 100) and not fully locked."""
    rng = np.random.default_rng(seed)
    for draw in itertools.count(1):
        p = dict(omega=rng.uniform(0.5, 2.5, 4), k=rng.normal(0, 0.25, (4, 4)), gamma=rng.uniform(-PI / 2, PI / 2, (4, 4)))
        np.fill_diagonal(p["k"], 0)
        x0 = rng.uniform(0, 2 * PI, 4)
        path = oscillator_path(p, x0)
        growth = max(abs(oscillator_path(p, x0 + 1e-6 * rng.choice([-1, 1], 4)) - path).max() / 1e-6 for _ in range(3))
        half = len(path) // 2
        speeds = (path[-1] - path[half]) / 21.0
        if growth <= 100 and np.ptp(speeds) > 0.05:
            return dict(p=p, x0=x0, path=path, growth=growth, speeds=speeds, draws=draw)


def make_signal(task, seed):
    """{window: targets}. Task 2 targets are [cos(theta), sin(theta)] of the four phases."""
    win = windows(task)
    if task == "2":
        path = oscillator_system(seed)["path"]
        fine = np.arange(len(path)) * 0.015
        at = lambda t: np.stack([np.interp(t, fine, path[:, i]) for i in range(4)], 1)
        return {k: np.concatenate([np.cos(at(t)), np.sin(at(t))], 1) for k, t in win.items()}
    p = wave_params(task, seed)
    if task == "1A":
        return {k: (p["c"] * np.cos(np.outer(t, p["w"]) + p["phi"])).sum(1, keepdims=True) for k, t in win.items()}
    z = fm_wave(p, np.linspace(0, 14 * PI, 20_000)).std()
    return {k: fm_wave(p, t)[:, None] / z for k, t in win.items()}


# ---------------------------------------------------------------- models
def shapes(kind, h, out):
    f = 2 * h if kind in PAIRED else h
    s = {"w": (1, h), "b0": (1, h), "W1": (f, h), "b1": (1, h), "W2": (h if kind == "lff_relu" else f, h), "b2": (1, h)}
    if kind.endswith("res"):
        s["g1"] = s["g2"] = (1, h)
    s["R"], s["c"] = (h if kind == "lff_relu" else f, out), (1, out)
    return s


def n_params(kind, h, out):
    return sum(a * b for a, b in shapes(kind, h, out).values())


def matched_widths(out, ref=96):
    """Widths whose parameter counts are closest to cos_rand at width `ref`."""
    target = n_params("cos_rand", ref, out)
    return {k: min(range(4, 2 * ref), key=lambda h: abs(n_params(k, h, out) - target)) for k in KINDS}


def init_params(kind, h, out, seed, w0, scale):
    """`w0` scales the input frequencies and `scale` the hidden weights."""
    g = torch.Generator().manual_seed(70_000 + seed)
    p = {}
    for name, shape in shapes(kind, h, out).items():
        if name == "w":
            p[name] = torch.randn(shape, generator=g) * w0
        elif name[0] == "W":
            gain = 1.0 if kind.endswith("res") else math.sqrt(2)
            p[name] = torch.randn(shape, generator=g) * scale * gain / math.sqrt(shape[0])
        elif name == "R":
            p[name] = torch.randn(shape, generator=g) / math.sqrt(shape[0])
        elif name == "b0" or (name[0] == "b" and kind in ("s1_stack", "cos_rand")):
            p[name] = torch.rand(shape, generator=g) * 2 * PI
        else:
            p[name] = torch.ones(shape) if name[0] == "g" else torch.zeros(shape)
    return p


def features(kind, a):
    return torch.cat([a.cos(), a.sin()], -1) if kind in PAIRED else a.cos()


def forward(kind, p, t):
    """t has shape (runs, points, 1)."""
    a = t * p["w"] + p["b0"]
    x = features(kind, a)
    for layer in ("1", "2"):
        z = torch.baddbmm(p["b" + layer], x, p["W" + layer])
        if kind.endswith("res"):
            a = a + p["g" + layer] * z
            x = features(kind, a)
        else:
            x = z.relu() if kind == "lff_relu" else features(kind, z)
    return torch.baddbmm(p["c"], x, p["R"])


def unit_pairs(y):
    """Normalize Task 2 outputs so that each (cos, sin) pair has length 1."""
    c, s = y.chunk(2, -1)
    n = (c.square() + s.square() + 1e-12).sqrt()
    return torch.cat([c / n, s / n], -1)


def loss_per_run(task, y, target):
    if task == "2":
        return 1 - (unit_pairs(y) * target).sum(-1).mean(-1) / 4
    return (y - target).square().mean((-1, -2))


def error(task, y, target):
    """nRMSE (Tasks 1A, 1B) or mean angular error in degrees (Task 2), over the last two dimensions."""
    if task == "2":
        c, s = y.chunk(2, -1)
        tc, ts = target.chunk(2, -1)
        return torch.atan2(s * tc - c * ts, c * tc + s * ts).abs().mean((-1, -2)) * 180 / PI
    return ((y - target).square().mean((-1, -2)) / target.var((-1, -2), unbiased=False)).sqrt()


def shared_out(freqs, h, seed):
    """Give each of h units one of the given frequencies, as evenly as possible, in random order."""
    order = np.random.default_rng(90_000 + seed).permutation(h)
    return torch.tensor(np.resize(freqs, h)[order], dtype=torch.float32).view(1, h)


def train_batch(task, kind, h, configs, signals, steps=4000, device=DEVICE, freqs=None, frozen=False):
    """configs: dicts with seed (signal and init), lr, w0, init, wd. Returns (parameters, train loss).

    freqs: optional {seed: frequencies} to start the first layer from. frozen: keep them fixed.
    """
    each = [init_params(kind, h, OUT[task], c["seed"], c["w0"], c["init"]) for c in configs]
    if freqs is not None:
        each = [dict(e, w=shared_out(freqs[c["seed"]], h, c["seed"])) for e, c in zip(each, configs)]
    p = {k: torch.stack([e[k] for e in each]).to(device).requires_grad_() for k in each[0]}
    col = lambda k: torch.tensor([c[k] for c in configs], dtype=torch.float32, device=device).view(-1, 1, 1)
    lr, wd = col("lr"), col("wd")
    y = torch.tensor(np.stack([signals[c["seed"]]["train"] for c in configs]), dtype=torch.float32, device=device)
    t = torch.tensor(windows(task)["train"], dtype=torch.float32, device=device).view(1, -1, 1).expand(len(configs), -1, -1)
    m, v = ({k: torch.zeros_like(q) for k, q in p.items()} for _ in range(2))
    for step in range(1, steps + 1):
        loss = loss_per_run(task, forward(kind, p, t), y)
        grads = torch.autograd.grad(loss.sum(), list(p.values()))
        rate = lr * 0.5 * (1 + math.cos(PI * (step - 1) / steps))
        with torch.no_grad():
            for (k, q), g in zip(p.items(), grads):
                if frozen and k == "w":
                    continue
                if k in ("W1", "W2", "R"):  # not input frequencies, biases or gates
                    q.mul_(1 - rate * wd)
                m[k].lerp_(g, 0.1)
                v[k].mul_(0.999).addcmul_(g, g, value=0.001)
                q.sub_(rate * (m[k] / (1 - 0.9 ** step)) / ((v[k] / (1 - 0.999 ** step)).sqrt() + 1e-8))
    return {k: q.detach() for k, q in p.items()}, loss.detach().cpu()


@torch.no_grad()
def predict(task, kind, p, t):
    n = len(p["w"])
    t = torch.tensor(t, dtype=torch.float32, device=p["w"].device).view(1, -1, 1).expand(n, -1, -1)
    return forward(kind, p, t).cpu()


# ---------------------------------------------------------------- classical references
def matrix_pencil(y, t, order):
    """Fit undamped sinusoids (Hua & Sarkar, 1990). Returns a function of time."""
    n, dt = len(y), t[1] - t[0]
    hankel = np.lib.stride_tricks.sliding_window_view(y, n // 2 + 1)
    v = np.linalg.svd(hankel, full_matrices=False)[2][:order].T
    w = np.unique(np.abs(np.angle(np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:]))).round(9)) / dt
    basis = lambda s: np.concatenate([np.cos(np.outer(s, w)), np.sin(np.outer(s, w))], 1)
    coef = np.linalg.lstsq(basis(t), y, rcond=1e-10)[0]
    return lambda s: basis(s) @ coef


def reference_error(task, signal):
    """{window: error} of matrix pencil (order chosen on the near window) or straight-line phases."""
    win = windows(task)
    err = lambda pred, k: error(task, torch.tensor(pred), torch.tensor(signal[k])).item()
    if task == "2":
        c, s = np.split(signal["train"], 2, axis=1)
        line = np.polyfit(win["train"], np.unwrap(np.arctan2(s, c), axis=0), 1)
        pred = lambda t: np.outer(t, line[0]) + line[1]
        return {k: err(np.concatenate([np.cos(pred(t)), np.sin(pred(t))], 1), k) for k, t in win.items()}
    fits = [matrix_pencil(signal["train"][:, 0], win["train"], m) for m in (8, 16, 24)]
    best = min(fits, key=lambda f: err(f(win["near"])[:, None], "near"))
    return {k: err(best(t)[:, None], k) for k, t in win.items()}
