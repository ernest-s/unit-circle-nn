"""Data, quantizers, models and batched training for Study 05, Task A (see NOTES.md).

Many independent runs are trained at once: every parameter has a leading "run" dimension and
runs never interact. Each run has its own seed (initialisation and batch order) and settings.
"""

import gzip
import itertools
import math
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DATA = Path(__file__).with_name("data")
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
TWO_PI = 2 * math.pi
LAYERS = 3
# model name -> (activation, quantizer): u = unsigned, a = learned offset, s = symmetric, f = fixed, p = phase
MODELS = {"s1_phase": ("s1", "p"), "relu_lsq": ("relu", "u"), "gelu_lsq": ("gelu", "a"),
          "tanh_lsq": ("tanh", "s"), "tanh_fixed": ("tanh", "f"), "cos_fixed": ("cos", "f")}
BASES = ["s1", "relu", "gelu", "tanh", "cos"]


# ---------------------------------------------------------------- data
@lru_cache
def load_data():
    """Fashion-MNIST as {split: (images, labels)}: 55k train, 5k val (fixed split), 10k test."""
    def read(name):
        path = DATA / f"{name}.gz"
        if not path.exists():
            DATA.mkdir(exist_ok=True)
            urllib.request.urlretrieve(URL + path.name, path)
        raw = gzip.decompress(path.read_bytes())
        return np.frombuffer(raw, np.uint8, offset=16 if "images" in name else 8)

    def split(kind):
        x = torch.tensor(read(f"{kind}-images-idx3-ubyte").reshape(-1, 784) / 255.0, dtype=torch.float32)
        return (x - 0.2860) / 0.3530, torch.tensor(read(f"{kind}-labels-idx1-ubyte").astype(np.int64))

    x, y = split("train")
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(12345))
    a, b = order[:55_000], order[55_000:]
    return {"train": (x[a], y[a]), "val": (x[b], y[b]), "test": split("t10k")}


# ---------------------------------------------------------------- quantizers
def ste_round(x):
    return x + (torch.round(x) - x).detach()


def quantize(q, x, bits, s=None, beta=None):
    """Round activations x (or phases, for q = "p"). Gradients follow LSQ: straight-through inside the range."""
    n = 2 ** bits
    if q == "p":
        d = TWO_PI / n
        return d * ste_round(x / d)
    if q == "f":
        s = 2 / (n - 1)
    if q == "u":
        return s * ste_round((x / s).clamp(0, n - 1))
    if q == "a":
        return beta + s * ste_round(((x - beta) / s).clamp(0, n - 1))
    return s * (ste_round((x / s - 0.5).clamp(-n // 2, n // 2 - 1)) + 0.5)  # "s" and "f"


def fit_scale(q, x, bits, method="mse"):
    """Step (and offset) for one layer and run: smallest squared error over a grid, or the full range."""
    n, lo, hi = 2 ** bits, x.min().item(), x.max().item()
    full = {"u": hi / (n - 1), "a": (hi - lo) / (n - 1), "s": 2 * max(-lo, hi) / (n - 1)}[q]
    full = max(full, 1e-6)
    if method == "minmax":
        return full, lo
    x = x.flatten()
    x = x[:: max(1, len(x) // 40_000)]
    best = (math.inf, full, lo)
    betas = [lo * f for f in np.linspace(1, -1, 9)] if q == "a" else [0.0]
    for beta in betas:
        steps = full * torch.linspace(0.02, 1, 100, device=x.device)[:, None]
        err = (quantize(q, x[None], bits, steps, beta) - x).square().mean(1)
        i = err.argmin().item()
        if err[i].item() < best[0]:
            best = (err[i].item(), steps[i].item(), beta)
    if q == "a":  # the full-range grid is always a candidate too
        e = (quantize(q, x, bits, full, lo) - x).square().mean().item()
        best = min(best, (e, full, lo))
    return best[1], best[2]


# ---------------------------------------------------------------- models
def shapes(base, h):
    s, m = {}, 2 if base == "s1" else 1
    feats = 784
    for i in range(LAYERS):
        s[f"W{i}"], s[f"b{i}"] = (feats, h), (1, h)
        feats = m * h
    s["R"], s["c"] = (feats, 10), (1, 10)
    return s


def n_params(base, h, q=None):
    return sum(a * b for a, b in shapes(base, h).values()) + LAYERS * {"u": 1, "s": 1, "a": 2}.get(q, 0)


def matched_width(base, ref=256):
    target = n_params("relu", ref)
    return min(range(8, 2 * ref), key=lambda h: abs(n_params(base, h) - target))


def init_params(base, h, seed, scale, phase):
    """Torch-default uniform init. `scale` multiplies hidden weights and biases, not random phases."""
    g = torch.Generator().manual_seed(50_000 + seed)
    unif = lambda shape, bound: (torch.rand(*shape, generator=g) * 2 - 1) * bound
    sh, p = shapes(base, h), {}
    for name, shape in sh.items():
        if name[0] == "W":
            p[name] = unif(shape, scale / math.sqrt(shape[0]))
        elif name[0] == "b" and base in ("s1", "cos"):
            p[name] = torch.rand(*shape, generator=g) * TWO_PI * (phase == "random")
        elif name[0] == "b":
            p[name] = unif(shape, scale / math.sqrt(sh["W" + name[1:]][0]))
        else:
            p[name] = unif(shape, 1 / math.sqrt(sh["R"][0]))
    return p


def activation(base, a):
    return {"relu": F.relu, "gelu": F.gelu, "tanh": torch.tanh, "cos": torch.cos}[base](a)


def scale_grad(x, g):
    return x * g + (x - x * g).detach()


def forward(base, p, x, q=None, bits=None, hook=None):
    """x: (runs or 1, batch, 784) -> logits (runs, batch, 10). Learned steps are p["s{i}"], offsets p["o{i}"].

    hook(i, z) sees each layer's activations before rounding (after it, for phases) and may set the steps.
    """
    z = x
    for i in range(LAYERS):
        a = z @ p[f"W{i}"] + p[f"b{i}"]
        if base == "s1":
            a = quantize("p", a, bits) if q else a
            z = torch.cat([torch.cos(a), torch.sin(a)], -1)
            if hook:
                hook(i, z)
            continue
        z = activation(base, a)
        if hook:
            hook(i, z)
        if q in ("u", "a", "s"):
            g = 1 / math.sqrt(z.shape[-1] * max(1, 2 ** bits - 1 if q != "s" else 2 ** (bits - 1) - 1))
            s = scale_grad(p[f"s{i}"].clamp_min(1e-4), g)
            z = quantize(q, z, bits, s, scale_grad(p[f"o{i}"], g) if q == "a" else None)
        elif q:
            z = quantize(q, z, bits)
    return z @ p["R"] + p["c"]


def init_steps(base, q, p, x, bits):
    """LSQ initialisation from the first batch (MSE fit for the offset grid, as in LSQ+)."""
    if q not in ("u", "a", "s"):
        return
    qp = 2 ** (bits - 1) - 1 if q == "s" else 2 ** bits - 1

    def hook(i, z):
        if q == "a":
            fit = [fit_scale("a", r, bits) for r in z]
            p[f"s{i}"], p[f"o{i}"] = (z.new_tensor([f[k] for f in fit]).view(-1, 1, 1) for k in (0, 1))
        else:
            p[f"s{i}"] = (2 * z.abs().mean((1, 2), keepdim=True) / math.sqrt(qp)).clamp_min(1e-3)

    with torch.no_grad():
        forward(base, p, x, q, bits, hook)


# ---------------------------------------------------------------- training
@torch.no_grad()
def accuracy(base, p, split, q=None, bits=None, device=DEVICE, chunk=1000):
    x, y = (t.to(device) for t in load_data()[split])
    hits = sum((forward(base, p, x[None, a:a + chunk], q, bits).argmax(-1) == y[a:a + chunk]).sum(1)
               for a in range(0, len(x), chunk))
    return 100 * hits.cpu().numpy() / len(x)


def train_batch(base, configs, width, q=None, bits=None, epochs=25, batch=256, n_train=55_000, device=DEVICE):
    """AdamW with cosine decay, weight decay on weight matrices only. Returns the final parameters."""
    x, y = (t[:n_train].to(device) for t in load_data()["train"])
    seeds = sorted({c["seed"] for c in configs})
    which = torch.tensor([seeds.index(c["seed"]) for c in configs], device=device)
    gens = [torch.Generator().manual_seed(90_000 + s) for s in seeds]
    init = [init_params(base, width, c["seed"], c["init"], c.get("phase", "random")) for c in configs]
    p = {k: torch.stack([i[k] for i in init]).float().to(device) for k in init[0]}
    per_epoch = n_train // batch
    steps, step = epochs * per_epoch, 0
    col = lambda k: torch.tensor([c[k] for c in configs], device=device, dtype=torch.float32).view(-1, 1, 1)
    lr0, wd = col("lr"), col("wd")
    m1 = m2 = None
    for _ in range(epochs):
        order = torch.stack([torch.randperm(n_train, generator=g) for g in gens]).to(device)
        for a in range(per_epoch):
            idx = order[:, a * batch:(a + 1) * batch][which]
            xb, yb = x[idx], y[idx]
            if m1 is None:
                init_steps(base, q, p, xb, bits)
                p = {k: v.requires_grad_() for k, v in p.items()}
                m1, m2 = ({k: torch.zeros_like(v) for k, v in p.items()} for _ in range(2))
            logits = forward(base, p, xb, q, bits)
            loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum") / batch  # runs stay independent
            grads = torch.autograd.grad(loss, list(p.values()))
            lr = lr0 * 0.5 * (1 + math.cos(math.pi * step / steps))
            step += 1
            with torch.no_grad():
                c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
                for (k, v), g in zip(p.items(), grads):
                    m1[k].lerp_(g, 0.1)
                    m2[k].mul_(0.999).addcmul_(g, g, value=0.001)
                    if k[0] in "WR":
                        v.mul_(1 - lr * wd)
                    v.sub_(m1[k].div(m2[k].sqrt().div_(math.sqrt(c2)).add_(1e-8)).mul_(lr / c1))
    return {k: v.detach() for k, v in p.items()}


# ---------------------------------------------------------------- post-training quantization
@torch.no_grad()
def ptq(base, p, q, bits, method="mse", n=1024, device=DEVICE):
    """Copy of p with steps fitted to full-precision activations of n training examples."""
    out = dict(p)
    if q in ("u", "a", "s"):
        def hook(i, z):
            fit = [fit_scale(q, r, bits, method) for r in z]
            out[f"s{i}"], out[f"o{i}"] = (z.new_tensor([f[k] for f in fit]).view(-1, 1, 1) for k in (0, 1))
        forward(base, p, load_data()["train"][0][None, :n].to(device), hook=hook)
    return out


@torch.no_grad()
def activation_stats(base, p, device=DEVICE):
    """Per-run, per-layer kurtosis and max / RMS on the validation set (full precision)."""
    rows = []

    def hook(i, z):
        for r, v in enumerate(z):
            c = v - v.mean()
            rows.append(dict(run=r, layer=i, kurtosis=(c.pow(4).mean() / c.square().mean() ** 2).item(),
                             max_rms=(v.abs().max() / v.square().mean().sqrt()).item()))
    forward(base, p, load_data()["val"][0][None].to(device), hook=hook)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tuning
# Lattice points are exponents: lr = 1e-3 * sqrt(10)^i, wd = 0.1 * 10^j, init = 2^l.
WD_FLOOR = -2  # wd = 1e-3 is effectively zero here, so it is a natural boundary


def lattice_config(pt):
    i, j, l, phase = pt
    return dict(lr=1e-3 * 10 ** (i / 2), wd=0.1 * 10.0 ** j, init=2.0 ** l, phase=phase)


def tune(base, width, q=None, bits=None, seeds=(100, 101), max_rounds=10, max_batch=54, **kw):
    """3x3x3 grid (for each phase init), then untested neighbours of the best until it is surrounded.

    Scored by validation accuracy only; the test set is never read here.
    """
    tested, frames = {}, []
    phases = ["random", "zero"] if base in ("s1", "cos") else ["none"]
    todo = list(itertools.product([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], phases))
    for rnd in range(max_rounds):
        cfg = [dict(seed=s, **lattice_config(t)) for t in todo for s in seeds]
        acc = []
        for a in range(0, len(cfg), max_batch):
            p = train_batch(base, cfg[a:a + max_batch], width, q, bits, **kw)
            acc.append(accuracy(base, p, "val", q, bits, device=kw.get("device", DEVICE)))
        acc = np.concatenate(acc)
        frames.append(pd.DataFrame(cfg).assign(val_acc=acc, round=rnd))
        tested.update(zip(todo, acc.reshape(len(todo), len(seeds)).mean(1)))
        best = max(tested, key=tested.get)
        near = [(*(b + d for b, d in zip(best, step)), best[3]) for step in itertools.product([-1, 0, 1], repeat=3)]
        todo = [t for t in near if t not in tested and t[1] >= WD_FLOOR]
        if not todo:
            break
    return (pd.concat(frames, ignore_index=True),
            dict(**lattice_config(best), val_acc=float(tested[best]), settings=len(tested), interior=not todo))
