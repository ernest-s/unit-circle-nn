"""Batched training engine for the grokking study.

Trains many independent one-hidden-layer networks (seeds x hyperparameters) at once by
adding a leading "run" dimension to every parameter. Runs never interact: losses are
summed over runs and AdamW is elementwise, so gradients and updates stay separate.

All models share the form  Phi(a, b) = U[a] + V[b] + bias -> activation -> linear head.
"""

import itertools
import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
D_EMB = 32
KINDS = ["relu", "quadratic", "sin", "cos", "s1_phase", "s1_trig"]
PAIRED = {"s1_phase", "s1_trig"}  # each unit outputs (cos Phi, sin Phi)


# ---------------------------------------------------------------- tasks
def make_table(op: str, p: int = 97):
    """Return (n_tokens, a, b, y) for the full Cayley / operation table."""
    if op == "s5":
        perms = list(itertools.permutations(range(5)))
        index = {q: i for i, q in enumerate(perms)}
        n = len(perms)
        y = torch.tensor([index[tuple(g[h[i]] for i in range(5))] for g in perms for h in perms])
    else:
        n = p
        a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
        y = {"add": a + b, "mul": a * b, "quadform": a * a + a * b + b * b}[op].reshape(-1) % p
    a, b = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return n, a.reshape(-1), b.reshape(-1), y


# ---------------------------------------------------------------- models
def n_params(kind: str, units: int, n: int) -> int:
    fan_in = 2 * D_EMB * (2 if kind == "s1_trig" else 1)
    feats = units * (2 if kind in PAIRED else 1)
    return n * D_EMB + (fan_in + 1) * units + (feats + 1) * n


def matched_units(kind: str, n: int, relu_hidden: int) -> int:
    """Units giving the parameter count closest to a ReLU net with `relu_hidden` units."""
    target = n_params("relu", relu_hidden, n)
    return min(range(1, 4 * relu_hidden), key=lambda u: abs(n_params(kind, u, n) - target))


def init_params(kind, units, n, seed, scale=1.0):
    """Same initial distributions as s1_grokking_exp.py, times a global scale."""
    g = torch.Generator().manual_seed(1000 + seed)
    unif = lambda bound, *s: (torch.rand(*s, generator=g) * 2 - 1) * bound
    fan_in = 2 * D_EMB * (2 if kind == "s1_trig" else 1)
    feats = units * (2 if kind in PAIRED else 1)
    w_bound = 1 / math.sqrt(2 * D_EMB)  # equals torch's default for fan_in = 2 * D_EMB
    ps = [
        torch.randn(n, D_EMB, generator=g),               # embedding
        unif(w_bound, fan_in // 2, units),                # weights for operand a
        unif(w_bound, fan_in // 2, units),                # weights for operand b
        unif(1 / math.sqrt(fan_in), 1, units),            # bias
        unif(1 / math.sqrt(feats), feats, n),             # head
        unif(1 / math.sqrt(feats), 1, n),                 # head bias
    ]
    return [q * scale for q in ps]


def forward(kind, ps, ia, ib):
    """ps: list of (R, ...) tensors; ia, ib: (R, N) flat indices offset by run."""
    E, Wa, Wb, bias, H, c = ps
    if kind == "s1_trig":
        E = torch.cat([torch.cos(E), torch.sin(E)], -1)
    m = Wa.shape[-1]
    U, V = torch.bmm(E, Wa).reshape(-1, m), torch.bmm(E, Wb).reshape(-1, m)
    phi = U.index_select(0, ia.reshape(-1)).add(V.index_select(0, ib.reshape(-1)))
    phi = phi.reshape(*ia.shape, m) + bias
    z, _ = activate(kind, phi)
    return torch.baddbmm(c, z, H)


def activate(kind, phi):
    """Return hidden features and a function mapping d loss/d features -> d loss/d phi."""
    if kind == "relu":
        z = F.relu(phi)
        return z, lambda g: g * (phi > 0)
    if kind == "quadratic":
        return phi * phi, lambda g: 2 * g * phi
    s, c = torch.sin(phi), torch.cos(phi)
    if kind == "sin":
        return s, lambda g: g * c
    if kind == "cos":
        return c, lambda g: -g * s
    m = phi.shape[-1]
    return torch.cat([c, s], -1), lambda g: g[..., m:] * c - g[..., :m] * s


def loss_grads(kind, ps, ia, ib, onehot_a, onehot_b, onehot_y):
    """Hand-written gradients of the mean cross-entropy of each run.

    Equal to autograd on `forward`, but several times faster on Apple GPUs because the
    scatter in the embedding lookup is done as a (small) dense matrix product.
    """
    E, Wa, Wb, bias, H, c = ps
    trig = kind == "s1_trig"
    X = torch.cat([torch.cos(E), torch.sin(E)], -1) if trig else E
    m = Wa.shape[-1]
    U, V = torch.bmm(X, Wa).reshape(-1, m), torch.bmm(X, Wb).reshape(-1, m)
    phi = U.index_select(0, ia.reshape(-1)).add(V.index_select(0, ib.reshape(-1)))
    z, back = activate(kind, phi.reshape(*ia.shape, m) + bias)
    g_logits = (torch.softmax(torch.baddbmm(c, z, H), -1) - onehot_y) / ia.shape[1]
    g_phi = back(torch.bmm(g_logits, H.transpose(1, 2)))
    gU, gV = torch.bmm(onehot_a, g_phi), torch.bmm(onehot_b, g_phi)
    Xt = X.transpose(1, 2)
    gX = torch.bmm(gU, Wa.transpose(1, 2)) + torch.bmm(gV, Wb.transpose(1, 2))
    if trig:
        d = E.shape[-1]
        gX = gX[..., d:] * X[..., :d] - gX[..., :d] * X[..., d:]
    return [gX, torch.bmm(Xt, gU), torch.bmm(Xt, gV), g_phi.sum(1, keepdim=True),
            torch.bmm(z.transpose(1, 2), g_logits), g_logits.sum(1, keepdim=True)]


# ---------------------------------------------------------------- training
def train_batch(kind, op, configs, train_frac=0.3, steps=5000, relu_hidden=128,
                eval_every=50, stop_when_solved=False, thresh=0.99, device=DEVICE):
    """Train one run per config (dict with seed, lr, wd, init). Returns (summary, curves)."""
    n, a, b, y = make_table(op)
    units = matched_units(kind, n, relu_hidden)
    n_tr = int(len(y) * train_frac)
    # The split depends only on the seed, so every model sees the same splits.
    perms = [torch.randperm(len(y), generator=torch.Generator().manual_seed(c["seed"])) for c in configs]
    a, b, y = a.to(device), b.to(device), y.to(device)
    order = torch.stack(perms).to(device)
    ps = [torch.stack(t).to(device) for t in
          zip(*[init_params(kind, units, n, c["seed"], c["init"]) for c in configs])]
    m1, m2 = [torch.zeros_like(q) for q in ps], [torch.zeros_like(q) for q in ps]
    col = lambda k: torch.tensor([c[k] for c in configs], device=device, dtype=torch.float32).view(-1, 1, 1)
    lr, wd = col("lr"), col("wd")
    ids = np.arange(len(configs))
    curves = []

    def batch_index(order):
        off = (torch.arange(len(order), device=device) * n).view(-1, 1)
        ia, ib, yy = a[order] + off, b[order] + off, y[order]
        hot = lambda t: F.one_hot(t[:, :n_tr], n).to(torch.float32)
        train = (ia[:, :n_tr], ib[:, :n_tr], hot(a[order]).transpose(1, 2).contiguous(),
                 hot(b[order]).transpose(1, 2).contiguous(), hot(yy))
        return ia, ib, yy, train

    ia, ib, yy, train = batch_index(order)
    for step in range(1, steps + 1):
        grads = loss_grads(kind, ps, *train)
        with torch.no_grad():
            c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
            for i, (q, g) in enumerate(zip(ps, grads)):
                m1[i].mul_(0.9).add_(g, alpha=0.1)
                m2[i].mul_(0.999).addcmul_(g, g, value=0.001)
                q.mul_(1 - lr * wd).sub_(lr * (m1[i] / c1) / ((m2[i] / c2).sqrt() + 1e-8))
        if step % eval_every == 0:
            with torch.no_grad():
                hit = (forward(kind, ps, ia, ib).argmax(-1) == yy).float()
                tr, te = hit[:, :n_tr].mean(1).cpu().numpy(), hit[:, n_tr:].mean(1).cpu().numpy()
            curves += [(int(r), step, float(x), float(z)) for r, x, z in zip(ids, tr, te)]
            if stop_when_solved and (te >= thresh).any():
                keep = np.where(te < thresh)[0]
                if len(keep) == 0:
                    break
                k = torch.tensor(keep, device=device)
                ps, m1, m2 = ([q[k] for q in group] for group in (ps, m1, m2))
                lr, wd, order, ids = lr[k], wd[k], order[k], ids[keep]
                ia, ib, yy, train = batch_index(order)

    curves = pd.DataFrame(curves, columns=["run", "step", "train_acc", "test_acc"])
    rows = []
    for r, c in enumerate(configs):
        h = curves[curves.run == r]
        first = lambda k: h.loc[h[k] >= thresh, "step"].min()  # NaN if never reached
        rows.append(dict(kind=kind, op=op, train_frac=train_frac, units=units,
                         params=n_params(kind, units, n), **c, train_step=first("train_acc"),
                         test_step=first("test_acc"), best_test=h.test_acc.max(),
                         final_test=h.test_acc.iloc[-1], max_steps=steps))
    curves = curves.assign(kind=kind, op=op, seed=curves.run.map(lambda r: configs[r]["seed"]))
    return pd.DataFrame(rows), curves
