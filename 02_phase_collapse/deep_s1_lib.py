"""Signal propagation at initialization in deep S1 and cos networks (see NOTES.md). No training."""

import math
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "05_phase_quantization"))
from quant_lib import load_data

DEVICE = "cpu"  # on "mps", gradients were not repeatable and some were NaN (torch 2.16.0)
CRITICAL = math.sqrt(2)
DEFAULT = 1 / math.sqrt(3)  # sigma_w of PyTorch's default uniform weights
NORMS = ["none", "ln_before_bias", "ln_after_bias", "center"]


def images(n=64, seed=0):
    """Validation images, scaled so each has mean square 1/2, like the output of an S1 or cos layer."""
    x = load_data()["val"][0].cpu().float().flatten(1)
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]]
    return x / (2 * x.square().mean(1, keepdim=True)).sqrt()


def layer_norm(a):
    return (a - a.mean(-1, keepdim=True)) / a.std(-1, keepdim=True, unbiased=False)


def center(a, eps=1e-3):
    """Centering step of the dropped ToroidalNorm: subtract the circular mean phase."""
    c, s = a.cos().mean(-1, keepdim=True), a.sin().mean(-1, keepdim=True)
    r = (c.square() + s.square()).sqrt()
    return a - r / (r + eps) * torch.atan2(s, c)


def output(model, a):
    """Layer output, computed after the pre-activation. c is the cosine similarity of these outputs."""
    return torch.cat([a.cos(), a.sin()], -1) if model == "s1" else a.cos()


def pre_activation(x, w, b, norm):
    a = x @ w
    if norm == "ln_before_bias":
        return layer_norm(a) + b
    a = a + b
    return layer_norm(a) if norm == "ln_after_bias" else center(a) if norm == "center" else a


def draw_weights(n, fan_in, h, sigma, gen, device):
    """Entries with variance sigma^2 / fan_in, for n independent networks."""
    return torch.randn(n, fan_in, h, generator=gen, device=device) * sigma / math.sqrt(fan_in)


def predicted_map(c1, depth, sigma):
    """Mean-field prediction c -> exp(-sigma^2/2 (1 - c)), iterated from layer 1. Works per pair."""
    out = [c1]
    for _ in range(depth - 1):
        out.append(torch.exp(-sigma ** 2 / 2 * (1 - out[-1])))
    return torch.stack(out)


def propagate(model, x, h, depth, sigma, n, seed, norm="none", device=DEVICE):
    """Send images x through n random networks. Returns tensors of shape (depth, n) and the gradient ratio (n,).

    c: mean similarity of layer outputs over image pairs. c_phase: mean cos(a - a'). map: predicted c.
    r: Kuramoto order parameter across units within one input. ratio: gradient norm at layer 1 / last layer.
    """
    gen = torch.Generator(device).manual_seed(seed)
    x = x.to(device).expand(n, -1, -1)
    off = ~torch.eye(x.shape[1], dtype=torch.bool, device=device)
    pre, c, c_phase, r = [], [], [], []
    for layer in range(depth):
        w = draw_weights(n, x.shape[-1], h, sigma, gen, device)
        b = torch.rand(n, 1, h, generator=gen, device=device) * 2 * math.pi
        a = pre_activation(x, w, b, norm)
        a.requires_grad_() if layer == 0 else a.retain_grad()
        pre.append(a)
        x = output(model, a)
        with torch.no_grad():
            z = torch.cat([a.cos(), a.sin()], -1)
            u = x / x.norm(dim=-1, keepdim=True)
            pairs = (u @ u.mT)[:, off]
            first = pairs if layer == 0 else first
            c.append(pairs.mean(1))
            c_phase.append((z @ z.mT / h)[:, off].mean(1))
            r.append((a.cos().mean(-1).square() + a.sin().mean(-1).square()).sqrt().mean(1))
    (x @ draw_weights(n, x.shape[-1], 1, 1.0, gen, device)).sum().backward()
    norms = [g.grad.flatten(1).norm(dim=1) for g in (pre[0], pre[-1])]
    out = dict(c=torch.stack(c), c_phase=torch.stack(c_phase), r=torch.stack(r),
               map=predicted_map(first, depth, sigma).mean(-1), ratio=norms[0] / norms[1])
    return {k: v.detach().cpu() for k, v in out.items()}


def n_params(model, h, depth=20, d_in=784, d_out=10):
    f = 2 * h if model == "s1" else h
    return (d_in + 1) * h + (depth - 1) * (f + 1) * h + (f + 1) * d_out
