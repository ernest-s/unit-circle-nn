"""Checks required by NOTES.md section 6, step 2. Run: python test_deep_s1_lib.py"""

import math

import torch

import deep_s1_lib as L

CPU = dict(device="cpu")


def test_weight_variance():
    w = L.draw_weights(4, 256, 128, L.CRITICAL, torch.Generator().manual_seed(0), "cpu")
    assert abs(w.var() * 256 / 2 - 1) < 0.02
    x = L.images(64)
    assert torch.allclose(x.square().mean(1), torch.full((64,), 0.5), atol=1e-5)


def test_unit_norm():
    v = L.output("s1", torch.randn(3, 5, 94) * 10)
    assert torch.allclose(v.square().mean(-1), torch.full((3, 5), 0.5), atol=1e-6)


def test_params_matched():
    s, c = L.n_params("s1", 94), L.n_params("cos", 128)
    assert (s, c) == (413234, 415498) and abs(s / c - 1) < 0.01


def test_similarity_definitions():
    """For s1, output similarity equals the phase version exactly; for cos only on average."""
    x = L.images(8)
    o = L.propagate("s1", x, 64, 5, L.CRITICAL, 3, 0, **CPU)
    assert torch.allclose(o["c"], o["c_phase"], atol=1e-5)
    o = L.propagate("cos", x, 4096, 3, L.CRITICAL, 3, 0, **CPU)
    assert (o["c"] - o["c_phase"]).abs().max() < 0.05


def test_gradient_ratio():
    """Compare with gradients propagated by hand through a small network without normalization."""
    x, n, h, depth, seed = L.images(6), 2, 16, 4, 3
    for model in ("s1", "cos"):
        got = L.propagate(model, x, h, depth, 1.8, n, seed, **CPU)["ratio"]
        g, z, layers = torch.Generator().manual_seed(seed), x.expand(n, -1, -1), []
        for _ in range(depth):
            w = L.draw_weights(n, z.shape[-1], h, 1.8, g, "cpu")
            a = z @ w + torch.rand(n, 1, h, generator=g) * 2 * math.pi
            layers.append((w, a))
            z = L.output(model, a)
        back = L.draw_weights(n, z.shape[-1], 1, 1.0, g, "cpu").mT.expand(-1, 6, -1)
        norms = []
        for w, a in reversed(layers):
            d = -a.sin() * back[..., :h] + (a.cos() * back[..., h:] if model == "s1" else 0)
            norms.append(d.flatten(1).norm(dim=1))
            back = d @ w.mT
        assert torch.allclose(got, norms[-1] / norms[0], rtol=1e-3)


def test_layer_norm_order():
    """Before the bias, the normalized part has unit variance; after it, the bias takes most of it."""
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(1, 4, 512, generator=g), torch.randn(1, 512, 2000, generator=g) / math.sqrt(512)
    b = torch.rand(1, 1, 2000, generator=g) * 2 * math.pi
    a = L.pre_activation(x, w, b, "ln_before_bias") - b
    assert torch.allclose(a.std(-1, unbiased=False), torch.ones(1, 4), atol=1e-4)
    a = L.pre_activation(x, w, b, "ln_after_bias")
    assert ((a - a.mean(1, keepdim=True)).square().sum(1) / 3).mean() < 0.35


def test_repeatable():
    a, b = (L.propagate("s1", L.images(16), 512, 32, 0.8, 2, 0) for _ in range(2))
    assert all(torch.equal(a[k], b[k]) and a[k].isfinite().all() for k in a)


def test_map():
    c = L.predicted_map(torch.tensor([0.5]), 3, L.CRITICAL)[:, 0]
    assert torch.allclose(c, torch.tensor([0.5, math.exp(-0.5), math.exp(-(1 - math.exp(-0.5)))]))


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
