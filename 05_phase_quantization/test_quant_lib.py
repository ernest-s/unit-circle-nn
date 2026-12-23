"""Checks required by NOTES.md section 6, step 2. Run: python test_quant_lib.py"""

import math

import torch
import torch.nn.functional as F

import quant_lib as L
import run_gate as G

CPU = dict(device="cpu")


def test_data():
    d = L.load_data()
    assert [len(d[k][0]) for k in ("train", "val", "test")] == [55_000, 5_000, 10_000]
    assert all(len(d[k][1].unique()) == 10 for k in d)
    assert abs(d["train"][0].mean()) < 0.01 and abs(d["train"][0].std() - 1) < 0.01


def test_params_matched():
    n = {m: L.n_params(b, L.matched_width(b), q) for m, (b, q) in L.MODELS.items()}
    assert max(n.values()) / min(n.values()) < 1.01 and L.matched_width("s1") == 206, n
    print("  parameters:", n)


def test_grids():
    """Every grid has at most 2^b levels; symmetric grids are symmetric; phases stay on the circle."""
    x = torch.linspace(-9, 9, 200_001)
    for bits in (2, 3, 4):
        n = 2 ** bits
        for q in "uasf":
            v = L.quantize(q, x.clamp(-1, 1) if q == "f" else x, bits, 0.4, -0.17).unique()
            v = v[torch.cat([torch.tensor([True]), v.diff() > 1e-4])]
            assert len(v) == n, (q, bits, len(v))
            if q in "sf":
                assert torch.allclose(v, -v.flip(0), atol=1e-5)
            if q == "f":
                assert abs(v.max() - 1) < 1e-6
        a = L.quantize("p", x, bits)
        z = torch.stack([a.cos(), a.sin()], 1)
        assert torch.allclose(z.norm(dim=1), torch.ones(len(z)), atol=1e-6)
        assert len((z * 1000).round().add(0.0).unique(dim=0)) == n


def test_noise_matches_plan():
    """Rounding noise relative to signal, as listed in NOTES.md section 1."""
    x = torch.randn(200_000, generator=torch.Generator().manual_seed(0))
    want = {"relu": (0.047, 0.013, 0.004), "gelu": (0.066, 0.021, 0.008), "tanh": (0.052, 0.013, 0.003),
            "fixed": (0.092, 0.017, 0.004), "s1": (0.199, 0.051, 0.013)}
    for name, values in want.items():
        for bits, w in zip((2, 3, 4), values):
            if name == "s1":
                phi = torch.rand(200_000) * L.TWO_PI
                r = (2 - 2 * torch.cos(L.quantize("p", phi, bits) - phi)).mean()
            else:
                base = "tanh" if name == "fixed" else name
                q = {"relu": "u", "gelu": "a", "tanh": "s", "fixed": "f"}[name]
                a = L.activation(base, x)
                s, o = (None, None) if q == "f" else L.fit_scale(q, a, bits)
                r = (L.quantize(q, a, bits, s, o) - a).square().mean() / a.square().mean()
            assert abs(r - w) < 0.0015 + 0.06 * w, (name, bits, r.item(), w)


def test_phase_gradient():
    """Straight-through gradient equals the tangent formula in NOTES.md section 1."""
    phi = (torch.randn(500, dtype=torch.float64) * 5).requires_grad_()
    g1, g2 = torch.randn(2, 500, dtype=torch.float64)
    a = L.quantize("p", phi, 2)
    (g1 * a.cos() + g2 * a.sin()).sum().backward()
    assert torch.allclose(phi.grad, (-a.sin() * g1 + a.cos() * g2).detach()) and phi.grad.isfinite().all()


def test_lsq_gradient():
    """Step gradient matches equation 3 of Esser et al. (2020), and zero input gradient outside the range."""
    x = torch.linspace(-1, 3, 41, dtype=torch.float64).requires_grad_()
    s = torch.full((41,), 0.37, dtype=torch.float64).requires_grad_()
    L.quantize("u", x, 2, s).sum().backward()
    r = x.detach() / 0.37
    want = torch.where(r <= 0, 0.0, torch.where(r >= 3, 3.0, r.round() - r))
    assert torch.allclose(s.grad, want)
    assert torch.equal(x.grad, ((r >= 0) & (r <= 3)).double())
    y = torch.tensor(2.0, requires_grad=True)
    (L.scale_grad(y, 0.1) * 3).backward()
    assert abs(y.grad - 0.3) < 1e-6


def test_mse_beats_minmax():
    x = torch.distributions.StudentT(2.5).sample((40_000,)).clamp(-60, 60)
    for q in "uas":
        a = x.clamp_min(0) if q == "u" else x
        for bits in (2, 3, 4):
            err = {m: (L.quantize(q, a, bits, *L.fit_scale(q, a, bits, m)) - a).square().mean().item() for m in ("mse", "minmax")}
            assert err["mse"] < err["minmax"], (q, bits, err)


def test_matches_torch():
    """Different runs trained together equal separate runs with torch.optim.AdamW."""
    cfg = [dict(seed=0, lr=1e-3, wd=0.1, init=1.0), dict(seed=1, lr=3e-3, wd=1.0, init=0.5)]
    for name, (base, q) in list(L.MODELS.items()) + [("fp32", ("relu", None))]:
        bits = 2 if q else None
        both = L.train_batch(base, cfg, 24, q, bits, epochs=2, batch=64, n_train=1280, **CPU)
        x, y = (t[:1280] for t in L.load_data()["train"])
        for r, c in enumerate(cfg):
            g = torch.Generator().manual_seed(90_000 + c["seed"])
            p = {k: v.float()[None] for k, v in L.init_params(base, 24, c["seed"], c["init"], "random").items()}
            opt = None
            for _ in range(2):
                order = torch.randperm(1280, generator=g)
                for a in range(20):
                    i = order[a * 64:(a + 1) * 64]
                    if opt is None:
                        L.init_steps(base, q, p, x[i][None], bits)
                        p = {k: v.requires_grad_() for k, v in p.items()}
                        opt = torch.optim.AdamW([dict(params=[v for k, v in p.items() if k[0] in "WR"], weight_decay=c["wd"]),
                                                 dict(params=[v for k, v in p.items() if k[0] not in "WR"], weight_decay=0.0)], lr=c["lr"])
                        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40)
                    loss = F.cross_entropy(L.forward(base, p, x[i][None], q, bits)[0], y[i])
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            d = max((both[k][r] - p[k][0]).abs().max().item() for k in p)
            acc = [L.accuracy(base, z, "val", q, bits, **CPU)[j] for z, j in ((both, r), (p, 0))]
            assert abs(acc[0] - acc[1]) < 1.0, (name, r, d, acc)


def test_tuning_never_reads_test():
    real, seen = L.accuracy, []
    L.accuracy = lambda base, p, split, *a, **k: (seen.append(split), real(base, p, split, *a, **k))[1]
    try:
        L.tune("relu", 8, seeds=(100,), max_rounds=1, epochs=1, n_train=512, **CPU)
    finally:
        L.accuracy = real
    assert set(seen) == {"val"}


def test_gate_rule():
    import pandas as pd
    def table(s1, other, fp=88.0):
        rows = [("ptq", 3, m, s1 if m == "s1_phase" else other) for m in ["s1_phase", *G.BASELINES["ptq"]]]
        rows += [("qat", 2, m, s1 if m == "s1_phase" else other) for m in ["s1_phase", *G.BASELINES["qat"]]]
        rows += [("fp32", 32, m, fp if m == "s1" else 88.0) for m in L.BASES]
        return pd.DataFrame([dict(regime=r, bits=b, model=m, seed=s, test_acc=a + 0.01 * s) for r, b, m, a in rows for s in range(5)])
    assert G.gate(table(86, 85))[0] == {"P1": True, "P1 FP32 condition": True, "P2": True}
    assert not any(G.gate(table(85.4, 85))[0][k] for k in ("P1", "P2"))
    assert G.gate(table(86, 85, fp=86.5))[0] == {"P1": False, "P1 FP32 condition": False, "P2": True}


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
