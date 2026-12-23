"""Checks required by NOTES.md section 6, step 2. Run: python test_freq_lib.py"""

import math

import torch

import freq_lib as L

torch.set_default_dtype(torch.float64)


def path_spectrum(f, n=64, reps=20):
    """Largest amplitude at each frequency along paths where all inputs turn once together."""
    torch.manual_seed(0)
    s = torch.arange(n) * L.TWO_PI / n
    out = torch.zeros(n // 2 + 1)
    for _ in range(reps):
        d = (torch.randint(0, 2, (1, L.DIM)) * 2 - 1).double()
        amp = torch.fft.rfft(f(torch.rand(1, L.DIM) * L.TWO_PI + s[:, None] * d)).abs() / n
        out = torch.maximum(out, amp)
    return out


def test_targets():
    for order in (2, 4, 5, 6):
        for seed in (0, 1, 100):
            m, phase = L.make_target(order, seed)
            rows = [tuple(r) for r in m.int().tolist()]
            assert all(sum(map(abs, r)) == order for r in rows)
            assert len({max(r, tuple(-v for v in r)) for r in rows}) == L.N_TERMS
            x = torch.rand(200_000, 4, generator=torch.Generator().manual_seed(9)) * L.TWO_PI
            assert abs(L.evaluate((m, phase), x).var() - 1) < 0.03
        assert not torch.equal(L.make_target(order, 0)[0], L.make_target(order, 1)[0])
    try:
        L.make_target(1, 0)
    except ValueError:
        return
    raise AssertionError("order 1 must be rejected")


def test_quadratic_ceiling():
    """quad_plain has no harmonics above 2^L; models without a ceiling do."""
    for depth in (1, 2, 3):
        for kind in L.KINDS:
            p = {k: v[None] for k, v in L.init_params(kind, 32, depth, 0, 2.0).items()}
            amp = path_spectrum(lambda t: L.forward(kind, p, t[None], depth)[0])
            above = (amp[2 ** depth + 1:].max() / amp.max()).item()
            assert above < 1e-12 if kind == "quad_plain" else above > 1e-8, (kind, depth, above)


def test_params_matched():
    for depth in (2, 3):
        n = {k: L.n_params(k, h, depth) for k, h in L.matched_widths(depth).items()}
        assert max(n.values()) / min(n.values()) < 1.01, n
        print(f"  L={depth}:", {k: (h, n[k]) for k, h in L.matched_widths(depth).items()})


def test_optimizer_matches_torch():
    """Different runs trained together equal separate runs with torch.optim.AdamW."""
    cfg = [dict(seed=0, lr=3e-3, wd=0.1, init=1.0), dict(seed=1, lr=1e-2, wd=1.0, init=0.5)]
    steps = 40
    for kind in L.KINDS:
        rows, _ = L.train_batch(kind, 2, cfg, 24, n_train=100, n_test=200, steps=steps, device="cpu")
        for r, c in enumerate(cfg):
            x, y, xt, yt = (t.float() for t in L.sample(2, c["seed"], 100, 200))
            p = {k: v.float()[None].requires_grad_() for k, v in L.init_params(kind, 24, 2, c["seed"], c["init"]).items()}
            opt = torch.optim.AdamW([dict(params=[v for k, v in p.items() if k[0] in "WR"], weight_decay=c["wd"]),
                                     dict(params=[v for k, v in p.items() if k[0] not in "WR"], weight_decay=0.0)], lr=c["lr"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for _ in range(steps):
                loss = (L.forward(kind, p, x[None], 2)[0] - y).square().mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            ref = ((L.forward(kind, p, xt[None], 2)[0] - yt).square().mean() / yt.var(unbiased=False)).sqrt().item()
            assert abs(ref - rows.test_err[r]) < 0.02 * ref, (kind, ref, rows.test_err[r])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
