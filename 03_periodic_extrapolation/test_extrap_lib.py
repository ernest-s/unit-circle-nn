"""Checks required by NOTES.md section 6, step 2. Run: python test_extrap_lib.py"""

import inspect
import itertools

import numpy as np
import pandas as pd
import torch

import extrap_lib as L
import run_feasibility as F
import run_true_freq as T

SEEDS = [*range(5), 100, 101, *range(200, 204)]


def test_windows():
    for task, end in L.T_TRAIN.items():
        w = L.windows(task)
        assert [len(w[k]) for k in ("train", "interp", "near", "far")] == [400, 200, 200, 800]
        assert w["train"].max() < end < w["near"].min() and np.isclose(w["near"].max(), 1.5 * end)
        assert w["near"].max() < w["far"].min() and np.isclose(w["far"].max(), 3.5 * end)
        assert not set(w["train"].round(9)) & set(w["interp"].round(9)) and w["interp"].max() < end


def test_waves():
    for s in SEEDS:
        p, q = L.wave_params("1A", s), L.wave_params("1B", s)
        assert np.isclose((p["c"] ** 2).sum() / 2, 1)
        assert np.diff(np.sort(p["w"])).min() >= 0.4 and np.diff(np.sort(q["w"])).min() >= 0.2
        y = np.concatenate([L.make_signal("1B", s)[k] for k in ("train", "near", "far")])
        assert 0.9 < y.std() < 1.1


def test_oscillators():
    """Growth, locking and integration accuracy for every seed in use."""
    for s in SEEDS:
        o = L.oscillator_system(s)
        assert o["growth"] <= 100 and np.ptp(o["speeds"]) > 0.05
        fine = L.oscillator_path(o["p"], o["x0"], dt=0.0075)[::2]
        assert abs(fine - o["path"]).max() < 1e-4
        print(f"  seed {s}: growth {o['growth']:.1f}, draws {o['draws']}")


def test_params_matched():
    for size, (task, out) in itertools.product(F.SIZES, L.OUT.items()):
        w = L.matched_widths(out, F.SIZES[size])
        n = {k: L.n_params(k, w[k], out) for k in L.KINDS}
        print(" ", size, task, w, n)
        worst = max(abs(v / n["cos_rand"] - 1) for v in n.values())
        assert worst < (0.02 if size == "main" else 0.05), worst  # small networks cannot match more closely
        for k in L.KINDS:
            assert n[k] == sum(v.numel() for v in L.init_params(k, w[k], out, 0, 1, 1).values())


def test_all_weights_used():
    t = torch.linspace(0, 5, 50).view(1, -1, 1)
    for k in L.KINDS:
        p = {n: v[None].requires_grad_() for n, v in L.init_params(k, 12, 1, 0, 1.0, 1.0).items()}
        L.forward(k, p, t).square().sum().backward()
        assert all((v.grad != 0).float().mean() > (0.5 if k == "lff_relu" else 0.8) for v in p.values()), k  # some ReLUs are off
        for n in ("W1", "W2"):  # no duplicated inputs
            g = p[n].grad[0]
            alive = g[:, g.abs().sum(0) > 0]
            assert torch.cdist(alive, alive).add(torch.eye(len(alive)) * 9).min() > 0 or k == "lff_relu"


def test_s1_res_represents_fm():
    """Three units and one residual step compute Task 1B exactly."""
    p, t = L.wave_params("1B", 0), np.linspace(0, 44, 500)
    q = {n: torch.zeros(1, *s, dtype=torch.float64) for n, s in L.shapes("s1_res", 3, 1).items()}
    q["w"][0, 0], q["b0"][0, 0] = torch.tensor(p["w"]), torch.tensor(p["phi"])
    q["g1"] += 1
    q["W1"][0, 3 + 1, 0] = p["beta"][0]  # sin of unit 2 shifts unit 1
    q["W1"][0, 0, 2] = p["beta"][1]  # cos of unit 1 shifts unit 3
    q["R"][0, 0, 0], q["R"][0, 3 + 2, 0] = 1.0, 0.5
    y = L.forward("s1_res", q, torch.tensor(t).view(1, -1, 1))[0, :, 0]
    assert np.allclose(y, L.fm_wave(p, t), atol=1e-9)


def test_references():
    for s in SEEDS[:7]:
        assert L.reference_error("1A", L.make_signal("1A", s))["far"] < 1e-3
    y = L.make_signal("2", 0)
    assert L.reference_error("2", y)["train"] < 60


def test_errors():
    y = torch.randn(3, 500, 1)
    assert torch.allclose(L.error("1A", y.mean(1, keepdim=True).expand_as(y), y), torch.ones(3), atol=1e-5)
    a, d = torch.rand(2, 50, 4) * 6, 0.3
    z = lambda a: torch.cat([a.cos(), a.sin()], -1)
    assert torch.allclose(L.error("2", 5 * z(a + d), z(a)), torch.full((2,), d * 180 / L.PI), atol=1e-2)
    assert torch.allclose(L.loss_per_run("2", 5 * z(a + d), z(a)), torch.full((2,), 1 - np.cos(d)).float(), atol=1e-5)


def test_matches_torch():
    """A batched run equals an independent run with torch.optim.AdamW."""
    for task, kind in (("1B", "s1_res"), ("2", "lff_relu"), ("1A", "cos_rand")):
        cfg = [dict(seed=s, lr=lr, w0=1.0, init=1.0, wd=wd) for s, lr, wd in ((200, 0.001, 1.0), (201, 0.004, 0.1))]
        sig = {s: L.make_signal(task, s) for s in (200, 201)}
        got, _ = L.train_batch(task, kind, 10, cfg, sig, steps=30, device="cpu")
        c = cfg[1]
        p = {k: v[None].clone().requires_grad_() for k, v in L.init_params(kind, 10, L.OUT[task], 201, 1.0, 1.0).items()}
        decay = [p[k] for k in ("W1", "W2", "R")]
        rest = [v for k, v in p.items() if k not in ("W1", "W2", "R")]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=c["wd"]), dict(params=rest, weight_decay=0)], lr=c["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
        t = torch.tensor(L.windows(task)["train"], dtype=torch.float32).view(1, -1, 1)
        y = torch.tensor(sig[201]["train"], dtype=torch.float32)[None]
        for _ in range(30):
            opt.zero_grad()
            L.loss_per_run(task, L.forward(kind, p, t), y).sum().backward()
            opt.step()
            sched.step()
        for k in p:
            assert torch.allclose(got[k][1], p[k][0], atol=2e-4), (kind, k)


def test_true_frequencies():
    """Units get only true frequencies, evenly; frozen ones never move; least squares on them solves 1A."""
    f = L.wave_params("1B", 210)["w"]
    w = L.shared_out(f, 68, 210).numpy()[0]
    counts = [np.isclose(w, x).sum() for x in f]
    assert sum(counts) == 68 and max(counts) - min(counts) <= 1
    sig, cfg = {210: L.make_signal("1B", 210)}, [dict(seed=210, lr=0.004, w0=1.0, init=1.0, wd=0.1)]
    for frozen in (True, False):
        p, _ = L.train_batch("1B", "s1_res", 68, cfg, sig, steps=20, device="cpu", freqs={210: f}, frozen=frozen)
        assert np.array_equal(p["w"][0, 0].numpy(), w) == frozen
    assert max(T.least_squares_error(s) for s in T.SEEDS) < 1e-6
    assert not set(T.SEEDS) & set(SEEDS)


def test_selection_ignores_far():
    df = pd.DataFrame(dict(setting=[0, 0, 1, 1], near=[1.0, 2.0, 0.5, 0.6], far=[0.0, 0.0, 9.0, 9.0]))
    assert F.choose(df) == 1 and F.choose(df.drop(columns="far")) == 1
    assert '"train"' in inspect.getsource(L.train_batch) and '"far"' not in inspect.getsource(L.train_batch)
    assert not set(F.SEEDS) & {0, 1, 2, 3, 4, 100, 101}


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
