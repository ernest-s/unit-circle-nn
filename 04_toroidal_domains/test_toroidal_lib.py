"""Checks required by NOTES.md section 6, step 1. Run: python test_toroidal_lib.py"""

import math

import torch

import toroidal_lib as T

torch.set_default_dtype(torch.float64)


def winding(f, d, n=8001, reps=3):
    """Turns of each output as each input makes a full turn, plus the largest step (degrees)."""
    torch.manual_seed(0)
    rows, jump = [], 0.0
    for i in range(d):
        seen = set()
        for _ in range(reps):
            t = ((torch.rand(1, d) * 2 - 1) * math.pi).repeat(n, 1)
            t[:, i] = torch.linspace(-math.pi, math.pi, n)
            y = f(t)
            dy = T.wrap(y[1:] - y[:-1])
            seen.add(tuple((dy.sum(0) / T.TWO_PI).round().int().tolist()))
            jump = max(jump, math.degrees(dy.abs().max()))
        assert len(seen) == 1, "winding must not depend on the other inputs"
        rows.append(list(seen.pop()))
    return rows, jump


def test_target_winding():
    w, jump = winding(T.arm_targets, 4)
    assert w == [[int(m >= i) for m in range(4)] for i in range(4)] and jump < 1
    w, jump = winding(lambda t: T.flow_map(t, dt=0.05), 8, 2001, 1)
    assert w == torch.eye(8).int().tolist() and jump < 5


def test_flow_accuracy_and_difficulty():
    x, y = T.sample("flow", 4000, 7)
    assert (T.flow_map(x, dt=0.005) - y).abs().max() < 1e-6
    med = torch.rad2deg((y - x).abs()).median().item()
    assert 20 <= med <= 90
    print(f"  Task 2 median displacement: {med:.1f} deg")


def test_s1_res_continuous():
    for depth in (2, 8):
        p = {k: v[None] for k, v in T.init_params("s1_res", 64, depth, 4, 4, 0, 1.0).items()}
        w, jump = winding(lambda t: T.hidden_phases(p, t[None], depth)[0], 4)
        assert w == [[int(u % 4 == i) for u in range(64)] for i in range(4)] and jump < 1


def test_gates_and_params():
    for k, m in [(4, 4), (8, 8), (15, 4)]:
        for depth in (2, 4, 8):
            w = T.matched_widths(depth, k, m)
            n = {q: T.n_params(q, h, depth, k, m) for q, h in w.items()}
            assert max(n.values()) / min(n.values()) < 1.01, (k, depth, n)
            for q in w:
                p = T.init_params(q, w[q], depth, k, m, 0, 1.0)
                assert sum(v.numel() for v in p.values()) == n[q]
                gates = [v.item() for name, v in p.items() if name[0] == "g"]
                assert len(gates) == {"s1_res": depth, "gelu_res": depth - 1}.get(q, 0)
                assert all(abs(g - 1 / math.sqrt(depth)) < 1e-6 for g in gates)
        if m == k or k == 15:
            print(f"  k={k} m={m} L=2:", {q: (h, T.n_params(q, h, 2, k, m)) for q, h in T.matched_widths(2, k, m).items()})


def test_all_models_periodic():
    x = (torch.rand(1, 50, 4) - 0.5) * T.TWO_PI
    for q in T.GATE_KINDS:
        p = {k: v[None] for k, v in T.init_params(q, 32, 2, 4, 4, 0, 1.0).items()}
        assert (T.forward(q, p, x, 2) - T.forward(q, p, x + T.TWO_PI, 2)).abs().max() < 1e-9, q


def test_optimizer_matches_torch():
    """Two different runs trained together equal separate runs with torch.optim.AdamW."""
    cfg = [dict(seed=0, lr=3e-3, wd=0.1, init=1.0), dict(seed=1, lr=1e-2, wd=1.0, init=0.5)]
    steps = 40
    for kind in T.GATE_KINDS:
        rows, _, _ = T.train_batch(kind, "arm", cfg, 24, n_train=100, n_test=200, steps=steps, device="cpu")
        for r, c in enumerate(cfg):
            x, y = (t.float() for t in T.sample("arm", 100, c["seed"]))
            xt, yt = (t.float() for t in T.sample("arm", 200, 10_000 + c["seed"]))
            p = {k: v.float()[None].requires_grad_() for k, v in T.init_params(kind, 24, 2, 4, 4, c["seed"], c["init"]).items()}
            groups = [dict(params=[v for k, v in p.items() if k[0] in "WRS"], weight_decay=c["wd"]),
                      dict(params=[v for k, v in p.items() if k[0] not in "WRS"], weight_decay=0.0)]
            opt = torch.optim.AdamW(groups, lr=c["lr"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for _ in range(steps):
                v = T.forward(kind, p, x[None], 2)
                loss = (1 - v[..., 0] * torch.cos(y) - v[..., 1] * torch.sin(y)).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            ref = T.angle_error(T.forward(kind, p, xt[None], 2), yt).mean().item()
            assert abs(ref - rows.test_err[r]) < 0.02 * ref, (kind, ref, rows.test_err[r])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
