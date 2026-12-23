"""Unit-Circle (S1) Neurons vs. ReLU MLP on Modular Arithmetic Grokking."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class S1TrigLayer(nn.Module):
    """Strictly 2*pi-periodic, singularity-free S1 layer: theta -> (cos Phi, sin Phi)."""

    def __init__(self, in_angles: int, out_units: int):
        super().__init__()
        # A*cos(theta) + B*sin(theta) + b == sum_k w_k * sin(theta_k + phi_k) + b
        self.proj = nn.Linear(2 * in_angles, out_units)
        nn.init.uniform_(self.proj.weight, -1.0 / math.sqrt(in_angles), 1.0 / math.sqrt(in_angles))

    def forward(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        circ = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)
        phi = self.proj(circ)
        return torch.cat([torch.cos(phi), torch.sin(phi)], dim=-1), phi


class S1PhaseLayer(nn.Module):
    """Additive-phase S1 layer: Phi = W*theta + b -> (cos Phi, sin Phi)."""

    def __init__(self, in_angles: int, out_units: int):
        super().__init__()
        self.proj = nn.Linear(in_angles, out_units)

    def forward(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi = self.proj(theta)
        return torch.cat([torch.cos(phi), torch.sin(phi)], dim=-1), phi


class ModularNet(nn.Module):
    """Fair comparison: all models use identical learnable discrete token embeddings."""

    def __init__(self, p: int, d_emb: int, hidden: int, kind: str = "s1_trig"):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(p, d_emb)
        if kind == "relu":
            self.layer = nn.Linear(2 * d_emb, hidden)
            self.head = nn.Linear(hidden, p)
        elif kind == "s1_trig":
            self.layer = S1TrigLayer(2 * d_emb, hidden // 2)
            self.head = nn.Linear(hidden, p)
        elif kind == "s1_phase":
            self.layer = S1PhaseLayer(2 * d_emb, hidden // 2)
            self.head = nn.Linear(hidden, p)
        else:
            raise ValueError(f"Unknown model kind: {kind}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_in = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        if self.kind == "relu":
            return self.head(F.relu(self.layer(h_in))), None
        vec, phi = self.layer(h_in)
        return self.head(vec), phi


def make_data(p: int = 97, train_frac: float = 0.30, op: str = "add", seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    X = torch.stack([a.reshape(-1), b.reshape(-1)], dim=-1)
    y = (X[:, 0] + X[:, 1]) % p if op == "add" else (X[:, 0] * X[:, 1]) % p
    perm = torch.randperm(len(X), generator=g)
    split = int(len(X) * train_frac)
    return X[perm[:split]], y[perm[:split]], X[perm[split:]], y[perm[split:]]


@torch.no_grad()
def phase_order_param(phi: torch.Tensor | None) -> float:
    """Kuramoto order parameter R in [0, 1]; R -> 1 indicates phase collapse."""
    if phi is None:
        return float("nan")
    return torch.hypot(torch.cos(phi).mean(0), torch.sin(phi).mean(0)).mean().item()


def run_experiment(kind: str, p: int = 97, op: str = "add", steps: int = 3000):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    X_tr, y_tr, X_te, y_te = [t.to(device) for t in make_data(p=p, op=op)]
    model = ModularNet(p=p, d_emb=32, hidden=128, kind=kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1.0)
    n_params = sum(param.numel() for param in model.parameters())
    grok_step = None

    for step in range(1, steps + 1):
        logits, _ = model(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 250 == 0 or step == 1:
            with torch.no_grad():
                tr_acc = (model(X_tr)[0].argmax(-1) == y_tr).float().mean().item()
                te_logits, te_phi = model(X_te)
                te_acc = (te_logits.argmax(-1) == y_te).float().mean().item()
                if grok_step is None and te_acc >= 0.99:
                    grok_step = step
                if step % 500 == 0 or step == steps:
                    r_val = phase_order_param(te_phi)
                    print(f"[{kind:8s}] step {step:4d} | tr={tr_acc:.3f} | te={te_acc:.3f} | R={r_val:.3f}")
    print(f"--> {kind:8s} ({n_params:,} params) | first >=99% test step: {grok_step}\n")


if __name__ == "__main__":
    for model_kind in ["relu", "s1_trig", "s1_phase"]:
        run_experiment(model_kind, p=97, op="add", steps=3000)
