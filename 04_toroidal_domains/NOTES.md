# Gap 04 Research Plan: End-to-End Toroidal Neural Networks ($`\mathbb{T}^{d_0} \to \mathbb{T}^{d_L}`$)

**Project Type:** Independent Classical ML Side Project  
**Status:** Active (Planning)  
**Date:** December 2026

---

## 1. Motivation & Lessons Carried Over from Gap 01

In [`01_grokking/`](../01_grokking/NOTES.md), native unit-circle ($S^1$) layers lost to tuned `quadratic` and `cos`-only baselines on modular arithmetic and $S_5$. The diagnosis was clear:
* Modular addition in a one-hidden-layer network only needs **even** activations to generate bilinear cross-terms ($u \cdot v$). Carrying the odd `sin` branch wasted half the readout capacity and shrank hidden width at matched parameter counts.
* Discrete token classification has **no intrinsic circular topology** in its raw inputs or outputs.

**Why Gap 04 is the true test of $S^1$ geometry:**  
In problems where **both inputs and outputs live strictly on a torus** ($`\mathbb{T}^{d_{\text{in}}} \to \mathbb{T}^{d_{\text{out}}}`$)—such as multi-link robotic joint kinematics, coupled phase-oscillator dynamics, protein torsion angles, and directional fields:
1. **`cos`-only is mathematically incomplete:** $\cos(\Phi) = \cos(-\Phi)$ loses angle sign, so recovering a full direction on $S^1$ requires *both* $\cos\Phi$ and $\sin\Phi$.
2. **`quadratic` breaks $2\pi$-periodicity** and grows unbounded across multi-layer compositions.
3. **Hidden layers compose circular maps:** Unlike 1-hidden-layer grokking, stacking $L \ge 2$ toroidal layers tests whether keeping *intermediate* representations strictly on $S^1$ (with geodesic residuals) beats Euclidean hidden layers (`ReLU`, `GELU`) that only enforce circularity at the input and output boundaries.

---

## 2. Anti-Straw-Man Fairness Rules

To avoid trivial or misleading wins:
1. **Equal Circular I/O for All Serious Baselines:** Every primary baseline receives identical $2\pi$-periodic inputs $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}] \in \mathbb{R}^{2d_{\text{in}}}$, outputs 2D vectors per target angle normalized onto $S^1$, and trains with the **exact same circular cosine loss** (one raw-radian `ReLU-Raw` model is included *only* as a reference showing seam failure at $\pm\pi$).
2. **Matched Parameter Counts:** Hidden widths are matched to within $<1\%$ total parameters across all architectures at depths $L \in \lbrace 2, 4 \rbrace$.
3. **Separate Tuning & Evaluation Seeds:** Hyperparameters (`lr`, `wd`, `init_scale`) are tuned per model on dedicated validation seeds (`100, 101`) and evaluated on fresh seeds (`0..4`).
4. **Controls for Periodicity vs. Circle Geometry:** Include `cos` and `sin` (single-output periodic activations) and `quadratic` alongside `ReLU` and `GELU`, so any gain by `S1` is cleanly separated from generic smoothness or single-trig periodicity.

---

## 3. Benchmark Task Suite (Self-Contained, Exact Ground Truth)

All three tasks are exact, noiseless, fast to generate in PyTorch, and strictly $2\pi$-periodic in every input and output coordinate:

### Task 1 — Multi-Link Planar Arm Kinematics ($`\mathbb{T}^4 \to \mathbb{T}^4`$)
Given $K = 4$ relative joint angles $`\boldsymbol{\theta} = (\theta_1, \theta_2, \theta_3, \theta_4) \in \mathbb{T}^4`$ with unequal link lengths $`L = (1.0, 0.8, 0.6, 0.4)`$, compute cumulative link orientations $`\alpha_k = \sum_{j \le k}\theta_j`$ and predict the 4 target-bearing angles from each joint to the end-effector (and the end-effector polar angle from the origin):

```math
\psi_m(\boldsymbol{\theta}) = \mathrm{atan2}\!\left(\sum_{k=m}^{4} L_k \sin\alpha_k,\; \sum_{k=m}^{4} L_k \cos\alpha_k\right) \in (-\pi, \pi], \qquad m = 1, \dots, 4
```

* **Why it's useful:** Clean, compositional, multi-link angular geometry with strong non-linear coupling across joints and continuous wrap-around across $\pm\pi$.

### Task 2 — Coupled Non-Linear Phase-Oscillator Flow ($`\mathbb{T}^8 \to \mathbb{T}^8`$)
Fix a random asymmetric coupling matrix $`W \in \mathbb{R}^{8 \times 8}`$, phase lags $`\gamma_{jk}`$, and natural frequencies $`\omega_j`$. Integrate the continuous-time Kuramoto-Sakaguchi ODE for $T$ RK4 steps:

```math
\frac{d\theta_j}{dt} = \omega_j + \sum_{k=1}^{8} W_{jk}\sin(\theta_k - \theta_j + \gamma_{jk}), \qquad j = 1, \dots, 8
```

to define the exact toroidal flow map $`\boldsymbol{\theta}(0) \mapsto \boldsymbol{\theta}(T)`$.
* **Why it's useful:** Strongly non-linear, strictly toroidal in both input and output, requires both $\cos$ and $\sin$ to represent phase differences, and enables a **multi-step autonomous rollout test** (iterating $\hat{f}^{(k)}(\boldsymbol{\theta}_0)$ for $k = 1 \dots 20$ steps to measure long-horizon manifold stability).

### Task 3 — Non-Abelian 3D Rotation Composition ($`\mathbb{T}^3 \times \mathbb{T}^3 \to \mathbb{T}^3`$, Stress Test)
Given two 3D rotations $`R_1, R_2 \in SO(3)`$ parameterized by Euler angles (restricted away from gimbal-lock poles, e.g. $`|\beta| \le \pi/3`$, or predicting the 6D continuous representation projected onto $S^1$ components), predict the composed rotation $`R_3 = R_1 R_2`$.
* **Why it's useful:** Serves as the **non-abelian stress test** (analogous to $S_5$ in Gap 01) to check whether $S^1$ hidden layers still help or lose out when the underlying symmetry group is non-abelian $SO(3)$ rather than abelian $\mathbb{T}^d$.

---

## 4. Models & Loss Function

### Circular Loss (Shared Across All Models)
Each model outputs unit vectors $`\hat{\mathbf{v}}_m = (\hat{v}_{m,x}, \hat{v}_{m,y}) \in S^1`$ for $`m = 1, \dots, M`$ (Euclidean baselines normalize their 2D readout vector via $`\hat{\mathbf{v}}_m / \sqrt{\Vert\hat{\mathbf{v}}_m\Vert_2^2 + \epsilon}`$). Training minimizes mean circular cosine distance:

```math
\mathcal{L}_{\text{circ}} = \frac{1}{M}\sum_{m=1}^{M}\left(1 - \hat{v}_{m,x}\cos\theta_m^* - \hat{v}_{m,y}\sin\theta_m^*\right)
```

### Seven Parameter-Matched Architectures ($L \in \lbrace 2, 4 \rbrace$ Hidden Layers)

| Model | Input | Hidden Layer Transformation | Purpose |
| :--- | :--- | :--- | :--- |
| `relu_raw` | raw $\boldsymbol{\theta} \in [-\pi, \pi)^K$ | `Linear -> ReLU` | Naive seam-failure reference |
| `relu_circ` | $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$ | `Linear -> ReLU` | Standard circular-I/O baseline |
| `gelu_circ` | $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$ | `Linear -> GELU` | Smooth Euclidean baseline |
| `quad_circ` | $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$ | `Linear -> x^2` (with LayerNorm) | Gap 01 winner control |
| `cos_circ` / `sin_circ` | $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$ | `Linear -> cos` or `sin` | Single-trig periodicity controls |
| **`s1_trig`** | $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$ | $\Phi = W[\cos\theta, \sin\theta] + b \mapsto (\cos\Phi, \sin\Phi)$ | Pure end-to-end toroidal network |
| **`s1_res`** | $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$ | `s1_trig` + non-singular geodesic residual on $S^1$ | Deep toroidal stability test |

*(Note on `s1_res`: for hidden width $H$, each layer updates $\theta^{(\ell+1)} = \mathrm{wrap}(\theta^{(\ell)} + g^{(\ell)}\,\delta^{(\ell)})$ where $\delta^{(\ell)} = \mathrm{atan2}(\sin(\Phi^{(\ell)} - \theta^{(\ell)}), \cos(\Phi^{(\ell)} - \theta^{(\ell)}))$ and $g^{(\ell)} \in (0, 1)$ is a learnable sigmoid gate—strictly avoiding opposing-vector zero singularities.)*

---

## 5. Falsifiable Hypotheses & Evaluation Metrics

### Metrics
1. **Mean & 95th-percentile angular error** (in degrees: $`\frac{180}{\pi}\arccos(\mathrm{clip}(\hat{\mathbf{v}}_m \cdot \mathbf{v}_m^*, -1, 1))`$).
2. **Sample efficiency:** Angular error vs. training set size $`N_{\text{train}} \in \lbrace 100, 300, 1000, 3000, 10000 \rbrace`$.
3. **Held-out angular wedge (OOD interpolation):** Exclude a wedge (e.g. $`\theta_1 \in [-\pi/4, \pi/4]`$ or seam wedge $`|\theta_1| > 3\pi/4`$) from training and measure angular error inside the unseen wedge.
4. **Autonomous rollout stability (Task 2):** Mean angular error after iterating the learned flow map for $1, 5, 10, 20$ steps.
5. **Phase collapse diagnostic (Kuramoto order parameter $R^{(\ell)}$):** Track $`R^{(\ell)} = \frac{1}{H}\sum_j \left|\frac{1}{B}\sum_i e^{i\Phi_{i,j}^{(\ell)}}\right|`$ across layers $\ell = 1 \dots L$ to verify whether deeper $S^1$ networks collapse ($R \to 1$) and whether `s1_res` prevents it.

### Falsifiable Hypotheses
* **H1 (Sample Efficiency & Accuracy on Abelian Tori):** On Tasks 1 & 2, once tuned per model at matched parameters, `s1_trig` / `s1_res` achieve lower angular error than `relu_circ`, `gelu_circ`, `quad_circ`, and single-trig `cos_circ`/`sin_circ`, especially in the low-data regime ($`N_{\text{train}} \le 1000`$).
* **H2 (Long-Horizon Rollout & OOD Wedge Generalization):** On Task 2 multi-step rollouts and held-out angular wedges, end-to-end toroidal networks accumulate less angular drift than Euclidean hidden-layer baselines (`relu_circ`, `gelu_circ`).
* **H3 (Depth & Phase Collapse):** At $L = 4$ (and $L = 8$ ablation), unresidualized `s1_trig` suffers gradient/frequency instability or phase collapse ($R \to 1$), whereas geodesic-residual `s1_res` trains smoothly and preserves low $R$.
* **H4 (Non-Abelian Boundary):** On Task 3 ($SO(3)$ rotation composition), `s1_trig`/`s1_res` may lose their advantage to smooth Euclidean baselines (`gelu_circ`)—identifying the exact geometric boundary between abelian toroidal tasks and non-abelian rotation groups.

---

## 6. Execution Plan (Lean, Fast Iteration)

1. **Step 1 — Build `toroidal_lib.py`:** Clean, batched PyTorch task generators (Tasks 1–3), exact parameter-matched model factory (all 7 models), circular loss, and Kuramoto $R^{(\ell)}$ logger.
2. **Step 2 — Quick Diagnostic Run on Task 1 & Task 2 ($L = 2$, $N_{\text{train}} = 1000$):** Tune `lr`, `wd`, `init_scale` per model on seeds `100, 101`, then run 5 fresh seeds (`0..4`). **Early Kill Gate:** If `s1_trig` and `s1_res` do not beat *both* `gelu_circ` and `cos_circ` on Task 1 or Task 2 at $N_{\text{train}} \in \lbrace 300, 1000 \rbrace$, diagnose why before expanding to Task 3.
3. **Step 3 — Sample Efficiency, OOD Wedge & 20-Step Rollout Sweeps:** Run full data-size curves, seam/wedge OOD tests, and Task 2 rollout drift comparisons.
4. **Step 4 — Depth & Non-Abelian Stress Tests:** Test $L \in \lbrace 2, 4, 8 \rbrace$ phase-collapse curves ($R^{(\ell)}$) and Task 3 ($SO(3)$ composition). Summarize results honestly in this file (`## 7. Results`).
