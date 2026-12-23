# Gap 06 Research Plan: Activation Spectral Bias and the $`2^L`$ Harmonic Crossover (Quadratic vs. Cosine on Circular Inputs)

**Project Type:** Independent Classical ML Side Project  
**Status:** Active (Planning)  
**Date:** December 2026

---

## 1. Motivation: Explaining the Gap 01 & Gap 04 Crossover

Across [`01_grokking/`](../01_grokking/NOTES.md) and [`04_toroidal_domains/`](../04_toroidal_domains/NOTES.md), native unit-circle ($S^1$) layers lost consistently to two simpler parameter-matched baselines—**but a different baseline won on each task**:

* **Gap 01 (Modular addition & $S_5$):** `quadratic` (300 steps on `add`, 800 on $S_5$) and `cos` (350 steps on `add`) beat `sin` (1,150 steps), `ReLU`, and both $S^1$ models.
* **Gap 04, Task 1 (4-link planar arm, $L = 2$):** `quad_circ` crushed `cos_rand` by **~20×** ($0.13^\circ$ vs. $2.49^\circ$ at 3,000 steps; $0.08^\circ$ vs. $0.76^\circ$ at 9,000 steps).
* **Gap 04, Task 2 (8-oscillator Kuramoto flow, $L = 2$, $T = 1.0$):** `cos_rand` beat `quad_circ` cleanly on all 5 seeds ($4.53^\circ$ vs. $7.39^\circ$ at 3,000 steps; $4.51^\circ$ vs. $6.41^\circ$ at 9,000 steps).

### Proposed Mathematical Mechanism: The $`2^L`$ Harmonic Ceiling
When inputs are encoded on the circle as $`x = [\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]`$, every input feature has Fourier frequency $1$ (degree $1$ in $`e^{\pm i\theta_k}`$):
1. **Pure quadratic layers (`Linear -> x^2`, no LayerNorm)** of depth $L$ compute **exact trigonometric polynomials of total harmonic order $`M \le 2^L`$** ($`M \le 4`$ at $L = 2$; $`M \le 8`$ at $L = 3$).
   * On the 4-link arm, $`\sin(\theta_1 + \theta_2 + \theta_3 + \theta_4)`$ is an **exact degree-4 polynomial** in $`(\cos\theta_k, \sin\theta_k)`$, sitting right inside a 2-layer quadratic network's exact function class—explaining its low error and low variance.
   * Adding `LayerNorm` before `x^2` (`quad_ln`, as in Gap 04) divides by $`\sqrt{\mathrm{Var}(a) + \epsilon}`$, breaking exact finite-degree truncation slightly, *but* leaves the network's dominant inductive bias concentrated below degree $`2^L`$.
2. **Untied cosine layers (`cos_rand`: `Linear -> cos(Wx + b)`)** generate **all harmonic orders $`m = 1, 2, 3, \dots`$ in a single layer** via Jacobi–Anger / Bessel expansions ($`\cos(w\sin\theta) = J_0(w) + 2\sum_{m \ge 1} J_{2m}(w)\cos(2m\theta)`$).
   * When target Fourier energy spills past order $`2^L`$ (such as nested sines in a $T = 1.0$ Kuramoto flow), `quad_plain` hits a hard approximation wall and `quad_ln` degrades, allowing `cos_rand` to cross over and dominate.

**Core Research Question:**  
*On circular inputs $`[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]`$, does target harmonic order $M$ (relative to the polynomial degree ceiling $`2^L`$) cleanly predict the accuracy crossover between quadratic and cosine activations—and how do smooth (`GELU`), piecewise-linear (`ReLU`), and spectral-bias-removing (`Hat`, Hong et al. 2022) activations behave across the same frequency sweep?*

---

## 2. Fairness Rules (Carried Over from Gap 04)

1. **Equal circular I/O:** Every model receives $`[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}] \in \mathbb{R}^{2d}`$ and trains with the same loss (MSE for scalar Fourier targets in Experiment 1; circular cosine loss for Kuramoto flow targets in Experiment 2).
2. **Matched parameter counts:** Within $1\%$ at each depth $L$, counting every trainable parameter (including `LayerNorm` affine parameters).
3. **Interior-verified tuning on separate seeds:** Adaptive lattice tuning over `lr`, `wd`, and `init_scale` on seeds `100, 101` until `interior == True`; evaluation on fresh seeds `0..4`.
4. **Hard-ceiling control:** Include **both** `quad_plain` (no LayerNorm — provably zero expressivity above $`M = 2^L`$) and `quad_ln` (with LayerNorm — matches Gap 04) to separate strict algebraic truncation from LayerNorm smoothing.
5. **Trivial references:** Report constant-mean (Exp. 1) and no-change $`\hat{\boldsymbol{\theta}}(T) = \boldsymbol{\theta}(0)`$ (Exp. 2) baselines alongside every sweep point.

---

## 3. Experimental Suite

### Experiment 1 — Controlled Harmonic-Order Sweep on $`\mathbb{T}^4`$ (Clean Mechanism Test)
Learn scalar target functions of exact total harmonic order $`M \in \lbrace 1, 2, 3, 4, 6, 8, 12 \rbrace`$ on $`\boldsymbol{\theta} \in \mathbb{T}^4`$:

```math
f_M(\boldsymbol{\theta}) = \frac{1}{\sqrt{K}}\sum_{r=1}^{K} c_r \cos\!\left(\mathbf{m}_r \cdot \boldsymbol{\theta} + \phi_r\right), \qquad \Vert\mathbf{m}_r\Vert_1 = M
```

with fixed $K = 8$ randomly drawn integer frequency vectors $`\mathbf{m}_r \in \mathbb{Z}^4`$ of exact $`\ell_1`$ order $M$, random signs/phases $`\phi_r \sim \mathcal{U}[0, 2\pi)`$, and normalized unit variance $`\mathrm{Var}(f_M) = 1`$.
* **Run at two depths:** $L = 2$ (polynomial degree ceiling $`2^2 = 4`$) and $L = 3$ (ceiling $`2^3 = 8`$).
* **Dataset:** $`N_{\text{train}} = 2000`$ uniform samples on $`\mathbb{T}^4`$, $`N_{\text{test}} = 8192`$, evaluated by normalized RMSE (nRMSE; trivial baseline = `1.0`).
* **Diagnostic:** Compute both train and test nRMSE so approximation limits (high train error for `quad_plain` at $`M > 2^L`$) are separated from generalization/overfitting (low train error, high test error for `cos_rand` at low $M$).

### Experiment 2 — Kuramoto-Sakaguchi Flow-Time Sweep on $`\mathbb{T}^8`$ (Real Task Validation)
Reuse the exact frozen 8-oscillator system from [`04_toroidal_domains/`](../04_toroidal_domains/NOTES.md) and sweep integration time:

```math
T \in \lbrace 0.10,\ 0.25,\ 0.50,\ 1.00,\ 2.00 \rbrace
```

at fixed depth $L = 2$ ($`N_{\text{train}} = 1000`$, $`N_{\text{test}} = 4096`$).
* **Spectral energy diagnostic:** Before training any model, estimate each $T$'s Fourier energy fraction lying at harmonic order $`M > 4`$ (via Monte Carlo projection or 1D slice FFTs) to verify that increasing $T$ monotonically pushes energy past the $`2^L = 4`$ boundary.
* **Prediction:** At $T = 0.10$ (near first-order Euler, where $`\sin(\theta_k - \theta_j + \gamma_{jk})`$ is degree $2$ in $`(\cos\theta, \sin\theta)`$), `quad_ln`/`quad_plain` beats `cos_rand`; as $T$ increases toward $1.00\text{–}2.00$, `cos_rand` crosses over and dominates.

### Experiment 3 (Optional Follow-Up) — Even vs. Odd Symmetry & Bias Initialization
Inspired by Gap 01 and **Huang & Li (2025)** (`arXiv:2511.23443`): compare `cos_zero` (small bias near 0, even), `sin_zero` (small bias near 0, odd), and `cos_rand` (uniform phase bias in $[0, 2\pi)$) on $M = 2$ vs. $M = 3$ targets to isolate whether random phase initialization eliminates the even/odd gap observed in Gap 01.

---

## 4. Models Compared

| Model | Hidden Layer | Role |
| :--- | :--- | :--- |
| `quad_plain` | `Linear -> x^2` | Exact degree-$`2^L`$ polynomial ceiling control |
| `quad_ln` | `Linear -> LayerNorm -> x^2` | Gap 04 winner on arm (tests how LayerNorm softens the ceiling) |
| `cos_rand` | `Linear -> cos`, biases $`\sim \mathcal{U}[0, 2\pi)`$ | Periodic activation with arbitrary Bessel harmonics |
| `gelu_circ` | `Linear -> GELU` | Smooth non-periodic Euclidean baseline |
| `relu_circ` | `Linear -> ReLU` | Classic low-frequency spectral-bias baseline |
| `hat_circ` | `Linear -> max(0, 1 - |x|)` | Spectral-bias-removing baseline (Hong et al., 2022) |

*(Note on `hat_circ`: Hong et al. (2022) use the compactly supported Hat / triangle B-spline activation $`\max(0, 1 - |x|)`$; tuning `init_scale` is critical so pre-activations populate the active $[-1, 1]$ support.)*

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means at least **15% lower error** (median over 5 fresh seeds) and a win on at least **4 of 5 paired seeds**.

* **H1 (Low-Order Polynomial Regime, $`M \le 2^L`$):** In Experiment 1 at $L = 2$, `quad_plain` and `quad_ln` are better than `cos_rand`, `gelu_circ`, `relu_circ`, and `hat_circ` for $`M \in \lbrace 2, 4 \rbrace`$.
* **H2 (Hard Crossover Above $`2^L`$):** In Experiment 1 at $L = 2$, `quad_plain` fails to fit $`M \in \lbrace 6, 8 \rbrace`$ (train nRMSE remains high) and `cos_rand` is better than both `quad_plain` and `quad_ln` for $`M \in \lbrace 6, 8 \rbrace`$.
* **H3 (Depth-Shifted Crossover):** Increasing depth from $L = 2$ to $L = 3$ shifts `quad_plain`/`quad_ln`'s advantage upward so that quadratic beats `cos_rand` at $M = 6$ (and/or $M = 8$), whereas `cos_rand` still wins at $M = 12$.
* **H4 (Real-Task Flow-Time Crossover):** In Experiment 2 ($L = 2$), `quad_ln` is better than `cos_rand` at short time $T = 0.10$, while `cos_rand` is better than `quad_ln` at $T \in \lbrace 1.00, 2.00 \rbrace$—reproducing and explaining the Gap 04 Task 1 vs. Task 2 flip within a single dynamical system.

---

## 6. Execution Plan

1. **Read Hong et al. (2022) and Choraria et al. (2022) first** (`papers/hong2022_activation_spectral_bias.pdf`, `papers/choraria2022_polynomial_spectral_bias.pdf`) to verify exact Hat-function parameterization/init and confirm no existing figure already tests the `quad` vs. `cos` degree-$`2^L`$ crossover on $\mathbb{T}^d$.
2. **Build `freq_lib.py` + `test_freq_lib.py`:** Exact harmonic generator $`f_M`$ (unit-tested for exact $\ell_1$ order and unit variance), matched parameter factory for all 6 models, and batched training/tuning engine.
3. **Run Gate (Experiment 1 at $L = 2$, $`M \in \lbrace 2, 4, 6, 8 \rbrace`$):** Verify H1 & H2 first. Only proceed to $L = 3$ (H3) and Experiment 2 (H4) if the $L = 2$ crossover between $M \le 4$ and $M \ge 6$ is clean.
4. **Run Experiment 2 (Kuramoto $T$ sweep) & Experiment 3 (even/odd check):** Measure spectral energy above $M = 4$ vs. $T$, plot the crossover curves, and record results honestly under `## 8. Results`.

---

## 7. Key References

1. **Hong, Q., Siegel, J. W., Tan, Q., & Xu, J. (2022).** *On the Activation Function Dependence of the Spectral Bias of Neural Networks.* [PDF](../papers/hong2022_activation_spectral_bias.pdf) · [arXiv:2208.04924](https://arxiv.org/abs/2208.04924)
2. **Choraria, M., Dadi, L. T., Chrysos, G. G., Mairal, J., & Cevher, V. (2022).** *The Spectral Bias of Polynomial Neural Networks.* [PDF](../papers/choraria2022_polynomial_spectral_bias.pdf) · [arXiv:2202.13473](https://arxiv.org/abs/2202.13473)
3. **Huang, T., & Li, Z. (2025).** *Provable Benefits of Sinusoidal Activation for Modular Addition.* [PDF](../papers/huang2025_sinusoidal_modular_addition.pdf) · [arXiv:2511.23443](https://arxiv.org/abs/2511.23443)
4. **Sitzmann, V., et al. (2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
