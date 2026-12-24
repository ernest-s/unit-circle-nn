# Gap 02 Research Plan: Deep $S^1$ Trainability, Critical Initialization, Toroidal Normalization & Fast Kuramoto Alternatives

**Project Type:** Independent Classical ML Side Project  
**Status:** Planned — Gate Experiment Defined  
**Date:** December 2026

---

## 1. Motivation: Signal Propagation, Phase Collapse & Iterative Oscillator Cost

Across Gaps 01, 04, 05, and 06, all tested networks were shallow ($L = 2$ or $3$ hidden layers). Stacking periodic or unit-circle ($S^1$) layers deeply ($L = 20\text{–}32$ without skip connections) is notoriously fragile (Parascandolo et al., 2017): under naive initialization, deep periodic networks either collapse all inputs onto identical phases (**ordered / phase-collapse regime**) or shatter nearby inputs into uncorrelated high-frequency noise (**chaotic / frequency-explosion regime**).

Meanwhile, recent oscillatory architectures such as **AKOrN** (Miyato et al., ICLR 2025) and **KoPE** (Xiao et al., ICML 2026) stabilize oscillator states by running iterative Kuramoto ODE updates inside each layer—at the cost of $T$ sequential update steps per layer.

### Exact Mean-Field Signal Propagation for Deep $S^1$ Networks
Before training a single model, mean-field theory (Poole et al., 2016; Schoenholz et al., 2017) gives an exact closed-form prediction for a deep feedforward $S^1$ stack without skip connections:

```math
\mathbf{a}^{(\ell+1)} = W^{(\ell)} \mathbf{v}^{(\ell)} + \mathbf{b}^{(\ell)}, \qquad \mathbf{v}^{(\ell)} = \begin{pmatrix}\cos \mathbf{a}^{(\ell)} \\ \sin \mathbf{a}^{(\ell)}\end{pmatrix} \in \mathbb{R}^{2H}, \qquad W^{(\ell)}_{ij} \sim \mathcal{N}\!\left(0, \frac{\sigma_w^2}{2H}\right)
```

1. **Exact unit norm & constant pre-activation variance:** Because $`\cos^2 a_j + \sin^2 a_j = 1`$ for every neuron, $`\frac{1}{2H}\|\mathbf{v}^{(\ell)}\|_2^2 = \frac{1}{2}`$ identically at every depth, so pre-activation variance never explodes or vanishes: $`q^{(\ell+1)} = \frac{\sigma_w^2}{2} + \sigma_b^2`$.
2. **Exact state-independent Jacobian multiplier ($`\chi_1`$):** For a single $S^1$ neuron, $`\Vert d\mathbf{v}_j / da_j \Vert_2^2 = \sin^2 a_j + \cos^2 a_j = 1`$ **identically for every $`a_j \in \mathbb{R}`$** (unlike `tanh`, `ReLU`, or even scalar `cos`, whose derivatives vary with the pre-activation). Summing over $H$ incoming phase units gives the exact layerwise gradient/perturbation multiplier:

```math
\chi_1 = \sum_{j=1}^{H} \frac{\sigma_w^2}{2H}\left(\sin^2 a_j^{(\ell)} + \cos^2 a_j^{(\ell)}\right) = \frac{\sigma_w^2}{2}
```

3. **Exact two-input correlation map (phase collapse vs. frequency explosion):** Let $`c^{(\ell)} = \frac{1}{H}\sum_{j=1}^H \cos(a_j^{(\ell)}(x) - a_j^{(\ell)}(x'))`$ be the cosine similarity between two inputs at layer $\ell$. Because $`\frac{1}{H}\Vert \mathbf{v}^{(\ell)}(x) - \mathbf{v}^{(\ell)}(x') \Vert_2^2 = 2(1 - c^{(\ell)})`$, the Gaussian pre-activation difference has variance $`\sigma_w^2(1 - c^{(\ell)})`$, yielding:

```math
c^{(\ell+1)} = \mathbb{E}\!\left[\cos\big(a^{(\ell+1)}(x) - a^{(\ell+1)}(x')\big)\right] = \exp\!\left(-\chi_1\big(1 - c^{(\ell)}\big)\right), \qquad \chi_1 = \frac{\sigma_w^2}{2}
```

This single equation predicts three sharp regimes:
* **Ordered / Phase Collapse ($`\chi_1 < 1`$, $`\sigma_w < \sqrt{2}`$):** $c = 1$ is globally attracting; all inputs collapse to identical phases exponentially fast and gradients vanish as $`\chi_1^L`$. (Note: standard PyTorch `init = 1.0` uniform weights have $`\sigma_w^2 = 1/3 \implies \chi_1 = 1/6`$, which dies completely by $L = 10$.)
* **Chaotic / Frequency Explosion ($`\chi_1 > 1`$, $`\sigma_w > \sqrt{2}`$):** $c = 1$ is unstable; nearby inputs decorrelate to $c^* < 1$ and gradients explode as $`\chi_1^L`$.
* **Criticality / Edge of Chaos ($`\chi_1 = 1`$, $`\sigma_w = \sqrt{2}`$):** $`W_{ij} \sim \mathcal{N}(0, 1/H)`$ (or $`\mathcal{U}[-\sqrt{3/H}, \sqrt{3/H}]`$) places the network at exact criticality with polynomial correlation decay $`1 - c^{(\ell)} \sim 2/\ell`$ and unit expected gradient norm at any depth—matching SIREN's hidden-layer scaling (Sitzmann et al., 2020) for scalar sine, but with zero state-dependent derivative variance.

### Three Confounders That Must Be Controlled Upfront
1. **Critical init alone vs. Toroidal Normalization:** Does controlling the within-layer Kuramoto order parameter $`R = \vert \frac{1}{H}\sum_j e^{i a_j} \vert`$ (re-centering the circular mean phase and/or scaling pre-activation phase spread) add **anything** beyond critical initialization ($`\sigma_w = \sqrt{2}`$) or standard pre-activation `LayerNorm`?
2. **Scalar `cos` and Euclidean controls:** Critical `ReLU` (He init, $`\sigma_w = \sqrt{2}`$), critical `cos` (SIREN init, $`\sigma_w = \sqrt{2}`$), and `LayerNorm`-stabilized `GELU`/`ReLU` also sit at or near criticality. Deep trainability of `s1` is only interesting beyond theory if `s1` (with critical init or Toroidal Norm) matches or beats those baselines at depth $L = 20$ without skip connections.
3. **Skip connections hide depth pathology:** Adding standard residual skip connections makes almost any 20-layer network trainable on Fashion-MNIST. The Gate therefore tests **plain 20-layer feedforward stacks without skip connections** first (with an $L = 20$ residual network and $L = 3$ shallow MLP reported as references), and defers the iterative Kuramoto (AKOrN) comparison to Step 4 only if deep feedforward $S^1$ proves genuinely competitive.

**Core Research Question:** Does exact critical initialization ($`\chi_1 = 1`$) and/or **Toroidal Normalization** make 20-layer skip-free $S^1$ networks trainable without phase collapse or frequency explosion—and do they outperform parameter-matched 20-layer `cos`, `ReLU`, `GELU`, and `tanh` networks (with critical init or `LayerNorm`)?

---

## 2. Fairness Rules (Carried Over from Gaps 04–06)

1. **Matched parameter counts (within 1%):** At depth $L = 20$ on Fashion-MNIST (`784 -> H -> ... -> H -> 10`), match total trainable parameters across all models, including `LayerNorm` and `ToroidalNorm` affine parameters. Because `s1` outputs $`2H_s`$ channels per hidden layer, its width $`H_s`$ is reduced by roughly $`1/\sqrt{2}`$ (e.g., baseline $H = 128 \implies$ ~413K params; `s1` width $`H_s \approx 93 \implies$` ~413K params).
2. **Strict skip-free isolation in the gate:** No residual shortcuts in the primary $L = 20$ models, so signal propagation genuinely depends on the activation, initialization, and normalization. Include a shallow $L = 3$ `relu` and an $L = 20$ `gelu_res` as reference anchors only.
3. **Interior-verified tuning on separate seeds:** Tune `lr` and `wd` (and `init_scale` for non-critical baselines, or perturbation around $\sigma_w = \sqrt{2}$ for critical models—explicitly logging whether tuned `init_scale` stays near $\sqrt{2}$!) on validation seeds `100, 101` until `interior == True`; evaluate on fresh seeds `0..4`. Never read test data during tuning.
4. **Separate theory check from accuracy gate:** Measure forward correlation $`c^{(\ell)}`$, Kuramoto order parameter $`R^{(\ell)}`$, and backward gradient norm ratio $`\Vert \nabla_{\mathbf{a}^{(1)}} \mathcal{L} \Vert / \Vert \nabla_{\mathbf{a}^{(L)}} \mathcal{L} \Vert`$ at initialization *and* during training so any accuracy failure can be diagnosed immediately.
5. **Fixed training budget:** Same 55k / 5k / 10k Fashion-MNIST split as Gap 05, AdamW with cosine decay, 25 epochs, batch size 256, weight decay on weight matrices only. Diverged / NaN runs count as 10% (chance) accuracy.

---

## 3. Experimental Suite

### Experiment 1 (Gate — Mechanism + Deep Trainability at $L = 20$, Skip-Free)
**Part 1A — Analytical Mean-Field Verification (at init, zero training, ~1 minute):**
* Sweep depth $`L \in \lbrace 1, 2, \dots, 32 \rbrace`$ and weight scale $`\sigma_w \in \lbrace 0.8, 1.1, \sqrt{2}, 1.8, 2.5 \rbrace`$ at width $H = 256$ for `s1` and `cos` on real Fashion-MNIST input pairs.
* Verify empirical $`c^{(\ell)}`$ against the closed-form recurrence $`c^{(\ell+1)} = \exp(-(\sigma_w^2/2)(1 - c^{(\ell)}))`$, verify backward gradient norm scaling $`\chi_1^L`$, and measure within-layer Kuramoto order parameter $`R^{(\ell)}`$.

**Part 1B — 20-Layer Skip-Free Trainability Gate on Fashion-MNIST (~1.5–2 hours on Apple M1):**
* Train 20-layer skip-free MLPs (`L = 20`, ~413K params, 25 epochs) across 8 models (see Section 4) on 5 fresh seeds.
* **Diagnostics logged at epochs 0, 1, 5, 25:** per-layer $`c^{(\ell)}`$, $`R^{(\ell)}`$, gradient norm ratio layer 1 / layer 20, train accuracy, and test accuracy.
* **Secondary depth stress test (same script, 3 seeds):** Check whether the winning critical/normalized `s1` and best baseline still train at $L = 32$ without skip connections.

### Experiment 2 (Step 4 — Only if Gate Passes): Feedforward $S^1$ vs. Iterative Kuramoto (AKOrN)
If deep feedforward $S^1$ (or Toroidal Norm) passes the gate, test the second half of the Gap 02 hypothesis on a compact benchmark where iterative Kuramoto synchronization is known to matter (Miyato et al., 2025):
* **Task:** **4×4 Mini-Sudoku constraint satisfaction** (or **corrupted/noisy Fashion-MNIST-C** robustness, matching AKOrN's CIFAR-10-C evaluation at M1 scale).
* **Comparison:** Parameter-matched deep feedforward `s1` stack ($L$ layers, 1 forward step/layer) vs. shallow **AKOrN-style iterative Kuramoto network** ($T \in \lbrace 4, 8, 16 \rbrace$ Euler steps per block) vs. `cos_ln` and `gelu_res`, measuring both **test accuracy** and **wall-clock inference latency / FLOPs**.
* Details (exact dataset size, Sudoku board split, AKOrN $N$-dim sphere update, and pass/fail margins) will be fixed in a pre-registered addendum before running Step 4.

---

## 4. Models Compared (Gate: $L = 20$, Skip-Free, ~413K Params)

| Model | Hidden Layer | Init / Norm | Role | Stage |
| :--- | :--- | :--- | :--- | :---: |
| **`s1_naive`** | `Linear -> [cos, sin]` | Default PyTorch uniform (`init = 1`, $`\chi_1 \approx 1/6`$) | Collapse sanity check (expected to fail) | Gate |
| **`s1_crit`** | `Linear -> [cos, sin]` | Critical $`\sigma_w = \sqrt{2}`$ ($`\chi_1 = 1`$), uniform random phase bias | Mean-field critical $S^1$ | Gate |
| **`s1_tnorm`** | `Linear -> ToroidalNorm -> [cos, sin]` | Critical init + phase centering & spread control | Proposed Toroidal Norm | Gate |
| **`s1_ln`** | `Linear -> LayerNorm -> [cos, sin]` | Critical init + standard `LayerNorm` on pre-activation phases | Ablation: `ToroidalNorm` vs. `LayerNorm` | Gate |
| **`cos_crit`** | `Linear -> cos` | SIREN/critical $`\sigma_w = \sqrt{2}`$, random phase bias | Scalar periodic control (no 2D tax) | Gate |
| **`cos_ln`** | `Linear -> LayerNorm -> cos` | Critical init + standard `LayerNorm` | Normalized scalar periodic control | Gate |
| **`relu_he`** | `Linear -> ReLU` | He init ($`\sigma_w = \sqrt{2}`$, $`\chi_1 = 1`$) | Critical Euclidean baseline | Gate |
| **`relu_ln`** | `Linear -> LayerNorm -> ReLU` | He init + standard `LayerNorm` | Normalized Euclidean baseline | Gate |
| **`gelu_ln`** | `Linear -> LayerNorm -> GELU` | Standard `LayerNorm` + `GELU` | Modern smooth Euclidean baseline | Gate |
| *Refs (not in gate)* | `L=3 relu` and `L=20 gelu_res` | Standard | Ceiling anchors for Fashion-MNIST | Gate |

**Exact definition of `ToroidalNorm(a)` (differentiable, singularity-free):**
Given pre-activation phases $`\mathbf{a} \in \mathbb{R}^H`$ for a single sample, compute the circular mean $`\bar{\theta} = \operatorname{atan2}(\sum_j \sin a_j, \sum_j \cos a_j)`$ and Kuramoto order parameter $`R = \frac{1}{H}\sqrt{(\sum_j \cos a_j)^2 + (\sum_j \sin a_j)^2} \in [0, 1]`$:
1. **Center on the circle:** $`\tilde{a}_j = a_j - \bar{\theta}`$ (removes coherent global phase drift without Euclidean wrap discontinuities; if $R < 10^{-6}$, skip centering smoothly via $`a_j - \frac{R}{R + \epsilon}\bar{\theta}`$).
2. **Control phase spread (variance / circular dispersion):** scale by a learnable gain $`\gamma`$ normalized by the circular standard deviation proxy $`\sigma_{\text{circ}} = \sqrt{-2\ln(\max(R, e^{-2})) + \epsilon}`$ (or directly by pre-activation RMS, compared cleanly against `s1_ln` which uses standard Euclidean `LayerNorm` on $`\mathbf{a}`$!).
*Note the built-in falsification:* comparing `s1_tnorm` head-to-head against `s1_ln` tests directly whether circle-aware normalization beats plain `LayerNorm` on the pre-activation angles.

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means **at least +0.50 percentage points** higher median test accuracy across 5 fresh seeds **and** a win on **at least 4 of 5 paired seeds** (same Fashion-MNIST threshold as Gap 05).

### Primary (these decide the gate)
* **P1 (Mechanism & Trainability):**
  1. At initialization ($L = 1\dots 32$), empirical `s1_crit` correlation $`c^{(\ell)}`$ matches the closed-form map $`\exp(-(1 - c^{(\ell-1)}))`$ within 0.03 MAE, and its layer-1/layer-20 gradient norm ratio stays within $`[0.2, 5.0]`$ (while `s1_naive` collapses below $`10^{-4}`$ and fails to train above 20% accuracy).
  2. At $L = 20$ skip-free on Fashion-MNIST, `s1_crit` or `s1_tnorm` trains reliably (median test accuracy **within 1.5 pp** of the $L = 3$ `relu` anchor, ~88.5%+).
* **P2 (Advantage over controls at $L = 20$, skip-free):**
  * **P2a (Toroidal Norm vs. baselines):** `s1_tnorm` is **better** (+0.50 pp, 4/5 seeds) than **both** `s1_crit` (proving Toroidal Norm adds value over critical init) **and** `s1_ln` (proving circular normalization beats standard `LayerNorm`).
  * **P2b ($S^1$ vs. scalar baselines):** The best $S^1$ model (`s1_crit`, `s1_tnorm`, or `s1_ln`) is **better** than or statistically tied with (not worse by more than 0.50 pp than) the best of `cos_crit`, `cos_ln`, `relu_he`, `relu_ln`, and `gelu_ln`—and beats `cos_crit`/`cos_ln` if claiming an $S^1$-specific win.

### Secondary (reported, do not decide the gate)
* **H1 (Lower gradient variance than scalar `cos`):** At init ($L = 20$), `s1_crit` has lower run-to-run and batch-to-batch log-gradient-norm variance than `cos_crit` because $`\Vert d\mathbf{v}/da \Vert^2 = 1`$ is constant rather than fluctuating as $`\sin^2 a`$.
* **H2 (Depth $L = 32$ stress test):** Report whether `s1_crit` / `s1_tnorm` continues training at $L = 32$ skip-free and how it compares to `cos_crit` and `relu_he`.
* **H3 (Training dynamics of $R$):** Track whether the Kuramoto order parameter $`R^{(\ell)}`$ actually drifts upward (phase collapse) during training in `s1_crit`, or stays near $`1/\sqrt{H}`$ without normalization.

### Gate Decision Rule (fixed before any evaluation run)

| P1 (Trainability) | P2a (`ToroidalNorm`) | P2b ($S^1$ competitive vs. `cos`/`ReLU`/`GELU`) | Conclusion | Next |
| :---: | :---: | :---: | :--- | :--- |
| Pass | Pass | Pass | Strong positive: critical init + Toroidal Norm gives a real deep-$S^1$ win | Proceed to Step 4 (AKOrN comparison) |
| Pass | Fail | Pass | Critical init / standard `LayerNorm` suffices; Toroidal Norm is unnecessary | Optionally run Step 4 with `s1_crit` / `s1_ln` |
| Pass | Any | Fail (loses to `cos` / `ReLU` / `GELU`) | Theory confirmed (deep $S^1$ trains cleanly), but no practical advantage over baselines | Stop and write up as mixed/negative |
| Fail | — | — | Mean-field critical init fails to make $L=20$ $S^1$ trainable | Stop and diagnose/write up as negative |

---

## 6. Execution Plan

1. **Read prior art first:** Check **Sitzmann et al. (2020)** (`../papers/sitzmann2020_siren.pdf`, Section 3.2 & Supplement on deep sine init), **Poole et al. (2016)** (`../papers/poole2016_transient_chaos.pdf`), **Schoenholz et al. (2017)** (`../papers/schoenholz2017_deep_information_propagation.pdf`), **Parascandolo et al. (2017)**, and **Miyato et al. (2025)** (`../papers/miyato2025_akorn.pdf`). Confirm whether the exact $S^1$ correlation map $`c^{(\ell+1)} = \exp(-(\sigma_w^2/2)(1 - c^{(\ell)}))`$ or Toroidal Normalization already appears in these papers.
2. **Build `deep_s1_lib.py` + `test_deep_s1_lib.py`:**
   * Reuse the Fashion-MNIST loader and batched AdamW training engine from Gap 05 (`05_phase_quantization/quant_lib.py`).
   * Unit tests:
     * Verify `s1_crit` init variance and exact unit-norm layer output ($`\frac{1}{2H}\Vert\mathbf{v}^{(\ell)}\Vert^2 = \frac{1}{2}`$).
     * Verify `ToroidalNorm` is smooth and finite when $`R \to 0`$ (uniformly spaced phases around the circle) and when $`R \to 1`$ (identical phases).
     * Verify parameter counts match within 1% across all $L = 20$ models.
     * Verify batched runs match independent `torch.optim.AdamW` runs and tuning never reads test data.
3. **Run Experiment 1A (mean-field curves at init, ~1 min) and Experiment 1B (Gate at $L = 20$, ~1.5–2 hours on Apple M1):**
   * Save raw CSVs/JSONs to `results/` and summarize in `gate_experiments.ipynb`.
   * Apply the Gate Decision Rule without moving the goalposts.
4. **If the gate passes:** Pre-register and run Experiment 2 (feedforward $S^1$ vs. iterative AKOrN).

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Poole, B., Lahiri, S., Raghu, M., Sohl-Dickstein, J., & Ganguli, S. (2016).** *Exponential expressivity in deep neural networks through transient chaos.* **NeurIPS 2016**. [PDF](../papers/poole2016_transient_chaos.pdf) · [arXiv:1606.05340](https://arxiv.org/abs/1606.05340)
2. **Schoenholz, S. S., Gilmer, J., Ganguli, S., & Sohl-Dickstein, J. (2017).** *Deep Information Propagation.* **ICLR 2017**. [PDF](../papers/schoenholz2017_deep_information_propagation.pdf) · [arXiv:1611.01232](https://arxiv.org/abs/1611.01232)
3. **Parascandolo, G., Huttunen, H., & Virtanen, T. (2017).** *Taming the waves: sine as activation function in deep neural networks.* **ICLR 2017 submission** (OpenReview).
4. **Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., & Wetzstein, G. (2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
5. **Miyato, T., Löwe, S., Geiger, A., & Welling, M. (2025).** *Artificial Kuramoto Oscillatory Neurons (AKOrN).* **ICLR 2025 Oral**. [PDF](../papers/miyato2025_akorn.pdf) · [arXiv:2410.13821](https://arxiv.org/abs/2410.13821)
6. **Xiao, W., Wang, Y., Han, J., Shan, S., & Li, Y. (2026).** *Kuramoto Oscillatory Phase Encoding (KoPE).* **ICML 2026**. [PDF](../papers/xiao2026_kope.pdf) · [arXiv:2604.07904](https://arxiv.org/abs/2604.07904)

---

## 8. Results

*Pending execution of Step 1 (prior-art check) and Step 3 (Gate).*
