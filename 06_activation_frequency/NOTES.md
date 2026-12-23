# Gap 06 Research Plan: Activation Spectral Bias and the $`2^L`$ Harmonic Crossover (Quadratic vs. Cosine on Circular Inputs)

**Project Type:** Independent Classical ML Side Project  
**Status:** Active: gate passed, step 4 not started, see [Results](#8-results)  
**Date:** December 2026

---

## 1. Motivation: Explaining the Gap 01 & Gap 04 Crossover

Across [`01_grokking/`](../01_grokking/NOTES.md) and [`04_toroidal_domains/`](../04_toroidal_domains/NOTES.md), the best model was always one of two simpler parameter-matched baselines, not a unit-circle ($S^1$) model—**but a different baseline won on each Gap 04 task**:

* **Gap 01 (Modular addition & $S_5$):** `quadratic` (300 steps on `add`, 800 on $S_5$) and `cos` (350 steps on `add`) beat `sin` (1,150 steps), `ReLU`, and both $S^1$ models.
* **Gap 04, Task 1 (4-link planar arm, $L = 2$):** `quad_circ` beat `cos_rand` by about **20×** at 3,000 steps ($0.13^\circ$ vs. $2.49^\circ$) and about **10×** at 9,000 steps ($0.08^\circ$ vs. $0.76^\circ$).
* **Gap 04, Task 2 (8-oscillator Kuramoto flow, $L = 2$, $T = 1.0$):** `cos_rand` beat `quad_circ` cleanly on all 5 seeds ($4.53^\circ$ vs. $7.39^\circ$ at 3,000 steps; $4.51^\circ$ vs. $6.41^\circ$ at 9,000 steps).

### Proposed Mathematical Mechanism: The $`2^L`$ Harmonic Ceiling
When inputs are encoded on the circle as $`x = [\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]`$, every input feature has Fourier frequency $1$ (degree $1$ in $`e^{\pm i\theta_k}`$):
1. **Pure quadratic layers (`Linear -> x^2`, no LayerNorm)** of depth $L$ compute **exact trigonometric polynomials of total harmonic order $`M \le 2^L`$** ($`M \le 4`$ at $L = 2$; $`M \le 8`$ at $L = 3$).
   * On the 4-link arm, $`\sin(\theta_1 + \theta_2 + \theta_3 + \theta_4)`$ is an **exact degree-4 polynomial** in $`(\cos\theta_k, \sin\theta_k)`$, inside a 2-layer quadratic network's exact function class. This may explain its low error and low variance.
   * Adding `LayerNorm` before `x^2` (`quad_ln`, as in Gap 04) divides by $`\sqrt{\mathrm{Var}(a) + \epsilon}`$, which is not a polynomial operation. `quad_ln` therefore has **no hard ceiling**. Whether it still favors orders up to $`2^L`$ is an empirical question.
2. **Untied cosine layers (`cos_rand`: `Linear -> cos(Wx + b)`)** generate **all harmonic orders $`m = 1, 2, 3, \dots`$ in a single layer** via Jacobi–Anger / Bessel expansions ($`\cos(w\sin\theta) = J_0(w) + 2\sum_{m \ge 1} J_{2m}(w)\cos(2m\theta)`$).
   * When target Fourier energy spills past order $`2^L`$ (such as nested sines in a $T = 1.0$ Kuramoto flow), a `quad_plain` network with a **linear readout** hits a hard approximation wall, while `cos_rand` can still improve.
3. **The normalized 2D readout used for angles (Gap 04 and Experiment 2) also adds higher harmonics**, because it divides by a vector's length. The ceiling is exact only in Experiment 1, so Experiment 2 tests the trend, not the wall.

The degree limit itself is basic algebra, not a finding. The open question is whether it predicts which trained network wins.

**Core Research Question:** On circular inputs $`[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]`$, does target harmonic order $M$, relative to the ceiling $`2^L`$, predict the accuracy crossover between quadratic and cosine activations? If so, how do `GELU`, `ReLU` and `Hat` (Hong et al., 2022) behave across the same sweep?

### What Was Known Before This Plan
* **Gap 04:** `cos_rand` beats `quad_circ` at $T = 1$, so that result does not count as a prediction here.
* **Pilot:** one seed (tuning seed `100`), $L = 2$, width 140, $`N_{\text{train}} = 2000`$, 3,000 steps, best of six settings by test error. A test nRMSE of 1 means nothing was learned.

| Order $M$ | `quad_plain` | `cos_rand` |
| :---: | :---: | :---: |
| 4 | 0.001 | 0.037 |
| 5 | 1.00 | 0.26 |
| 6 | not run | 0.58 |
| 8 | not run | 1.23 |

At $M = 8$, `cos_rand` memorized the training data (train nRMSE about 0.01) and did worse than predicting the mean. The gate therefore stops at $M = 6$.

---

## 2. Fairness Rules (Carried Over from Gap 04)

1. **Equal circular I/O:** Every model receives $`[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}] \in \mathbb{R}^{2d}`$ and trains with the same loss (MSE for scalar Fourier targets in Experiment 1; circular cosine loss for Kuramoto flow targets in Experiment 2).
2. **Matched parameter counts:** Within $1\%$ at each depth $L$, counting every trainable parameter (including `LayerNorm` affine parameters).
3. **Interior-verified tuning on separate seeds:** Adaptive lattice tuning over `lr`, `wd`, and `init_scale` on seeds `100, 101` until `interior == True`; evaluation on fresh seeds `0..4`.
4. **Hard-ceiling control:** Include **both** `quad_plain` (no LayerNorm — provably zero expressivity above $`M = 2^L`$) and `quad_ln` (with LayerNorm — matches Gap 04) to separate strict algebraic truncation from LayerNorm smoothing.
5. **Trivial references:** Report constant-mean (Exp. 1) and no-change $`\hat{\boldsymbol{\theta}}(T) = \boldsymbol{\theta}(0)`$ (Exp. 2) baselines alongside every sweep point.
6. **Training as in Gap 04:** full-batch AdamW, 3,000 steps with cosine decay, weight decay on weight matrices only, error reported at the final step. Runs that diverge count as infinite error.

---

## 3. Experimental Suite

### Experiment 1 — Controlled Harmonic-Order Sweep on $`\mathbb{T}^4`$ (Clean Mechanism Test)
Learn scalar targets of exact total harmonic order $M$ on $`\boldsymbol{\theta} \in \mathbb{T}^4`$, with a linear readout:

```math
f_M(\boldsymbol{\theta}) = \sqrt{\frac{2}{K}}\sum_{r=1}^{K} \cos\left(\mathbf{m}_r \cdot \boldsymbol{\theta} + \phi_r\right), \qquad \Vert\mathbf{m}_r\Vert_1 = M
```

* **Frequencies:** $K = 8$ integer vectors $`\mathbf{m}_r \in \mathbb{Z}^4`$, all distinct and with no vector the negative of another. Phases are $`\phi_r \sim \mathcal{U}[0, 2\pi)`$. Together with the $`\sqrt{2/K}`$ factor, this gives exactly unit variance.
* **A new target per seed:** each seed draws its own frequencies, phases and data, shared by all models.
* **Orders:** $`M \in \lbrace 2, 4, 5, 6 \rbrace`$. ($M = 1$ is impossible with $K = 8$, because only 4 distinct frequencies exist.)
* **Depth:** $L = 2$, where the ceiling is $`2^2 = 4`$.
* **Data:** $`N_{\text{train}} = 2000`$ and $`N_{\text{test}} = 8192`$ uniform samples. The error is normalized RMSE (nRMSE), so predicting the mean scores `1.0`.
* **Diagnostic:** Report train and test nRMSE. Trigonometric polynomials of order up to 4 on $`\mathbb{T}^4`$ have only 321 free coefficients, so at $L = 2$ `quad_plain` cannot memorize 2,000 examples, and high *training* error at $M > 4$ also shows the ceiling.

**Deeper networks (only after the gate):** at $L = 3$ the ceiling is $`2^3 = 8`$, but order-8 polynomials have 3,649 coefficients. `quad_plain` could then memorize 2,000 examples, so only test error is informative. High orders are also hard for every model to learn. First find, on tuning seeds, a data size at which `cos_rand` reaches a test nRMSE below 0.5 at $M = 9$. If none is practical, drop H3.

### Experiment 2 — Kuramoto-Sakaguchi Flow-Time Sweep on $`\mathbb{T}^8`$ (Trend Test on a Real Task)
Reuse the exact frozen 8-oscillator system from [`04_toroidal_domains/`](../04_toroidal_domains/NOTES.md) and sweep integration time at depth $L = 2$ ($`N_{\text{train}} = 1000`$, $`N_{\text{test}} = 4096`$).

Longer runs do push energy to higher orders. This was measured on the targets alone, before training any model:

| $T$ | Median movement | Energy above order 2 | Energy above order 4 |
| :---: | :---: | :---: | :---: |
| 0.10 | 4° | 0.1% | 0.00% |
| 0.25 | 9° | 0.7% | 0.02% |
| 0.50 | 19° | 2.6% | 0.2% |
| 1.00 | 37° | 7.2% | 1.5% |
| 2.00 | 66° | 14.2% | 4.7% |

(Average Fourier energy of the output unit vectors along closed paths where all eight inputs turn once, each in a random direction.)

* **Limits of this test:** $T$ also changes how far the angles move and how hard the task is, and the normalized readout has no exact ceiling. This experiment can support the mechanism, but not prove it.
* **Reuse:** `gelu_circ`, `quad_ln` (called `quad_circ` in Gap 04) and `cos_rand` at $T = 1$ come from Gap 04.

### Experiment 3 (Optional Follow-Up) — Even vs. Odd Symmetry & Bias Initialization
Inspired by Gap 01 and Huang & Li (2025): compare `cos_zero` (small bias near 0, even), `sin_zero` (small bias near 0, odd), and `cos_rand` (uniform random phases) on $M = 2$ vs. $M = 3$ targets to isolate whether random phase initialization eliminates the even/odd gap observed in Gap 01.

---

## 4. Models Compared

| Model | Hidden Layer | Role | Stage |
| :--- | :--- | :--- | :---: |
| **`quad_plain`** | `Linear -> x^2` | Exact degree-$`2^L`$ ceiling | Gate |
| **`cos_rand`** | `Linear -> cos`, biases $`\sim \mathcal{U}[0, 2\pi)`$ | Periodic, no ceiling | Gate |
| `quad_ln` | `Linear -> LayerNorm -> x^2` | Gap 04 winner on the arm, no hard ceiling | Gate |
| `gelu_circ` | `Linear -> GELU` | Smooth non-periodic baseline | Gate |
| `relu_circ` | `Linear -> ReLU` | Classic low-frequency spectral-bias baseline | Later |
| `hat_circ` | `Linear -> Hat` | Reduced spectral bias (Hong et al., 2022) | Later |

**Hat definition:** as in Hong et al. (2022), $`\mathrm{Hat}(x) = \max(0, 1 - \vert x - 1 \vert)`$, which is nonzero only between 0 and 2 and peaks at $x = 1$. Units outside that range get no gradient, so tuning `init_scale` matters.

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means at least **15% lower test error** (median over 5 fresh seeds) and a win on at least **4 of 5 paired seeds**. If both medians are below 0.001 nRMSE (Exp. 1) or 0.05° (Exp. 2), count it as a tie, because float32 precision may limit the result.

### Primary (these decide the gate)
Experiment 1 at $L = 2$, `quad_plain` against `cos_rand`:
* **P1 (at the ceiling):** `quad_plain` is better at $M = 4$.
* **P2 (just above it):** `cos_rand` is better at $M = 5$.

**Implementation check:** `quad_plain` must score a test nRMSE of about 1 or higher at $M = 5$ and $M = 6$. A median below 0.95 means there is a bug, so stop and fix it.

### Secondary (reported, but do not decide the gate)
* **H1:** `quad_plain` is also better than `gelu_circ` at $M = 4$, and better than `cos_rand` at $M = 2$.
* **H2:** `cos_rand` is also better than `quad_plain` at $M = 6$.
* **H3 (deeper networks, only if a workable data size is found):** at $L = 3$, `quad_plain` is better than `cos_rand` at $M = 5$ and $M = 8$, while `cos_rand` is better at $M = 9$.
* **H4 (flow time):** in Experiment 2, `quad_ln` is better than `cos_rand` at $T = 0.10$, and `cos_rand` is better at $T = 2$.
* **Exploratory, no prediction:** `quad_ln` in Experiment 1, `quad_plain` in Experiment 2, `relu_circ` and `hat_circ`.

### Gate Decision Rule (fixed before any evaluation run)

| P1 | P2 | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Pass | The ceiling predicts the winner in this setting | Continue to step 4 |
| Pass | Fail | Quadratic wins below the ceiling, but `cos` cannot use its advantage above it at this data size | Stop and write up as partial |
| Fail | Pass | The ceiling limits quadratic, but does not make it the best choice below it | Stop and write up as partial |
| Fail | Fail | Not supported | Stop and write up as negative |

---

## 6. Execution Plan

1. **Read Hong et al. (2022) and Choraria et al. (2022) first** (`papers/hong2022_activation_spectral_bias.pdf`, `papers/choraria2022_polynomial_spectral_bias.pdf`). Check whether either already compares quadratic and cosine networks across the $`2^L`$ boundary.
2. **Build `freq_lib.py` + `test_freq_lib.py`:** target generator (tested for exact order, distinct frequencies and unit variance), matched model factory, and the Gap 04 training and tuning engine. Test that `quad_plain` outputs contain no harmonics above $`2^L`$.
3. **Run the gate:** four models at $`M \in \lbrace 2, 4, 5, 6 \rbrace`$, $L = 2$. About 2 hours on an Apple M1. Apply the decision rule.
4. **If the gate passes:** run Experiment 2 with the gate models, then add `relu_circ` and `hat_circ` to Experiment 1. About 3 more hours.
5. **Then, optionally:** the data-size search and H3, and Experiment 3. Fix the details of each before running it.

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Hong, Q., Siegel, J. W., Tan, Q., & Xu, J. (2022).** *On the Activation Function Dependence of the Spectral Bias of Neural Networks.* [PDF](../papers/hong2022_activation_spectral_bias.pdf) · [arXiv:2208.04924](https://arxiv.org/abs/2208.04924)
2. **Choraria, M., Dadi, L. T., Chrysos, G. G., Mairal, J., & Cevher, V. (2022).** *The Spectral Bias of Polynomial Neural Networks.* [PDF](../papers/choraria2022_polynomial_spectral_bias.pdf) · [arXiv:2202.13473](https://arxiv.org/abs/2202.13473)
3. **Huang, T., & Li, Z. (2025).** *Provable Benefits of Sinusoidal Activation for Modular Addition.* [PDF](../papers/huang2025_sinusoidal_modular_addition.pdf) · [arXiv:2511.23443](https://arxiv.org/abs/2511.23443)
4. **Sitzmann, V., et al. (2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)

---

## 8. Results

### Gate (December 2026)

**P1 and P2 both pass, so the decision rule says: the ceiling predicts the winner in this setting, continue to step 4.** Full details are in [`gate_experiments.ipynb`](gate_experiments.ipynb), with raw data in [`results/`](results/).

Median test nRMSE over 5 seeds (predicting the mean scores 1), with training error in brackets:

| Model | $M = 2$ | $M = 4$ | $M = 5$ | $M = 6$ |
| :--- | :---: | :---: | :---: | :---: |
| `quad_plain` | **0.0001** (0.0001) | **0.000002** (0.000002) | 1.00 (1.00) | 1.00 (1.00) |
| `quad_ln` | 0.0005 (0.0004) | 0.0018 (0.0009) | 0.43 (0.21) | 0.80 (0.37) |
| `cos_rand` | 0.0042 (0.0031) | 0.060 (0.022) | 0.27 (0.024) | **0.34** (0.11) |
| `gelu_circ` | 0.0020 (0.0016) | 0.045 (0.017) | **0.19** (0.017) | 0.39 (0.021) |

* **P1 (at the ceiling): pass.** At $M = 4$, `quad_plain` beats `cos_rand` on 5/5 seeds.
* **P2 (just above it): pass.** At $M = 5$, `cos_rand` beats `quad_plain` on 5/5 seeds, with 73% lower error.
* **Implementation check: pass.** `quad_plain` scores 1.00 at $M = 5$ and $M = 6$. Its tuned settings there use very strong weight decay, because the best it can do is predict the mean.
* **H1 and H2: supported,** each comparison on 5/5 seeds.
* **H3 and H4: not tested yet.**

**Exploratory observations (not predicted):**
* **Cosine is not special above the ceiling.** `gelu_circ` is better than `cos_rand` at $M = 2$, 4 and 5. At $M = 6$ neither is better (`gelu_circ` wins 2/5 seeds). The result is about where quadratic networks stop working, not about an advantage of periodic activations.
* **LayerNorm softens the ceiling but does not remove its effect.** `quad_ln` beats `cos_rand` at $M = 2$ and 4 and loses on every seed at $M = 5$ and 6, so it switches at the same place.
* **No model learns the targets well above the ceiling.** `cos_rand` and `gelu_circ` fit the training data at $M = 5$ far better than the test data, so 2,000 examples may be too few.

**Limits:** one synthetic task, one depth, one model size, one training-set size and 5 seeds. The failure of `quad_plain` above order 4 is guaranteed by algebra, and the pilot had already suggested both primary outcomes, so this is a confirmation rather than a surprise. With only $L = 2$ tested, the switch is shown at order 4, not as a general $`2^L`$ rule.

**Open item from step 1:** the two papers were only searched by keyword, which found no quadratic-against-cosine comparison. They still need a full read before claiming novelty.
