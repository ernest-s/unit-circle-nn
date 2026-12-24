# Gap 06 Research Plan: Activation Spectral Bias and the $`2^L`$ Harmonic Crossover (Quadratic vs. Cosine on Circular Inputs)

**Project Type:** Independent Classical ML Side Project  
**Status:** Gate passed, but the ceiling did not predict the winner on the oscillator flow (H4 failed), see [Results](#8-results)  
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
| 0.10 | 4° | 0.26% | 0.002% |
| 0.25 | 9° | 1.5% | 0.06% |
| 0.50 | 19° | 5.3% | 0.7% |
| 1.00 | 37° | 14.1% | 4.3% |
| 2.00 | 66° | 27.0% | 13.0% |

(Share of the output unit vectors' energy left after a least-squares fit of every trigonometric term up to that order, from 16,000 samples.)

**Corrected before running Experiment 2:** an earlier version of this table measured energy along paths where all angles turn by ±1. That undercounts high orders, because terms partly cancel along such paths (it gave 1.5% instead of 4.3% above order 4 at $T = 1$). The energy also sits only in odd orders. Turning all inputs by the same angle turns all outputs by that angle, which rules out even orders.

**A second possible cause, noted before running (exploratory):** on $`\mathbb{T}^8`$ there are 145 trigonometric terms up to order 2 but 3,649 up to order 4, more than the 1,000 training examples. Quadratic networks could therefore lose their advantage below the ceiling because they lack data, not because of the ceiling. If `cos_rand` already wins at $T = 0.25$ or $0.5$, where little energy is above order 4, that would point this way. It would not prove it: only changing the number of training examples would separate the two causes.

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

1. **Read Hong et al. (2022) and Choraria et al. (2022) first** (`../papers/hong2022_activation_spectral_bias.pdf`, `../papers/choraria2022_polynomial_spectral_bias.pdf`). Check whether either already compares quadratic and cosine networks across the $`2^L`$ boundary.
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
* **H3: not tested.** H4 is covered below.

**Exploratory observations (not predicted):**
* **Cosine is not special above the ceiling.** `gelu_circ` is better than `cos_rand` at $M = 2$, 4 and 5. At $M = 6$ neither is better (`gelu_circ` wins 2/5 seeds). The result is about where quadratic networks stop working, not about an advantage of periodic activations.
* **LayerNorm softens the ceiling but does not remove its effect.** `quad_ln` beats `cos_rand` at $M = 2$ and 4 and loses on every seed at $M = 5$ and 6, so it switches at the same place.
* **No model learns the targets well above the ceiling.** `cos_rand` and `gelu_circ` fit the training data at $M = 5$ far better than the test data, so 2,000 examples may be too few.

**Limits:** one synthetic task, one depth, one model size, one training-set size and 5 seeds. The failure of `quad_plain` above order 4 is guaranteed by algebra, and the pilot had already suggested both primary outcomes, so this is a confirmation rather than a surprise. With only $L = 2$ tested, the switch is shown at order 4, not as a general $`2^L`$ rule.

### Step 4: Flow-Time Sweep, ReLU and Hat (December 2026)

**H4 is not supported.** `cos_rand` is better than `quad_ln` at $T = 2$, as predicted, but also at $T = 0.10$, the opposite of the prediction. Details are in [`flow_experiments.ipynb`](flow_experiments.ipynb).

Median test error in degrees over 5 seeds (at $T = 1$, all models except `quad_plain` come from Gap 04):

| $T$ | `quad_plain` | `quad_ln` | `cos_rand` | `gelu_circ` | No change | Order-4 fit |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.10 | 0.26 | 0.19 | **0.14** | 0.15 | 4.3 | 0.12 |
| 0.25 | 0.85 | 0.87 | **0.76** | 0.78 | 10.7 | 0.71 |
| 0.50 | 2.66 | 2.59 | **1.05** | 1.83 | 20.9 | 2.45 |
| 1.00 | 7.45 | 7.39 | **4.53** | 6.88 | 39.1 | 6.80 |
| 2.00 | 19.9 | 21.1 | **15.6** | 19.6 | 67.4 | 14.1 |

"Order-4 fit" is a least-squares trigonometric polynomial of order 4, fitted with 22,000 examples instead of 1,000 and normalized like the networks. It shows roughly how well a model limited to order 4 can do. **It was added after seeing the results,** so the reading below is exploratory.

* **Quadratic networks never win on this task.** `cos_rand` is better than both of them at every $T$ except 0.25, where its 11-12% lead is below the 15% threshold.
* **The order-4 limit probably still matters at longer times.** At $T = 0.5$ and $1$, both quadratic networks are within 10% of the order-4 fit despite having 22 times less data, while `cos_rand` has 57% and 33% lower error than the fit. A small share of energy above order 4 (0.7% at $T = 0.5$) is already worth about 2.4° of error.
* **This argues against lack of data as the main cause at $T = 0.5$ and $1$,** the second possible cause noted before the run. If quadratic networks were short of data, they should be much worse than a fit with 22 times more. At $T = 2$ they are over 40% worse than the fit, so data may matter there.
* **Neither idea explains $T = 0.10$, though parity symmetry is a plausible reason (untested).** An order-4 fit would be more accurate than every network there, yet the quadratic networks do worst. Because the oscillator flow is equivariant to a global phase shift ($`\boldsymbol{\theta} \mapsto \boldsymbol{\theta} + c\mathbf{1}`$), its target harmonics satisfy $`\sum_j m_j = \pm 1`$, so every non-zero term has **odd** total order (1, 3, 5, ...)—and at $T = 0.10$ the map is dominated by the order-1 linear rotation. Because $`x^2`$ is an even activation, quadratic layers can only produce odd-order terms by leaning on their bias terms and cancelling the accompanying even-order terms across units, whereas `cos_rand` (with random phase offsets) and `gelu_circ` natively include odd/linear components.

**ReLU and Hat in Experiment 1** (median test nRMSE):

| Model | $M = 2$ | $M = 4$ | $M = 5$ | $M = 6$ |
| :--- | :---: | :---: | :---: | :---: |
| `relu_circ` | 0.029 | 0.22 | 0.55 | 0.78 |
| `hat_circ` | 0.028 | 0.20 | 0.54 | 0.72 |

* Neither is better than the other at any order. Hat often fits the training data more closely (0.009 against 0.065 at $M = 4$), but that does not carry over to test error.
* Both have about twice the median error of `cos_rand` and `gelu_circ`, or more, at every order. Smooth activations did better on these smooth targets.

**Conclusion for the study:** the $`2^L`$ ceiling says when a plain quadratic network must fail, but being below it does not mean a quadratic network will win. It won when the target was built from a few exact low-order terms (Experiment 1), and not on the oscillator flow, even at short times when almost all the energy is below order 4.

### Overlap with Hong et al. and Choraria et al. (step 1)

Neither paper compares quadratic and cosine networks, or tests what happens on either side of a $`2^L`$ boundary. Both overlap with this study, though:

* **The ceiling itself is known.** Choraria et al. note (Remark 1) that their two-layer polynomial network without ReLU is only a quadratic polynomial of its input, and (Appendix A) that stacking $N$ degree-2 blocks gives degree $`2^N`$. Only the measured switch between trained networks could be new here.
* **Their result does not conflict with ours.** They find that polynomial networks learn high frequencies *faster*. Those networks multiply two ReLU branches, so they have no ceiling, and the paper measures learning speed rather than final test error. They are not the same as `quad_plain`, and the authors separate their networks from polynomial activation functions like ours.
* **Periodic activations were already known to have a spectral bias.** Hong et al. (Experiment 10) find that a shallow `sin` network learns low frequencies first, while Hat does not. That fits our finding that `cos_rand` has no special advantage above the ceiling.
* **Hat has mostly been tested on fitting speed,** in one to three dimensions with dense samples. Whether it generalizes from sparse samples in higher dimensions is what adding `hat_circ` to Experiment 1 tests.

This covers two papers, not the whole literature. Work on polynomial activation functions (for example, the papers Choraria et al. cite) should be searched before claiming novelty.
