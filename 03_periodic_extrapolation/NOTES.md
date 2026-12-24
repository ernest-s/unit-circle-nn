# Gap 03 Research Plan: Out-of-Domain Periodic & Coupled-Oscillator Extrapolation

**Project Type:** Independent Classical ML Side Project  
**Status:** Planned — Gate Experiment Defined  
**Date:** December 2026

---

## 1. Motivation: Beyond Linear Sums of Sinusoids in Periodic Extrapolation

Standard monotonic activations (`ReLU`, `GELU`, `tanh`) fail to extrapolate periodic signals outside their training window: `ReLU` extrapolates linearly and diverges, while `tanh` saturates to a constant (Ziyin et al., 2020; Xu et al., 2021). Simply beating `ReLU` on a sine wave is already a solved problem.

Three established periodic baselines already exist for out-of-domain (OOD) periodic extrapolation:
1. **Random & Learnable Fourier Features (`RFF` / `LFF`; Tancik et al., 2020):** map time $t$ via $`[\cos(B t), \sin(B t)]`$ into an MLP. Fixed `RFF` stays bounded OOD but drifts in phase whenever true frequencies are missing from $B$; **Learnable Fourier Features (`LFF`)** can adapt $B$ directly during training.
2. **Snake (`x + sin^2(a x) / a`; Ziyin et al., NeurIPS 2020):** combines a linear trend with a learnable periodic component, extrapolating single-frequency and trending periodic signals well—though the linear $+x$ term can introduce unwanted amplitude drift on purely bounded waves.
3. **SIREN (`sin(w0 W x + b)`; Sitzmann et al., 2020) and untied `cos` (`cos_rand`):** strictly bounded periodic MLPs that learn frequencies in layer 0 and compose harmonics across deeper layers.

### Where Could a Frequency-Controlled $S^1$ Stack Actually Differ?
Notice a crucial equivalence on a 1D time input $t \in \mathbb{R}$:
* On a **linear superposition of sinusoids** $`f(t) = \sum_k c_k \cos(\omega_k t + \phi_k)`$, the first layer of `s1_stack` ($`[\cos(\omega_j t + b_j), \sin(\omega_j t + b_j)]`$) is algebraically identical to **Learnable Fourier Features** (and to a 1-layer `SIREN` / `cos` network). There is no theoretical reason for a deep $S^1$ stack to beat `lff_relu`, `siren`, or `cos_rand` on pure linear superpositions.
* On **phase-modulated (FM) waves and coupled non-linear oscillators**, however, the signal is a **composition of phases**, not a sparse sum of harmonics:

```math
f_{\text{FM}}(t) = \cos\!\big(\omega_1 t + \beta_1 \sin(\omega_2 t + \phi_2)\big) + 0.5\,\sin\!\big(\omega_3 t + \beta_2 \cos(\omega_1 t + \phi_1)\big)
```

By the Jacobi–Anger expansion, an FM wave contains infinitely many sidebands $`\omega_1 + m\omega_2`$ ($m \in \mathbb{Z}$), and a **winding-preserving $S^1$ residual layer** (`s1_res`):

```math
\theta_j^{(0)}(t) = \omega_j t + b_j, \qquad \theta_j^{(\ell+1)} = \theta_j^{(\ell)} + g_j \sum_{k=1}^{H} \left(A_{jk}\cos\theta_k^{(\ell)} + B_{jk}\sin\theta_k^{(\ell)}\right)
```

has **exact phase-modulation inductive bias**—composing a linear carrier phase $`\omega_j t`$ with bounded trigonometric phase perturbations, while keeping hidden frequency growth controlled via small hidden-layer gain $`g_j`$ (preventing the chaotic frequency explosion that causes deep periodic networks to overfit the training window and blow up OOD).

### Four Confounders That Must Be Controlled Upfront
1. **Equal frequency-scale tuning (`w0`):** Fixing SIREN's $\omega_0 = 30$ while tuning `s1`'s input frequency scale is unfair. Every periodic and Fourier baseline (`rff_relu`, `lff_relu`, `snake`, `siren`, `cos_rand`, `s1_stack`, `s1_res`) tunes its input frequency scale `w0` on the exact same lattice.
2. **Leakage-free temporal validation split:** Tuning on *interpolation* points inside $`[0, T_{\text{train}}]`$ rewards high-frequency memorization that collapses OOD; tuning on the *test* extrapolation horizon is test leakage. Every model is therefore tuned on a **near-future validation horizon** $`(T_{\text{train}}, 1.5\,T_{\text{train}}]`$ on validation seeds `100, 101`, and evaluated untouched on the **far-future test horizon** $`(1.5\,T_{\text{train}}, 3.5\,T_{\text{train}}]`$ on fresh seeds `0..4`.
3. **Non-chaotic oscillator guarantee:** Chaotic coupled oscillators diverge exponentially from any tiny error, making long-horizon $t \mapsto \boldsymbol{\theta}(t)$ extrapolation impossible for *all* models. Task 2 must be verified (by a perturbation unit test) to be **strictly quasi-periodic / non-chaotic** over the full $`[0, 3.5\,T_{\text{train}}]`$ horizon before any training runs.
4. **Classical spectral reference & no `s1_res` tiling bug:** Include a classical **ridge-regularized Fourier-basis regression** reference so we know how hard each task is without deep learning, and implement `s1_res` with clean non-redundant $`(2H \to H)`$ weights (explicitly avoiding the duplicate-input tiling bug discovered in Gap 04).

**Core Research Question:** On multi-frequency quasi-periodic waves, phase-modulated (FM) waves, and non-chaotic coupled non-linear oscillator trajectories, do frequency-controlled $S^1$ stacks (`s1_stack`, `s1_res`) achieve lower **far-future OOD extrapolation error** than parameter-matched `SIREN`, `cos_rand`, `Snake`, and `Learnable Fourier Features`?

---

## 2. Fairness Rules (Carried Over from Gaps 04–06)

1. **Equal raw time input $t$:** Every model receives the exact same normalized scalar time $t$ (no hand-crafted target periods or known frequencies passed as features).
2. **Matched parameter counts (within 2%):** Depth $L = 3$ hidden layers across all models (~20K trainable parameters, e.g., scalar width $H \approx 96$, `s1_stack` / `s1_res` width $`H_s \approx 68`$), counting every trainable weight, bias, Snake frequency $a_j$, and residual gate $g_j$.
3. **Strict temporal train / val / test split:**
   * **Train:** $`N_{\text{train}} = 400`$ points sampled on $`[0, T_{\text{train}}]`$ (uniformly spaced or jittered—fixed across all models for a given seed).
   * **Interpolation check (diagnostic only, never used for tuning):** 200 unseen points inside $`[0, T_{\text{train}}]`$.
   * **Validation (tuning only, seeds `100, 101`):** 200 points on near-future horizon $`(T_{\text{train}}, 1.5\,T_{\text{train}}]`$.
   * **Test (evaluation only, fresh seeds `0..4`):** 800 points on far-future horizon $`(1.5\,T_{\text{train}}, 3.5\,T_{\text{train}}]`$.
4. **Fresh target draw per seed:** Each seed draws fresh frequencies, phases, and/or initial conditions (shared by all models on that seed) so no model wins by accidental alignment with one fixed waveform.
5. **Interior-verified tuning:** Adaptive lattice over `lr`, `wd`, input frequency scale `w0`, and hidden-layer scale `init_scale` on validation seeds `100, 101` until `interior == True`.
6. **Consistent optimization:** Full-batch AdamW, 4,000 steps with cosine decay, weight decay on weight matrices only (not frequency/phase biases or residual gates), final-step evaluation. Diverged runs count as infinite error.

---

## 3. Experimental Suite

All three tasks are compact 1D-input regressions (~20K params, full-batch batched training over seeds/configs), so the entire gate runs in **~1.5–2 hours on an Apple M1**.

### Task 1A (Gate — Reference Benchmark): Incommensurate Multi-Frequency Wave
Classic periodic extrapolation benchmark (extending Ziyin et al., 2020 to quasi-periodic sums):

```math
f_{1A}(t) = \sum_{k=1}^{4} c_k \cos(\omega_k t + \phi_k), \qquad t_{\text{train}} \in [0, 4\pi]
```

* **Frequencies:** 4 distinct incommensurate frequencies drawn per seed from $`[0.5, 4.0]`$ (enforcing minimum pairwise spacing $\ge 0.4$ and non-integer ratios so the waveform never repeats exactly inside $`[0, 4\pi]`$), amplitudes $`c_k`$ normalized to unit variance, phases $`\phi_k \sim \mathcal{U}[0, 2\pi)`$.
* **Horizons:** Train $`[0, 4\pi]`$, Val $`(4\pi, 6\pi]`$, Test $`(6\pi, 14\pi]`$.
* **Metric:** Normalized RMSE (nRMSE; predicting the mean scores `1.0`), reported separately on interpolation, near-future val, and far-future test.

### Task 1B (Gate — Compositional Benchmark): Phase-Modulated (FM) Wave
Non-linearly composed periodic signal with infinite Bessel sidebands, designed to test compositional phase inductive bias:

```math
f_{1B}(t) = \frac{1}{Z}\Big[\cos\big(\omega_1 t + \beta_1 \sin(\omega_2 t + \phi_2) + \phi_1\big) + 0.5\,\sin\big(\omega_3 t + \beta_2 \cos(\omega_1 t + \phi_1) + \phi_3\big)\Big]
```

* **Parameters per seed:** $`\omega_1, \omega_2, \omega_3 \in [0.6, 3.0]`$ (distinct, incommensurate), modulation indices $`\beta_1, \beta_2 \in [1.0, 2.5]`$ (strong enough to produce 4–6 significant Bessel sidebands per carrier), normalized by empirical std $Z$ to unit variance.
* **Horizons & Metric:** Same as Task 1A (Train $`[0, 4\pi]`$, Val $`(4\pi, 6\pi]`$, Test $`(6\pi, 14\pi]`$; test nRMSE).

### Task 2 (Gate — Physical Benchmark): Non-Chaotic Coupled Non-Linear Oscillators
Predict the future trajectory $`t \mapsto [\cos\boldsymbol{\theta}(t), \sin\boldsymbol{\theta}(t)]`$ of a **4-oscillator coupled Kuramoto-Sakaguchi ring** (or 2 coupled anharmonic/Duffing oscillators—lock the exact ODE before running; Kuramoto-Sakaguchi connects directly to Gaps 04 & 06!):

```math
\dot{\theta}_i = \omega_i + \sum_{j=1}^{4} K_{ij}\sin(\theta_j - \theta_i + \gamma_{ij}), \qquad i = 1, \dots, 4
```

* **Non-chaos regime (verified in unit tests):** Choose moderate coupling $K$ and natural frequencies $`\omega_i \in [0.5, 2.5]`$ in the **quasi-periodic / partially locked torus regime** (distinct effective frequencies, strong non-sinusoidal waveforms). Verify numerically for every seed that perturbing $`\boldsymbol{\theta}(0)`$ by $`10^{-6}`$ keeps trajectory divergence below $`10^{-3}`$ rad across the entire $`[0, 3.5\,T_{\text{train}}]`$ horizon (confirming zero positive Lyapunov exponent).
* **Horizons:** Train on $`[0, 12]`$ (400 RK4 steps, ~2–4 cycles), Val on $`(12, 18]`$, Test on $`(18, 42]`$ (2× further beyond training).
* **Loss & Metric:** Circular cosine loss during training; **median mean angular error in degrees** on the far-future test horizon $`(18, 42]`$ (alongside trivial constant-velocity linear phase extrapolation $`\hat{\theta}_i(t) = \hat{\omega}_i t + \hat{\theta}_{i,0}`$ fitted on the training window!).

### Experiment 3 (Step 4 — Only if Gate Passes)
1. **Horizon decay curves:** Extrapolation error as a function of forecast distance out to $`10\,T_{\text{train}}`$ (measuring phase drift rate vs. amplitude collapse).
2. **Noise robustness:** Add Gaussian observation noise ($\sigma \in \lbrace 0.05, 0.10 \rbrace$) to training targets on Tasks 1B and 2 to test whether frequency-controlled $S^1$ resists overfitting noise into spurious high frequencies better than `SIREN` / `cos_rand` / `LFF`.
3. **Autoregressive state-to-state rollout (Task 2):** Compare direct $`t \mapsto \boldsymbol{\theta}(t)`$ extrapolation against 1-step autoregressive rollout $`\boldsymbol{\theta}(t) \mapsto \boldsymbol{\theta}(t + \Delta t)`$ (connecting directly to Gap 04).

---

## 4. Models Compared (Gate: $L = 3$, ~20K Params)

| Model | Layer 0 ($t \to h$) | Hidden Layers ($\ell = 1, 2$) | Readout | Role |
| :--- | :--- | :--- | :--- | :--- |
| **`s1_stack`** | `w0 * t + b -> [cos, sin]` | `Linear -> [cos, sin]` (critical/controlled `init_scale`) | Linear (normalized 2D for Task 2) | Feedforward $S^1$ stack |
| **`s1_res`** | `theta_0 = w0 * t + b` | `theta += g * (A cos(theta) + B sin(theta) + c)` | `[cos(theta), sin(theta)] -> Linear` | Winding-preserving FM $S^1$ stack |
| **`siren`** | `sin(w0 * W0 t + b0)` | `sin(W_l z + b_l)` (Sitzmann et al. init) | Linear | Canonical periodic MLP |
| **`cos_rand`** | `cos(w0 * W0 t + b0)` | `cos(W_l z + b_l)` (uniform random phase biases) | Linear | Gap 01/04/05/06 scalar periodic champ |
| **`snake`** | `Snake(w0 * W0 t + b0)` | `Snake(W_l z + b_l)`, learnable per-layer or per-unit $a$ | Linear | Canonical periodic-extrapolation activation (Ziyin et al., 2020) |
| **`lff_relu`** | `[cos(w0 * t + b), sin(w0 * t + b)]` (trainable `w0, b`) | `Linear -> ReLU` | Linear | Learnable Fourier Features + ReLU MLP |
| **`rff_relu`** | `[cos(w0 * t + b), sin(w0 * t + b)]` (**frozen** `w0, b`) | `Linear -> ReLU` | Linear | Fixed Random Fourier Features (Tancik et al., 2020) |
| **`relu`** | `ReLU(W0 t + b0)` | `Linear -> ReLU` | Linear | Non-periodic sanity baseline (expected to fail OOD) |

*(Plus a classical reference: regularized Fourier-series regression on Tasks 1A/1B, and linear frequency regression $`\hat{\omega}_i t + \hat{\theta}_{i,0}`$ on Task 2.)*

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means **at least 15% lower median far-future test error** across 5 fresh seeds **and** a win on **at least 4 of 5 paired seeds** (matching Gaps 04 and 06). If both medians are below `0.01` nRMSE (Tasks 1A/1B) or `0.5°` (Task 2), treat it as a tie.

### Primary (these decide the gate)
* **P1 (Compositional FM extrapolation, Task 1B):** Either `s1_stack` or `s1_res` is **better** than **all six** baselines (`siren`, `cos_rand`, `snake`, `lff_relu`, `rff_relu`, `relu`) on far-future test nRMSE (`(6*pi, 14*pi]`), while achieving test nRMSE **below 0.30** (proving genuine extrapolation, not just slightly less failure).
* **P2 (Coupled oscillator trajectory extrapolation, Task 2):** Either `s1_stack` or `s1_res` is **better** than **all six** baselines on far-future test angular error (`(18, 42]`), while also beating the linear-phase reference $`\hat{\omega}_i t + \hat{\theta}_{i,0}`$.

### Secondary (reported, do not decide the gate)
* **H1 (Task 1A sanity check):** On linear superpositions (Task 1A), verify whether `s1_stack`/`s1_res` at least matches `siren`, `cos_rand`, `snake`, and `lff_relu` (no regression on simple sums of waves), while `relu` and `rff_relu` fail OOD.
* **H2 (Interpolation vs. extrapolation decoupling):** Report the correlation between interpolation nRMSE and far-future test nRMSE across models—testing whether models that interpolate best (`lff_relu`, unconstrained `siren`) overfit frequencies and extrapolate worse.
* **H3 (`s1_res` vs. `s1_stack`):** Test whether the explicit phase-modulation skip structure of `s1_res` specifically beats plain `s1_stack` on Task 1B (FM wave) and Task 2 (coupled oscillators).

### Gate Decision Rule (fixed before any evaluation run)

| P1 (Task 1B FM) | P2 (Task 2 Oscillators) | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Pass | Strong positive: frequency-controlled $S^1$ beats `SIREN`, `cos`, `Snake`, and `LFF` on compositional & oscillator extrapolation | Proceed to Step 4 (long horizons, noise, autoregressive rollout) |
| Pass | Fail | Advantage restricted to explicit FM / phase-modulation structure | Run targeted Step 4 on FM + noise robustness |
| Fail | Pass | Advantage specific to toroidal oscillator trajectories | Run targeted Step 4 on Task 2 horizons + autoregressive rollout |
| Fail | Fail (beats `relu`/`rff`/`snake`, loses/ties `siren`/`cos_rand`/`lff_relu`) | Periodic/Fourier inductive bias explains the gain, not $S^1$ geometry | Stop and write up as negative |
| Fail | Fail (all models fail, test nRMSE > 0.5) | Gradient descent frequency local minima dominate all architectures | Stop and write up as negative (optimization bottleneck) |

---

## 6. Execution Plan

1. **Read core prior art first:** Read **Ziyin et al. (2020)** (`../papers/ziyin2020_snake_periodic.pdf`, Snake), **Tancik et al. (2020)** (`../papers/tancik2020_fourier_features.pdf`, Fourier Features), **Xu et al. (2021)** (`../papers/xu2021_how_networks_extrapolate.pdf`), and **Sitzmann et al. (2020)** (`../papers/sitzmann2020_siren.pdf`). Verify whether any of them already tests FM waves or coupled Kuramoto trajectory extrapolation with $S^1$ / `s1_res` stacks.
2. **Build `extrap_lib.py` + `test_extrap_lib.py`:**
   * Implement Tasks 1A, 1B, and 2 (RK4 Kuramoto-Sakaguchi), all 8 parameter-matched models, and the batched AdamW engine.
   * Unit tests:
     * Verify Tasks 1A and 1B have unit variance and strictly non-repeating incommensurate frequencies.
     * **Non-chaos check on Task 2:** Verify for all tuning and evaluation seeds (`0..4, 100, 101`) that a $`10^{-6}`$ initial perturbation stays below $`10^{-3}`$ rad across $`[0, 42]`$, and that the trajectory is genuinely non-sinusoidal (significant energy above linear phase drift).
     * Verify `s1_res` uses every weight parameter cleanly (no redundant tiled inputs) and all 8 models match parameter counts within 2%.
     * Verify tuning uses **only** the near-future validation window and never reads the far-future test window.
3. **Run the Gate (~1.5–2 hours on Apple M1):**
   * Tune `lr`, `wd`, `w0`, and `init_scale` on seeds `100, 101` (interior-verified).
   * Evaluate all 8 models on fresh seeds `0..4` across Tasks 1A, 1B, and 2; save raw CSVs/JSONs to `results/` and summarize in `gate_experiments.ipynb`.
   * Apply the Gate Decision Rule without moving the goalposts.
4. **If the gate passes:** Run Experiment 3 (long-horizon decay to $`10\,T_{\text{train}}`$, noisy targets, and autoregressive rollout).

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Ziyin, L., Hartwig, T., & Ueda, M. (2020).** *Neural Networks Fail to Learn Periodic Functions and How to Fix It.* **NeurIPS 2020**. [PDF](../papers/ziyin2020_snake_periodic.pdf) · [arXiv:2006.08195](https://arxiv.org/abs/2006.08195)
2. **Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., & Wetzstein, G. (2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
3. **Tancik, M., Srinivasan, P. P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J. T., & Ng, R. (2020).** *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* **NeurIPS 2020**. [PDF](../papers/tancik2020_fourier_features.pdf) · [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)
4. **Xu, K., Zhang, M., Li, J., Du, S. S., Kawarabayashi, K.-i., & Jegelka, S. (2021).** *How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks.* **ICLR 2021**. [PDF](../papers/xu2021_how_networks_extrapolate.pdf) · [arXiv:2009.11848](https://arxiv.org/abs/2009.11848)
5. **Parascandolo, G., Huttunen, H., & Virtanen, T. (2017).** *Taming the waves: sine as activation function in deep neural networks.* **ICLR 2017 submission** (OpenReview).

---

## 8. Results

*Pending execution of Step 1 (prior-art check) and Step 3 (Gate).*
