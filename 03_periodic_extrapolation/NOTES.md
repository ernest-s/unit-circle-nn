# Gap 03 Research Plan: Out-of-Domain Periodic & Coupled-Oscillator Extrapolation

**Project Type:** Independent Classical ML Side Project  
**Status:** Concluded (negative): no network extrapolated, $S^1$ included, so the gate was not run ([results](#8-results)). A follow-up found that wrong frequencies are a large part of the reason ([section 9](#9-follow-up-true-frequency-check)), and a later search showed that much of this was already known ([section 10](#10-literature-search-on-learning-frequencies))  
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
f_{\text{FM}}(t) = \cos\big(\omega_1 t + \beta_1 \sin(\omega_2 t + \phi_2)\big) + 0.5\sin\big(\omega_3 t + \beta_2 \cos(\omega_1 t + \phi_1)\big)
```

By the Jacobi–Anger expansion, an FM wave contains infinitely many sidebands $`\omega_1 + m\omega_2`$ ($m \in \mathbb{Z}$), and a **winding-preserving $S^1$ residual layer** (`s1_res`):

```math
\theta_j^{(0)}(t) = \omega_j t + b_j, \qquad \theta_j^{(\ell+1)} = \theta_j^{(\ell)} + g_j \sum_{k=1}^{H} \left(A_{jk}\cos\theta_k^{(\ell)} + B_{jk}\sin\theta_k^{(\ell)}\right)
```

has **exact phase-modulation inductive bias**. In fact, one such layer with three units computes $`f_{\text{FM}}`$ exactly, so this task is built to suit `s1_res`. A win there would show that the skip connection fits the task, not that the circle helps, unless `s1_res` also beats the same skip with cosine only (`cos_res`). The layer works by composing a linear carrier phase $`\omega_j t`$ with bounded trigonometric phase perturbations, while keeping hidden frequency growth controlled via small hidden-layer gain $`g_j`$ (preventing the chaotic frequency explosion that causes deep periodic networks to overfit the training window and blow up OOD).

### Five Confounders That Must Be Controlled Upfront
1. **Equal frequency-scale tuning (`w0`):** Fixing SIREN's $\omega_0 = 30$ while tuning `s1`'s input frequency scale is unfair. Every periodic and Fourier model (`rff_relu`, `lff_relu`, `snake`, `siren`, `cos_rand`, `cos_res`, `s1_stack`, `s1_res`) tunes its input frequency scale `w0` on the exact same lattice.
2. **Leakage-free temporal validation split:** Tuning on *interpolation* points inside $`[0, T_{\text{train}}]`$ rewards high-frequency memorization that collapses OOD; tuning on the *test* extrapolation horizon is test leakage. Every model is therefore tuned on a **near-future validation horizon** $`(T_{\text{train}}, 1.5 T_{\text{train}}]`$ on validation seeds `100, 101`, and evaluated untouched on the **far-future test horizon** $`(1.5 T_{\text{train}}, 3.5 T_{\text{train}}]`$ on fresh seeds `0..4`.
3. **Predictable oscillators:** Chaotic oscillators diverge exponentially from any tiny error, making long-horizon extrapolation impossible for every model. Task 2 only uses systems where a small change in the starting point grows by at most 100 times over the whole horizon. This limits the problem but does not prove that a system is non-chaotic.
4. **Strong classical references:** On Task 1A, use a frequency-estimation method (matrix pencil), not a Fourier fit on a fixed frequency grid, which is far too weak (see below). Implement `s1_res` without the duplicate-input bug found in Gap 04.
5. **Skip connection vs. circle (`cos_res` control):** `cos_res` has the same phase skip as `s1_res`, but feeds and reads out only $`\cos\theta`$. Without it, a win by `s1_res` cannot be credited to the circle.

### What Was Known Before This Plan Was Fixed
A small pilot on throwaway signals (seeds 900 and up, never used again): 8 settings per model, chosen on the near-future window, 3,000 steps, no weight decay, no noise. Errors are median nRMSE, where 1.0 is no better than predicting the mean.

| Model | Task | Signals | Training error | Near-future error | Far-future error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cos_rand` | 1B | 6 | 0.001 | 1.05 | 1.09 |
| `s1_stack` | 1B | 6 | 0.001 | 1.09 | 1.07 |
| `s1_res` | 1B | 6 | 0.000 | 1.03 | 1.12 |
| `cos_res` | 1B | 6 | 0.000 | 1.14 | 1.25 |
| `lff_relu` | 1B | 6 | 0.001 | 0.99 | 1.04 |
| `cos_rand` | 1A | 6 | 0.003 | 1.03 | 1.08 |
| `lff_relu` | 1A | 6 | 0.002 | 0.99 | 1.06 |
| `cos_rand` | 1A, training window 5 times longer | 4 | 0.001 | 0.93 | 1.14 |
| `lff_relu` | 1A, training window 5 times longer | 4 | 0.000 | 0.97 | 1.04 |

* **No network extrapolated.** All fit the training window almost perfectly and failed just beyond it. No single setting had a median far-future error below 1.0.
* **Task 1A is easy for a classical method.** Matrix pencil had a median error of about $`10^{-8}`$ without noise and 0.11 with 5% noise. A ridge fit on a fixed frequency grid scored 1.30. On Task 1B matrix pencil also failed (1.31).
* **Task 2 is hard for the simple reference.** Extending each phase in a straight line gave a median error of 62 degrees at the coupling used below, where random guessing gives 90. No network was trained on Task 2.

The original gate would probably have ended with every model failing, so a feasibility check now comes first.

**Core Research Question:** On multi-frequency quasi-periodic waves, phase-modulated (FM) waves, and non-chaotic coupled non-linear oscillator trajectories, do frequency-controlled $S^1$ stacks (`s1_stack`, `s1_res`) achieve lower **far-future OOD extrapolation error** than parameter-matched `cos_res`, `SIREN`, `cos_rand`, `Snake`, and `Learnable Fourier Features`? And first: does any of them extrapolate at all?

---

## 2. Fairness Rules (Carried Over from Gaps 04–06)

1. **Equal raw time input $t$:** Every model receives the exact same normalized scalar time $t$ (no hand-crafted target periods or known frequencies passed as features).
2. **Matched parameter counts (within 2%):** Depth $L = 3$ hidden layers across all models (~20K trainable parameters, e.g., scalar width $H \approx 96$, `s1_stack` / `s1_res` width $`H_s \approx 68`$), counting every trainable weight, bias, Snake frequency $a_j$, and residual gate $g_j$.
3. **Strict temporal train / val / test split:**
   * **Train:** $`N_{\text{train}} = 400`$ points sampled on $`[0, T_{\text{train}}]`$ (uniformly spaced or jittered—fixed across all models for a given seed).
   * **Interpolation check (diagnostic only, never used for tuning):** 200 unseen points inside $`[0, T_{\text{train}}]`$.
   * **Validation (tuning only, seeds `100, 101`):** 200 points on near-future horizon $`(T_{\text{train}}, 1.5 T_{\text{train}}]`$.
   * **Test (evaluation only, fresh seeds `0..4`):** 800 points on far-future horizon $`(1.5 T_{\text{train}}, 3.5 T_{\text{train}}]`$.
4. **Fresh target draw per seed:** Each seed draws fresh frequencies, phases, couplings and initial conditions (shared by all models on that seed) so no model wins by accidental alignment with one fixed waveform.
5. **Interior-verified tuning:** Adaptive lattice over `lr`, `wd`, input frequency scale `w0`, and hidden-layer scale `init_scale` on validation seeds `100, 101` until `interior == True`.
6. **Consistent optimization:** Full-batch AdamW, 4,000 steps with cosine decay, weight decay on weight matrices only (not biases, residual gates or **input frequencies**, in any model, because shrinking a frequency shifts the phase over time), final-step evaluation. Diverged runs count as infinite error.

---

## 3. Experimental Suite

### Experiment 1 (Run Now): Feasibility Check, About 1 Hour on an Apple M1
**Question:** can any network extrapolate these signals after a fuller search than the pilot?

* **Models:** `s1_res`, `cos_res`, `s1_stack`, `cos_rand` and `lff_relu`, on Tasks 1A, 1B and 2, without noise.
* **Search:** 24 settings per model: `lr` in {0.001, 0.004}, `w0` in {0.5, 1, 2.5}, `init_scale` in {0.3, 1}, `wd` in {0.1, 1}. 4,000 steps, on four new signals (seeds `200..203`).
* **Why `wd` = 1:** the pilot used no weight decay. The networks may have fitted the training window with large, cancelling combinations of wrong frequencies, which weight decay penalizes. This is a guess, not something the pilot showed. At `lr` = 0.001, `wd` = 0.1 shrinks weights by only about 18% over a full run, while `wd` = 1 shrinks them by about 86%, so 0.1 stands in for "almost none".
* **Residual gate:** `g` starts at 1 in `s1_res` and `cos_res`, and `init_scale` applies to $A$ and $B$, as in the pilot.
* **Selection:** the setting with the lowest median near-future error. The far-future error of that setting is the result.
* **These seeds are not used again.** The gate, if it runs, tunes on `100, 101` and evaluates on `0..4`.
* **Time:** estimated from the pilot, which took 43 to 107 seconds for 48 runs when the laptop was awake. Run under `caffeinate`.

**A task is feasible** if at least one network reaches a median far-future error **below 0.50 nRMSE** (Tasks 1A and 1B), or **below 45 degrees and below the straight-line reference** (Task 2).

| Result | Next |
| :--- | :--- |
| Task 1B or Task 2 is feasible | Run the gate (Experiment 2) on the feasible primary tasks, plus Task 1A as a reference |
| Only Task 1A is feasible | Run the small-network check. If nothing changes, stop. $S^1$ has no expected advantage there, and a classical method already solves it |
| No task is feasible | Run the small-network check. If nothing changes, stop and write up as negative: none of these networks extrapolates, $S^1$ included |

**Small-network check (only if neither primary task is feasible).** The main networks have about 19,000 parameters for 400 training points, so they may fail because they are too large. Repeat Tasks 1B and 2 with about 1,300 parameters (on Task 1B, scalar width 24 and $S^1$ width 17), using the same models, settings, seeds and feasibility rule.
* **If a primary task becomes feasible,** the gate runs on it at the small size.
* **If not,** the conclusion covers both sizes.
* This is a second chance for every model, not only $S^1$, and the write-up will say so. Time it before launching.

### Experiment 2 (Only if Feasible): The Gate
Full tuning and all nine models on the feasible tasks, with the criteria in section 5. Time it before launching. The tasks are defined below and are the same in both experiments.

### Task 1A (Reference Benchmark, Does Not Decide): Incommensurate Multi-Frequency Wave
Classic periodic extrapolation benchmark (extending Ziyin et al., 2020 to quasi-periodic sums):

```math
f_{1A}(t) = \sum_{k=1}^{4} c_k \cos(\omega_k t + \phi_k), \qquad t_{\text{train}} \in [0, 4\pi]
```

* **Frequencies:** 4 distinct incommensurate frequencies drawn per seed from $`[0.5, 4.0]`$ (enforcing minimum pairwise spacing $\ge 0.4$ and non-integer ratios so the waveform never repeats exactly inside $`[0, 4\pi]`$), amplitudes $`c_k`$ normalized to unit variance, phases $`\phi_k \sim \mathcal{U}[0, 2\pi)`$.
* **Horizons:** Train $`[0, 4\pi]`$, Val $`(4\pi, 6\pi]`$, Test $`(6\pi, 14\pi]`$.
* **Metric:** Normalized RMSE (nRMSE; predicting the mean scores `1.0`), reported separately on interpolation, near-future val, and far-future test.

### Task 1B (Primary — Compositional Benchmark): Phase-Modulated (FM) Wave
Non-linearly composed periodic signal with infinite Bessel sidebands, designed to test compositional phase inductive bias:

```math
f_{1B}(t) = \frac{1}{Z}\Big[\cos\big(\omega_1 t + \beta_1 \sin(\omega_2 t + \phi_2) + \phi_1\big) + 0.5\,\sin\big(\omega_3 t + \beta_2 \cos(\omega_1 t + \phi_1) + \phi_3\big)\Big]
```

* **Parameters per seed:** $`\omega_1, \omega_2, \omega_3 \in [0.6, 3.0]`$ (at least 0.2 apart), modulation indices $`\beta_1, \beta_2 \in [1.0, 2.5]`$ (strong enough to produce 4–6 significant Bessel sidebands per carrier), divided by the standard deviation $Z$ of the signal over the full horizon, which is the same for every model.
* **Horizons & Metric:** Same as Task 1A (Train $`[0, 4\pi]`$, Val $`(4\pi, 6\pi]`$, Test $`(6\pi, 14\pi]`$; test nRMSE).

### Task 2 (Primary — Physical Benchmark): Coupled Phase Oscillators
Predict the future trajectory $`t \mapsto [\cos\boldsymbol{\theta}(t), \sin\boldsymbol{\theta}(t)]`$ of **four Kuramoto-Sakaguchi oscillators, each coupled to all the others** (the same type of system as in Gaps 04 and 06):

```math
\dot{\theta}_i = \omega_i + \sum_{j=1}^{4} K_{ij}\sin(\theta_j - \theta_i + \gamma_{ij}), \qquad i = 1, \dots, 4
```

* **Parameters per seed:** $`\omega_i \sim \mathcal{U}[0.5, 2.5]`$, $`K_{ij} \sim \mathcal{N}(0, 0.25^2)`$ with $`K_{ii} = 0`$, $`\gamma_{ij} \sim \mathcal{U}[-\pi/2, \pi/2]`$, and random starting phases.
* **A draw is rejected and redrawn** if a $`10^{-6}`$ change in the starting phases grows by more than 100 times over $`[0, 42]`$, or if all four oscillators lock to one frequency. In the pilot, the largest growth at this coupling was 70 times, and 7% of draws were fully locked.
* **Horizons:** Train on $`[0, 12]`$ (400 RK4 steps, ~2–4 cycles), Val on $`(12, 18]`$, Test on $`(18, 42]`$ (2× further beyond training).
* **Loss & Metric:** Circular cosine loss during training; **median mean angular error in degrees** on the far-future test horizon $`(18, 42]`$, next to a straight-line reference that extends each phase at constant speed, $`\hat{\theta}_i(t) = \hat{\omega}_i t + \hat{\theta}_{i,0}`$, fitted on the training window.

### Experiment 3 (Only if the Gate Passes)
1. **Horizon decay curves:** Extrapolation error as a function of forecast distance out to $`10 T_{\text{train}}`$ (measuring phase drift rate vs. amplitude collapse).
2. **Noise robustness:** Add Gaussian observation noise ($\sigma \in \lbrace 0.05, 0.10 \rbrace$) to training targets on Tasks 1B and 2 to test whether frequency-controlled $S^1$ resists overfitting noise into spurious high frequencies better than `SIREN` / `cos_rand` / `LFF`.
3. **Autoregressive state-to-state rollout (Task 2):** Compare direct $`t \mapsto \boldsymbol{\theta}(t)`$ extrapolation against 1-step autoregressive rollout $`\boldsymbol{\theta}(t) \mapsto \boldsymbol{\theta}(t + \Delta t)`$ (connecting directly to Gap 04).

---

## 4. Models Compared (Gate: $L = 3$, ~20K Params)

| Model | Layer 0 ($t \to h$) | Hidden Layers ($\ell = 1, 2$) | Readout | Role |
| :--- | :--- | :--- | :--- | :--- |
| **`s1_stack`** | `w0 * t + b -> [cos, sin]` | `Linear -> [cos, sin]` (critical/controlled `init_scale`) | Linear (normalized 2D for Task 2) | Feedforward $S^1$ stack (secondary) |
| **`cos_res`** | `theta_0 = w0 * t + b` | `theta += g * (A cos(theta) + c)` | `cos(theta) -> Linear` | Same phase skip without the pair |
| **`s1_res`** | `theta_0 = w0 * t + b` | `theta += g * (A cos(theta) + B sin(theta) + c)` | `[cos(theta), sin(theta)] -> Linear` | **Primary $S^1$ model:** winding-preserving residual |
| **`siren`** | `sin(w0 * W0 t + b0)` | `sin(W_l z + b_l)` (Sitzmann et al. init) | Linear | Canonical periodic MLP |
| **`cos_rand`** | `cos(w0 * W0 t + b0)` | `cos(W_l z + b_l)` (uniform random phase biases) | Linear | Plain `cos`, the strongest periodic baseline so far |
| **`snake`** | `Snake(w0 * W0 t + b0)` | `Snake(W_l z + b_l)`, learnable per-layer or per-unit $a$ | Linear | Canonical periodic-extrapolation activation (Ziyin et al., 2020) |
| **`lff_relu`** | `[cos(w0 * t + b), sin(w0 * t + b)]` (trainable `w0, b`) | `Linear -> ReLU` | Linear | Learnable Fourier Features + ReLU MLP |
| **`rff_relu`** | `[cos(w0 * t + b), sin(w0 * t + b)]` (**frozen** `w0, b`) | `Linear -> ReLU` | Linear | Fixed Random Fourier Features (Tancik et al., 2020) |
| **`relu`** | `ReLU(W0 t + b0)` | `Linear -> ReLU` | Linear | Non-periodic sanity baseline (expected to fail OOD) |

In `s1_stack`, `s1_res`, `cos_res` and the Fourier-feature models, `w0 * t` means a separate frequency for each unit, drawn from a normal distribution with standard deviation `w0`. It is trainable except in `rff_relu`.

*(Plus classical references: matrix pencil on Tasks 1A/1B, and the straight-line phase fit $`\hat{\omega}_i t + \hat{\theta}_{i,0}`$ on Task 2.)*

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means **at least 15% lower median far-future test error** across 5 fresh seeds **and** a win on **at least 4 of 5 paired seeds** (matching Gaps 04 and 06). If both medians are below `0.01` nRMSE (Tasks 1A/1B) or `0.5°` (Task 2), treat it as a tie.

These criteria apply only if Experiment 2 runs. The feasibility rule is in section 3. `s1_res` is the only primary $S^1$ model, so $S^1$ gets one chance per test.

### Primary (these decide the gate)
* **P1 (Compositional FM extrapolation, Task 1B):** `s1_res` is **better** than **all seven** baselines (`cos_res`, `siren`, `cos_rand`, `snake`, `lff_relu`, `rff_relu`, `relu`) on far-future test nRMSE (`(6*pi, 14*pi]`), while achieving test nRMSE **below 0.30** (proving genuine extrapolation, not just slightly less failure).
* **P2 (Coupled oscillator trajectory extrapolation, Task 2):** `s1_res` is **better** than **all seven** baselines on far-future test angular error (`(18, 42]`), while also beating the linear-phase reference $`\hat{\omega}_i t + \hat{\theta}_{i,0}`$.

### Secondary (reported, do not decide the gate)
* **H1 (Task 1A sanity check):** On linear superpositions (Task 1A), report whether `s1_stack`/`s1_res` at least matches `siren`, `cos_rand`, `snake`, and `lff_relu`, and how far all of them are from matrix pencil.
* **H2 (Interpolation vs. extrapolation decoupling):** Report the correlation between interpolation nRMSE and far-future test nRMSE across models—testing whether models that interpolate best (`lff_relu`, unconstrained `siren`) overfit frequencies and extrapolate worse.
* **H3 (`s1_res` vs. `s1_stack`):** Test whether the explicit phase-modulation skip structure of `s1_res` specifically beats plain `s1_stack` on Task 1B (FM wave) and Task 2 (coupled oscillators).

### Gate Decision Rule (fixed before any evaluation run)

| P1 (Task 1B FM) | P2 (Task 2 Oscillators) | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Pass | $S^1$ beats every baseline, including the same skip with cosine only | Experiment 3, then reconsider the Gap 02 training gate |
| Pass | Fail or not feasible | Advantage limited to signals built from phase modulation | Experiment 3 on Task 1B only |
| Fail or not feasible | Pass | Advantage limited to oscillator trajectories | Experiment 3 on Task 2 only |
| Fail or not feasible | Fail or not feasible | Not supported | Stop and write up as negative |

**If a test fails,** the write-up says which baselines `s1_res` failed to beat:
* **Loses to or ties `cos_res`, beats the rest:** the phase skip explains the gain, not the circle.
* **Loses to or ties `siren`, `cos_rand` or `lff_relu`:** ordinary periodic features are enough.
* **Beats all baselines but misses the absolute limit (0.30 nRMSE, or the straight-line reference):** it only fails less badly.

---

## 6. Execution Plan

1. **Read core prior art:** Read **Ziyin et al. (2020)** (`../papers/ziyin2020_snake_periodic.pdf`, Snake), **Tancik et al. (2020)** (`../papers/tancik2020_fourier_features.pdf`, Fourier Features), **Xu et al. (2021)** (`../papers/xu2021_how_networks_extrapolate.pdf`), and **Sitzmann et al. (2020)** (`../papers/sitzmann2020_siren.pdf`). Verify whether any of them already tests FM waves or coupled Kuramoto trajectory extrapolation with $S^1$ / `s1_res` stacks.
   * **Only partly done.** The four papers were searched for FM waves and coupled oscillators, and nothing was found. They were not read in full. A wider search after the experiments found much closer work ([section 10](#10-literature-search-on-learning-frequencies)). It should have come first.
2. **Build `extrap_lib.py` + `test_extrap_lib.py`:**
   * Implement Tasks 1A, 1B, and 2 (RK4 Kuramoto-Sakaguchi), all 9 parameter-matched models, and the batched AdamW engine.
   * Unit tests:
     * Verify Tasks 1A and 1B have the stated variance and minimum frequency spacing.
     * Verify for every Task 2 seed used that perturbation growth stays below 100 times and the oscillators are not all locked.
     * Verify that `s1_res` can represent Task 1B exactly with hand-set weights, and that matrix pencil recovers Task 1A without noise.
     * Verify `s1_res` uses every weight parameter cleanly (no redundant tiled inputs) and all 9 models match parameter counts within 2%.
     * Verify tuning uses **only** the near-future validation window and never reads the far-future test window.
3. **Run Experiment 1 (feasibility, about 1 hour)** and apply its decision table, including the small-network check if needed. Save raw results to `results/` and summarize them in `feasibility_experiments.ipynb`.
4. **Only if a primary task is feasible, run the gate:** tune on seeds `100, 101` until the best setting is inside the grid, evaluate on seeds `0..4`, and apply the decision rule without moving the goalposts.
5. **Only if the gate passes, run Experiment 3** (long horizons, noise, autoregressive rollout).

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Ziyin, L., Hartwig, T., & Ueda, M. (2020).** *Neural Networks Fail to Learn Periodic Functions and How to Fix It.* **NeurIPS 2020**. [PDF](../papers/ziyin2020_snake_periodic.pdf) · [arXiv:2006.08195](https://arxiv.org/abs/2006.08195)
2. **Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., & Wetzstein, G. (2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
3. **Tancik, M., Srinivasan, P. P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J. T., & Ng, R. (2020).** *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains.* **NeurIPS 2020**. [PDF](../papers/tancik2020_fourier_features.pdf) · [arXiv:2006.10739](https://arxiv.org/abs/2006.10739)
4. **Xu, K., Zhang, M., Li, J., Du, S. S., Kawarabayashi, K.-i., & Jegelka, S. (2021).** *How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks.* **ICLR 2021**. [PDF](../papers/xu2021_how_networks_extrapolate.pdf) · [arXiv:2009.11848](https://arxiv.org/abs/2009.11848)
5. **Parascandolo, G., Huttunen, H., & Virtanen, T. (2017).** *Taming the waves: sine as activation function in deep neural networks.* **ICLR 2017 submission** (OpenReview).
6. **Hua, Y., & Sarkar, T. K. (1990).** *Matrix pencil method for estimating parameters of exponentially damped/undamped sinusoids in noise.* **IEEE Trans. Acoustics, Speech, and Signal Processing**, 38(5), 814–824.
7. **Lange, H., Brunton, S. L., & Kutz, J. N. (2021).** *From Fourier to Koopman: Spectral Methods for Long-term Time Series Prediction.* **JMLR**, 22(41). [PDF](../papers/lange2021_fourier_to_koopman.pdf) · [arXiv:2004.00574](https://arxiv.org/abs/2004.00574)
8. **Belcák, P., & Wattenhofer, R. (2022).** *Periodic Extrapolative Generalisation in Neural Networks.* [PDF](../papers/belcak2022_periodic_extrapolation.pdf) · [arXiv:2209.10280](https://arxiv.org/abs/2209.10280)
9. **Hayes, B., Saitis, C., & Fazekas, G. (2022).** *Sinusoidal Frequency Estimation by Gradient Descent.* [PDF](../papers/hayes2022_sinusoidal_frequency_gradient_descent.pdf) · [arXiv:2210.14476](https://arxiv.org/abs/2210.14476)
10. **Godfrey, L. B., & Gashler, M. S. (2017).** *Neural Decomposition of Time-Series Data for Effective Generalization.* [PDF](../papers/godfrey2017_neural_decomposition.pdf) · [arXiv:1705.09137](https://arxiv.org/abs/1705.09137)
11. **Gashler, M. S., & Ashmore, S. C. (2014).** *Training Deep Fourier Neural Networks To Fit Time-Series Data.* [PDF](../papers/gashler2014_deep_fourier_networks.pdf) · [arXiv:1405.2262](https://arxiv.org/abs/1405.2262)
12. **Mallen, A. T., Lange, H., & Kutz, J. N. (2024).** *Deep Probabilistic Koopman: Long-term time-series forecasting under periodic uncertainties.* **International Journal of Forecasting**, 40(3), 859–868. [arXiv:2106.06033](https://arxiv.org/abs/2106.06033)

---

## 8. Results

**Verdict: not feasible, so the gate was not run.** None of the five networks extrapolated any of the three tasks after a fuller search, and smaller networks did no better. By the rule in section 3, the study stops here. $S^1$ networks fail like all the others, so this is not evidence that they are worse than `cos` or Fourier features at this.

Code: [`run_feasibility.py`](run_feasibility.py) and [`feasibility_experiments.ipynb`](feasibility_experiments.ipynb). 2,400 training runs, none of which diverged.

### Main Networks (About 19,000 Parameters)

Median over four signals, using the setting with the lowest near-future error. For Tasks 1A and 1B, 1.0 means no better than predicting the mean, and feasible means below 0.50. For Task 2, guessing gives 90 degrees, and feasible means below 45.

| Model | 1A: training | 1A: far future | 1B: training | 1B: far future | 2: training | 2: far future |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s1_res`** | 0.001 | 1.07 | 0.000 | 1.05 | 0.01° | 88° |
| `cos_res` | 0.002 | 1.05 | 0.001 | 1.02 | 0.01° | 84° |
| `s1_stack` | 0.002 | 1.01 | 0.003 | 1.02 | 0.05° | 85° |
| `cos_rand` | 0.002 | 1.14 | 0.003 | 1.05 | 0.03° | 91° |
| `lff_relu` | 0.001 | 1.07 | 0.004 | 1.02 | 0.04° | 82° |
| *Classical reference* | 0.000 | **0.000** | 0.363 | 1.25 | 12° | 66° |

The reference is matrix pencil for Tasks 1A and 1B, and straight-line phases for Task 2.

### Small Networks (About 1,300 to 1,500 Parameters)

The second chance planned in section 3, for the two primary tasks.

| Model | 1B: far future | 2: far future |
| :--- | :---: | :---: |
| **`s1_res`** | 1.16 | 88° |
| `cos_res` | 1.13 | 85° |
| `s1_stack` | 1.29 | 65° |
| `cos_rand` | 1.37 | 89° |
| `lff_relu` | 1.10 | 93° |

![Example extrapolation and far-future errors](results/feasibility.png)

### What We Learned

* **Fitting is easy and extrapolating is not.** Errors on unseen points *inside* the training window were as low as on the training points. The failure starts outside the window.
* **Tuning on the near future was not the obstacle.** Even picking the setting with the best far-future error, which would be cheating, no network got below 0.96 on the wave tasks or 63 degrees on Task 2.
* **Weight decay and network size did not help.** This counts against the idea that the pilot failed only because of missing weight decay or large networks. Section 9 looks at why the networks fail.
* **A small `s1_stack` came closest,** at 65 degrees on Task 2. That is barely better than straight lines (66) and far from the limit of 45, with single signals ranging from 20 to 101 degrees. It is the best of ten small results, so it is not evidence of an advantage.
* **The right classical method solves Task 1A exactly.** The signal is predictable from these 400 points. The networks just do not find the frequencies.
* **Tasks 1B and 2 may be hard for any general method,** since the references fail there too. For Task 1B, the exact formula is within reach of `s1_res` (checked in a unit test with hand-set weights), but training did not find it.

### Limits

* **One training recipe:** full-batch AdamW, 4,000 steps, 400 noise-free points, and only a few cycles of each signal. Better frequency initialization or longer training might change the outcome.
* **24 settings and four signals per model.** Many best settings were at the edge of the grid (the highest `lr` or `wd`), so tuning was not exhaustive. The original gate would have searched further.
* **`siren`, `snake`, `rff_relu` and `relu` were not run,** because they belonged to the gate.

**Effect on Gap 02:** no advantage for $S^1$ was found, so its 20-layer training gate is not pursued.

---

## 9. Follow-Up: True-Frequency Check

*The setup and decision rule were written and committed before any run. Results are at the end of this section.*

**Question:** did the networks fail because training did not find the right frequencies? Experiment 1 could not say. This check gives each network the true frequencies at the start. If it still fails, better frequency initialization alone cannot fix the problem in this setup.

This is a test of *why* Experiment 1 failed. It does not reopen the gate or the verdict in section 8, and a pass would not show an advantage for $S^1$.

### Setup

* **Tasks:** 1B (FM wave) decides. 1A (sum of waves) is reported only. Task 2 is left out, because coupling changes the oscillators' speeds, so there is no single set of true frequencies to supply.
* **Models:** `s1_res`, `cos_rand` and `lff_relu` at the main size (about 19,000 parameters).
* **What is supplied:** each first-layer unit gets one of the true frequencies $`\omega_k`$ of its signal, shared out as evenly as possible. Phases and all other weights stay random, as in Experiment 1. The modulation strengths $`\beta`$ and the phases $`\phi`$ are *not* supplied.
* **Two versions:** *trainable*, where the frequencies start at the true values and can move, and *frozen*, where they stay fixed.
* **Settings:** the Experiment 1 grid without `w0`, which no longer applies: `lr` in {0.001, 0.004}, `init_scale` in {0.3, 1}, `wd` in {0.1, 1}. That gives 8 settings, 4,000 steps, no noise. The setting is chosen on the near-future window, as before.
* **Signals:** four new ones (seeds `210..213`), not used in any earlier run.
* **Sanity check:** on Task 1A, a least-squares fit of cosines and sines at the true frequencies must extrapolate almost perfectly. If it does not, the code is wrong.
* **Also recorded:** how far the trainable frequencies move away from the true ones.
* **Time:** 12 jobs of 32 runs, roughly 15 minutes on an Apple M1. This is an estimate from Experiment 1, so time it before launching.

### Decision Rule

A version **passes** if at least one of the three networks reaches a median far-future error **below 0.50 nRMSE on Task 1B**, the same limit as in Experiment 1. There are six chances to pass (three networks, two versions), so a single narrow pass is weak evidence.

| Trainable | Frozen | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Any | Starting at the right frequencies is enough, so finding them is a main obstacle | Run the control below, then search the literature before building anything |
| Fail | Pass | Knowing the frequencies helps only if training cannot move them | Same as above |
| Fail | Fail | Knowing the frequencies is not enough here | Drop the idea of better frequency initialization and stop |

**Control (only after a pass):** run the same networks on the same four signals with random frequencies and the full Experiment 1 grid. The pass counts only if these stay above 0.50. Otherwise, the new signals were simply easier.

**If both versions fail,** the likely remaining reason is too little data: a short training window shows only a few of the ways the three phases can combine. This check would not prove that.

**Limit:** true frequencies are never known in practice. A pass would show what is possible, not give a usable method.

### Results

**Trainable fails, frozen passes, and the control confirms it.** By the rule, knowing the frequencies helps only if training cannot move them.

Code: [`run_true_freq.py`](run_true_freq.py) and [`true_freq_check.ipynb`](true_freq_check.ipynb). Median far-future nRMSE over four signals:

| Model | 1B: random (control) | 1B: true, trainable | 1B: true, frozen | 1A: random | 1A: true, trainable | 1A: true, frozen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `s1_res` | 1.13 | 0.80 | **0.40** | 1.04 | 0.47 | 0.27 |
| `cos_rand` | 1.16 | 1.00 | 0.52 | 1.21 | 0.17 | 0.07 |
| `lff_relu` | 1.04 | 0.84 | 0.64 | 1.05 | 0.24 | 0.08 |

![Far-future error with random, trainable and frozen true frequencies](results/true_freq/true_freq.png)

* **Wrong frequencies are a large part of the failure.** Supplying the true ones lowered the error for every network on both tasks. In the control, none of the 288 runs on Task 1B got below 0.50, so the new signals were not simply easier.
* **Training moves the frequencies away from the truth.** Frozen beat trainable in all six comparisons. On Task 1B the trainable frequencies moved by about 0.03 to 0.04 on average. Over the full horizon of 44 time units, an error of 0.03 adds up to about 1.3 radians.
* **Frequencies are not the whole problem.** With the exact frequencies fixed, the networks still fit the training window about 90 to 460 times better than they extrapolate on Task 1B. Too little data is a possible reason, but this was not tested.
* **The pass is narrow.** One network out of six chances passed, on four signals.
* **This is not an advantage for $S^1$.** Task 1B has the exact form that `s1_res` computes, and the `cos_res` control was not part of this check. On Task 1A, `s1_res` was the worst of the three.
* **Sanity check:** least squares at the true frequencies solved Task 1A (error below $`10^{-14}`$).

**Next, by the rule:** a literature search before building anything. It is in section 10.

---

## 10. Literature Search on Learning Frequencies

*Done in December 2026, after all experiments. It was a web search plus the key sections of the main papers, so it is not a full review. Mallen et al. (2024) was seen only in summary.*

**Verdict:** the problem is well studied, and a published method already does most of what we would have built.

| Question | What the papers report |
| :--- | :--- |
| Is a frequency hard to learn by gradient descent? | Yes. Hayes et al. (2022) call it "often impossible", because the error has many local minima. They propose a workaround. |
| Do networks with periodic activations extrapolate? | Belcák & Wattenhofer (2022) find that they "consistently fail", whether or not the frequencies can be trained. In their noise-free test, `Snake` did better with frozen frequencies than with trainable ones. Recurrent networks did better than both. |
| Does starting from a Fourier transform help? | Disputed. Gashler & Ashmore (2014) do it. Godfrey & Gashler (2017) argue that it is a poor start and train the frequencies instead. |
| Can the frequencies and the shape be learned together? | Yes. Lange et al. (2021) feed a few oscillating phases into a neural network, find the frequencies by a global search with a Fourier transform, and refine them by gradient descent. Mallen et al. (2024) extend this to probabilistic forecasts. |

### What This Means for Our Results

* **Already known:** that these networks fail to extrapolate, that gradient descent struggles with frequencies, and that freezing them can help.
* **Not seen in these papers:** our test with the *true* frequencies, which showed that they are not enough on their own in this setup. This is a small observation, not a new method.
* **An apparent conflict:** Godfrey & Gashler found that freezing *hurt*. In their example the frozen frequencies were wrong for the signal, while ours were exact, so the two results are compatible.

### What May Still Be Open

**Very short recordings of signals with several frequencies.** The synthetic forecasting test in Lange et al. uses one frequency and at least 80 cycles of data. Task 1B has three frequencies and only about 1 to 6 cycles of each. No paper on that case turned up, with two warnings:
* It may be impossible rather than unsolved, because so little data may not determine the signal.
* Signal processing has a large literature on estimating frequencies from short recordings, which this search only touched.

**Possible last test (not planned):** run the method of Lange et al. on Task 1B with the original training window, then with longer ones. If it works once there is enough data, the question is closed.
