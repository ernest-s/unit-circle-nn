# Gap 02 Research Plan: Deep $S^1$ Trainability, Critical Initialization & Signal Propagation

**Project Type:** Independent Classical ML Side Project  
**Status:** Initialization study done: the theory holds, and `cos` shares it ([results](#8-results)). The 20-layer training gate was not pursued, because Gap 03 found no advantage for $S^1$  
**Date:** December 2026

---

## 1. Motivation: Signal Propagation, Phase Collapse & Iterative Oscillator Cost

Across Gaps 01, 04, 05, and 06, all tested networks were shallow ($L = 2$ or $3$ hidden layers). Stacking periodic or unit-circle ($S^1$) layers deeply ($L = 20\text{–}32$ without skip connections) is notoriously fragile (Parascandolo et al., 2017): under naive initialization, deep periodic networks either collapse all inputs onto identical phases (**ordered / phase-collapse regime**) or shatter nearby inputs into uncorrelated high-frequency noise (**chaotic / frequency-explosion regime**).

Meanwhile, recent oscillatory architectures such as **AKOrN** (Miyato et al., ICLR 2025) and **KoPE** (Xiao et al., ICML 2026) stabilize oscillator states by running iterative Kuramoto ODE updates inside each layer—at the cost of $T$ sequential update steps per layer.

### Exact Mean-Field Signal Propagation for Deep $S^1$ Networks
Before training a single model, mean-field theory (Poole et al., 2016; Schoenholz et al., 2017) gives an exact closed-form prediction for a deep feedforward $S^1$ stack without skip connections:

```math
\mathbf{a}^{(\ell+1)} = W^{(\ell)} \mathbf{v}^{(\ell)} + \mathbf{b}^{(\ell)}, \qquad \mathbf{v}^{(\ell)} = \begin{pmatrix}\cos \mathbf{a}^{(\ell)} \\ \sin \mathbf{a}^{(\ell)}\end{pmatrix} \in \mathbb{R}^{2H}, \qquad W^{(\ell)}_{ij} \sim \mathcal{N}\left(0, \frac{\sigma_w^2}{2H}\right)
```

1. **Exact unit norm & constant pre-activation variance:** Because $`\cos^2 a_j + \sin^2 a_j = 1`$ for every neuron, $`\frac{1}{2H}\Vert \mathbf{v}^{(\ell)} \Vert_2^2 = \frac{1}{2}`$ identically at every depth, so pre-activation variance never explodes or vanishes: $`q^{(\ell+1)} = \frac{\sigma_w^2}{2} + \sigma_b^2`$.
2. **Exact state-independent Jacobian multiplier ($`\chi_1`$):** For a single $S^1$ neuron, $`\Vert d\mathbf{v}_j / da_j \Vert_2^2 = \sin^2 a_j + \cos^2 a_j = 1`$ **identically for every $`a_j \in \mathbb{R}`$** (unlike `tanh`, `ReLU`, or even scalar `cos`, whose derivatives vary with the pre-activation). Summing over $H$ incoming phase units gives the exact layerwise gradient/perturbation multiplier:

```math
\chi_1 = \sum_{j=1}^{H} \frac{\sigma_w^2}{2H}\left(\sin^2 a_j^{(\ell)} + \cos^2 a_j^{(\ell)}\right) = \frac{\sigma_w^2}{2}
```

3. **Exact two-input correlation map (phase collapse vs. frequency explosion):** Let $`c^{(\ell)} = \frac{1}{H}\sum_{j=1}^H \cos(a_j^{(\ell)}(x) - a_j^{(\ell)}(x'))`$ be the cosine similarity between two inputs at layer $\ell$. Because $`\frac{1}{H}\Vert \mathbf{v}^{(\ell)}(x) - \mathbf{v}^{(\ell)}(x') \Vert_2^2 = 2(1 - c^{(\ell)})`$, the Gaussian pre-activation difference has variance $`\sigma_w^2(1 - c^{(\ell)})`$, yielding:

```math
c^{(\ell+1)} = \mathbb{E}\left[\cos\big(a^{(\ell+1)}(x) - a^{(\ell+1)}(x')\big)\right] = \exp\left(-\chi_1\big(1 - c^{(\ell)}\big)\right), \qquad \chi_1 = \frac{\sigma_w^2}{2}
```

This single equation predicts three sharp regimes:
* **Ordered / Phase Collapse ($`\chi_1 \lt 1`$, $`\sigma_w \lt \sqrt{2}`$):** $c = 1$ is globally attracting; all inputs collapse to identical phases exponentially fast and squared gradient norms vanish as $`\chi_1^L`$. (Note: standard PyTorch `init = 1.0` uniform weights have $`\sigma_w^2 = 1/3 \implies \chi_1 = 1/6`$, so the gradient norm shrinks by a factor of about 0.4 per layer.)
* **Chaotic / Frequency Explosion ($`\chi_1 \gt 1`$, $`\sigma_w \gt \sqrt{2}`$):** $c = 1$ is unstable; nearby inputs decorrelate to $`c^{\ast} \lt 1`$ and squared gradient norms explode as $`\chi_1^L`$.
* **Criticality / Edge of Chaos ($`\chi_1 = 1`$, $`\sigma_w = \sqrt{2}`$):** $`W_{ij} \sim \mathcal{N}(0, 1/H)`$ (or $`\mathcal{U}[-\sqrt{3/H}, \sqrt{3/H}]`$) places the network at exact criticality with polynomial correlation decay $`1 - c^{(\ell)} \sim 2/\ell`$ and unit expected gradient norm at any depth—matching SIREN's hidden-layer scaling (Sitzmann et al., 2020) for scalar sine.

### The Same Theory Holds for Plain `cos`
With a phase bias drawn uniformly from the circle, averaging over the bias gives $`\mathbb{E}[\cos a \cos a'] = \frac{1}{2}\mathbb{E}[\cos(a - a')]`$ and $`\mathbb{E}[\sin^2 a] = \frac{1}{2}`$. A wide `cos` network therefore has **the same correlation map and the same $`\chi_1 = \sigma_w^2/2`$** as the $S^1$ network. The theory explains how to make deep $S^1$ networks trainable, but gives no reason to expect them to beat `cos`. The only predicted difference is at finite width: the $S^1$ derivative has constant norm, so gradients should vary less between random initializations.

### What Was Known Before This Plan Was Fixed
A small pilot at initialization, with no training: 20 hidden layers, 32 Fashion-MNIST validation images scaled to equal norm, 20 random initializations, width 94 for $S^1$ and 128 for `cos`. $c$ is the mean cosine similarity between different inputs, $R$ is the Kuramoto order parameter across units within one input, and the last two columns describe the gradient norm at layer 1 divided by that at layer 20.

| Network | $c$ at layer 5 | $c$ at layer 20 | $R$ at layer 20 | Gradient ratio (median) | Spread of its log |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $S^1$, critical, random bias | 0.769 | 0.923 | 0.097 | 1.01 | 0.18 |
| `cos`, critical, random bias | 0.773 | 0.931 | 0.061 | 0.86 | 0.28 |
| $S^1$, PyTorch default | 1.000 | 1.000 | 0.101 | 4.0e-8 | 0.35 |
| $S^1$, critical, `ToroidalNorm` (centering only) | 0.338 | 0.206 | 0.091 | 2.6e3 | 0.84 |
| $S^1$, `LayerNorm` after the random bias | 1.000 | 1.000 | 0.586 | 8.5e-7 | 0.47 |
| $S^1$, `LayerNorm` before the random bias | 0.795 | 0.927 | 0.094 | 0.96 | 0.37 |
| `cos`, `LayerNorm` before the random bias | 0.781 | 0.928 | 0.070 | 0.89 | 0.41 |

The correlation map matched simulation over 32 layers with a mean absolute error of about 0.01. This led to three changes:

1. **$R$ does not measure phase collapse.** It compares units within one input, while collapse means different inputs reaching the same phases. $R$ is about 0.10 in both the healthy and the fully collapsed network. This plan uses $c$ instead.
2. **`ToroidalNorm` is dropped as a proposed method.** The original version subtracted the circular mean phase and divided by a spread computed from $R$.
   * With random phases $R$ is close to zero, so the mean angle is poorly defined and changes sharply with the input. Centering made gradients about 2,600 times larger over 20 layers.
   * The mean angle jumps by $`2\pi`$ at its branch cut. After dividing by the spread, that is no longer a full turn, so the output jumps too. The layer is not singularity-free.
3. **`LayerNorm` must come before the random phase bias.** Applied after it, the bias dominates the variance, the effective $`\chi_1`$ falls to about 0.23, and the network collapses. That would have been an unfair baseline.

A single short training check (6 epochs, validation data only, four learning rates) also showed that $S^1$ with the default initialization reached at most 21% accuracy, against 87% with the critical one.

**Core Research Question:** Does the mean-field theory correctly predict signal propagation in deep $S^1$ networks at finite width, and does $S^1$ differ from plain `cos` in any way that could matter for training?

---

## 2. Fairness Rules (Carried Over from Gaps 04–06)

1. **Matched parameter counts (within 1%):** for 20 hidden layers on Fashion-MNIST, `cos` at $H = 128$ has 415,498 parameters and `s1` at $`H_s = 94`$ has 413,234 (0.5% fewer; a width of 93 would be 2.5% fewer). Models with `LayerNorm` have extra parameters and get their own widths.
2. **Same treatment for `s1` and `cos`:** both use critical weights, a uniform random phase bias, and `LayerNorm` before that bias when it is used.
3. **No skip connections,** because they hide the effects being studied.
4. **Theory is judged separately from accuracy.** The initialization study makes no claim about trained performance.

---

## 3. Experimental Suite

### Experiment 1 (Run Now): Initialization Study, No Training
Takes a few minutes. It repeats the pilot with new random initializations, more widths and more weight scales.

* **Sweep:** depth 1 to 32, $`\sigma_w \in \lbrace 0.8, 1.1, \sqrt{2}, 1.8, 2.5 \rbrace`$, widths 64, 128, 256 and 512, for `s1` and `cos`, on 64 Fashion-MNIST validation images scaled to equal norm. 50 initializations per setting, with seeds not used in the pilot.
* **Parameter-matched comparison:** `s1` at width 94 against `cos` at width 128, at 20 layers.
* **Definition of $`c^{(\ell)}`$:** the cosine similarity between the layer's *outputs* for two inputs, for both models, as in the pilot. For `s1` this equals the mean of $`\cos(a_j - a'_j)`$. For `cos` the two agree only on average over the random bias, so that phase version is saved as well.
* **Measured:** $`c^{(\ell)}`$, $`R^{(\ell)}`$, and the gradient norm at layer 1 divided by that at the last layer (median and spread of its log).
* **Normalization check:** `LayerNorm` before and after the random bias, and `ToroidalNorm` centering, to confirm the pilot.

### Experiment 2 (Not Pursued): 20-Layer Training Gate on Fashion-MNIST
**Runs only if Gap 03 finds an advantage for $S^1$.** Without one, there is little reason to make $S^1$ networks deep, and the theory above predicts no advantage over `cos`.

* **Training:** same split and optimizer as Gap 05 (55k / 5k / 10k, AdamW with cosine decay, 25 epochs, batch size 256). Diverged runs count as 10% accuracy.
* **Tuning:** `lr`, `wd` and `init_scale` on seeds `100, 101`, on validation accuracy only, until the best setting is inside the grid. Evaluation on seeds `0..4`.
* **Time:** about 2.5 to 3 hours on an Apple M1, from a measured 14 seconds per run (18 runs at once) and about 40 settings per model.

### Experiment 3 (Only if Experiment 2 Passes): Comparison with Iterative Kuramoto Networks
Compare a deep $S^1$ stack with an AKOrN-style network (Miyato et al., 2025) at equal parameters, on accuracy and inference time. Task, sizes and margins will be fixed before running.

---

## 4. Models Compared

| Model | Hidden layer | Initialization | Role | Experiment |
| :--- | :--- | :--- | :--- | :---: |
| **`s1_crit`** | `Linear -> + bias -> [cos, sin]` | Critical | Primary $S^1$ model | 1, 2 |
| **`cos_crit`** | `Linear -> + bias -> cos` | Critical | Same theory, without the pair | 1, 2 |
| `s1_ln` | `Linear -> LayerNorm -> + bias -> [cos, sin]` | Critical | Normalized $S^1$ | 1, 2 |
| `cos_ln` | `Linear -> LayerNorm -> + bias -> cos` | Critical | Normalized `cos` | 1, 2 |
| `s1_naive` | `Linear -> [cos, sin]` | PyTorch default | Shows the collapse | 1, 2 (diagnostic) |
| `s1_tnorm` | `Linear -> + bias -> centering -> [cos, sin]` | Critical | Confirms the pilot | 1 |
| `relu_he` | `Linear -> ReLU` | He | Critical ReLU | 2 |
| `relu_ln` | `Linear -> LayerNorm -> ReLU` | He | Normalized ReLU | 2 |
| `gelu_ln` | `Linear -> LayerNorm -> GELU` | He | Smooth baseline | 2 |
| `tanh_crit` | `Linear -> tanh` | Critical for `tanh` | Bounded baseline | 2 |
| *References* | 3-layer `relu`, 20-layer `gelu_res` | Standard | Not in the gate | 2 |

"Bias" means a phase bias drawn uniformly from $`[0, 2\pi)`$. "Critical" means $`\sigma_w = \sqrt{2}`$ for `s1` and `cos`.

---

## 5. Falsifiable Hypotheses & Decision Rules

### Experiment 1: Theory Checks
The pilot suggests that all of these will hold, so this is a confirmation, not a blind test.

* **T1 (Correlation map):** at every tested width and weight scale, the mean absolute error over 32 layers between $`c^{(\ell)}`$ and the closed-form map is at most 0.03 (median over initializations). The map starts from the measured value at layer 1.
* **T2 (Stable gradients):** at 20 layers, the median gradient ratio of `s1_crit` is between 0.2 and 5.
* **T3 (Same as `cos`):** at equal width, the median $`c^{(\ell)}`$ of `s1_crit` and `cos_crit` differ by at most 0.03 at every depth.
* **T4 (Less gradient variation):** the spread of the log gradient ratio is smaller for `s1_crit` than for `cos_crit`, both at equal width and at equal parameters.

| Result | Conclusion |
| :--- | :--- |
| T1, T2 and T3 hold | The theory works, and `cos` shares it. T4 says whether $S^1$ has any advantage at initialization |
| T1 or T2 fails | The theory is not accurate enough at these widths. Report where it breaks down |
| T1 and T2 hold, T3 fails | $S^1$ and `cos` differ at finite width. Reconsider running Experiment 2 |

T4 alone is not a practical advantage. That would need Experiment 2.

### Experiment 2: Training Gate (Only if It Runs)
"Better" means at least **0.50 points** higher median test accuracy **and** a win on at least 4 of 5 paired seeds.

* **P1 (Trainability):** median accuracy of `s1_crit` is within 1.5 points of the 3-layer `relu` reference.
* **P2 (Advantage):** `s1_crit` is better than **all six** baselines: `cos_crit`, `cos_ln`, `relu_he`, `relu_ln`, `gelu_ln` and `tanh_crit`.

| P1 | P2 | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Pass | Deep $S^1$ networks have a real advantage | Experiment 3 |
| Pass | Fail | Deep $S^1$ networks train, but without an advantage. A tie with `cos` counts here | Stop and write up as negative |
| Fail | Any | Critical initialization is not enough | Stop and write up as negative |

`s1_crit` is the only primary $S^1$ model. `s1_ln` and `s1_naive` are reported but do not decide the gate.

---

## 6. Execution Plan

1. **Read prior art:** Poole et al. (2016), Schoenholz et al. (2017), Sitzmann et al. (2020, initialization sections) and Parascandolo et al. (2017). Also check work on random Fourier features (Rahimi & Recht, 2007) and deep kernels (Duvenaud et al., 2014): the correlation map is a Gaussian kernel applied repeatedly, so it may already be known. Do not claim it as new before checking.
   * **Only partly done.** The Poole, Schoenholz and SIREN papers were searched for the map, and it was not found in this form. They were not read in full, and the other three were not checked. No claim of novelty is made.
2. **Build `deep_s1_lib.py` and `test_deep_s1_lib.py`,** with these tests:
   * weight variance, and unit norm of every $S^1$ output;
   * parameter counts within 1%;
   * the gradient ratio against a direct `torch.autograd` calculation;
   * `LayerNorm` applied before the phase bias.
3. **Run Experiment 1** and summarize it in `init_experiments.ipynb`.
4. **Experiment 2 only if Gap 03 passes.** Otherwise mark the training part "not pursued", with the reason.

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Poole, B., Lahiri, S., Raghu, M., Sohl-Dickstein, J., & Ganguli, S. (2016).** *Exponential expressivity in deep neural networks through transient chaos.* **NeurIPS 2016**. [PDF](../papers/poole2016_transient_chaos.pdf) · [arXiv:1606.05340](https://arxiv.org/abs/1606.05340)
2. **Schoenholz, S. S., Gilmer, J., Ganguli, S., & Sohl-Dickstein, J. (2017).** *Deep Information Propagation.* **ICLR 2017**. [PDF](../papers/schoenholz2017_deep_information_propagation.pdf) · [arXiv:1611.01232](https://arxiv.org/abs/1611.01232)
3. **Parascandolo, G., Huttunen, H., & Virtanen, T. (2017).** *Taming the waves: sine as activation function in deep neural networks.* **ICLR 2017 submission** (OpenReview).
4. **Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., & Wetzstein, G. (2020).** *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
5. **Miyato, T., Löwe, S., Geiger, A., & Welling, M. (2025).** *Artificial Kuramoto Oscillatory Neurons (AKOrN).* **ICLR 2025 Oral**. [PDF](../papers/miyato2025_akorn.pdf) · [arXiv:2410.13821](https://arxiv.org/abs/2410.13821)
6. **Xiao, W., Wang, Y., Han, J., Shan, S., & Li, Y. (2026).** *Kuramoto Oscillatory Phase Encoding (KoPE).* **ICML 2026**. [PDF](../papers/xiao2026_kope.pdf) · [arXiv:2604.07904](https://arxiv.org/abs/2604.07904)
7. **Rahimi, A., & Recht, B. (2007).** *Random Features for Large-Scale Kernel Machines.* **NeurIPS 2007**.
8. **Duvenaud, D., Rippel, O., Adams, R. P., & Ghahramani, Z. (2014).** *Avoiding pathologies in very deep networks.* **AISTATS 2014**. [arXiv:1402.5836](https://arxiv.org/abs/1402.5836)

---

## 8. Results

**Experiment 1: T1, T2 and T3 hold, and T4 holds weakly.** The mean-field theory describes deep $S^1$ networks well at initialization, but it describes plain `cos` networks equally well. It gives no reason to expect a deep $S^1$ network to win. No network was trained.

Code: [`run_init.py`](run_init.py) and [`init_experiments.ipynb`](init_experiments.ipynb). 50 random networks per setting.

| Check | Limit | Result | Holds? |
| :--- | :--- | :--- | :---: |
| **T1:** error of the correlation map for `s1` | at most 0.03 | at most 0.012 at every width and weight scale | Yes |
| **T2:** gradient ratio of critical `s1` over 20 layers | 0.2 to 5 | 1.00 (from 0.65 to 1.58 across networks) | Yes |
| **T3:** largest difference in $c$ between `s1` and `cos` | at most 0.03 | 0.017 | Yes |
| **T4:** gradients vary less for `s1` than for `cos` | smaller spread | smaller in all 5 comparisons, clearly in only 2 | Weakly |

![Similarity between inputs by depth, theory and simulation](results/init.png)

* **The map works for `cos` as well.** Its error is up to about three times that of `s1` and reaches 0.031 at the smallest width (64, at $`\sigma_w = 1.8`$).
* **T4 in numbers:** at equal parameters, the spread of the log gradient ratio is 0.17 for `s1` and 0.19 for `cos`. The 95% interval for the ratio of the two is 0.64 to 1.14, so there may be no difference. At equal width, the interval excludes 1 only at widths 128 and 512. The pilot had suggested a larger effect.

### Normalization, at Equal Parameters and 20 Layers

| Network | $c$ at layer 20 | $R$ at layer 20 | Gradient ratio (median) |
| :--- | :---: | :---: | :---: |
| `s1`, critical | 0.921 | 0.084 | 1.00 |
| `s1`, PyTorch default | 1.000 | 0.104 | 3.9e-8 |
| `s1`, `LayerNorm` before the bias | 0.922 | 0.077 | 1.02 |
| `s1`, `LayerNorm` after the bias | 1.000 | 0.584 | 8.4e-7 |
| `s1`, `ToroidalNorm` centering | 0.171 | 0.087 | 4.4e3 |

This confirms the pilot: $R$ does not detect collapse, centering destabilizes the network, and `LayerNorm` must come before the random bias. `cos` behaves the same way in every row.

### Notes and Limits

* **A first run on the Mac's GPU was discarded.** Repeating the same seeds gave different gradients, and 64 of 2,900 gradient ratios were missing. In that run T4 failed at width 512. All results here come from the CPU, where repeated runs are identical. The training code of Gaps 03 and 05 was checked for the same fault, and its GPU gradients were repeatable and matched the CPU.
* **This was a confirmation, not a blind test,** because the pilot had already suggested the outcome.
* **Initialization only.** Training changes the weights, so this says nothing about final accuracy.

**Experiment 2 (20-layer training) is not pursued.** It depended on Gap 03 finding an advantage for $S^1$, and [it did not](../03_periodic_extrapolation/NOTES.md#8-results). Whether deep $S^1$ networks beat other deep networks after training therefore remains untested.
