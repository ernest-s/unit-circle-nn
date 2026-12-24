# Gap 05 Research Plan: Outlier-Free Extreme Phase Quantization (2–4 Bit)

**Project Type:** Independent Classical ML Side Project  
**Status:** Concluded (negative): both primary tests failed, so Task B and step 5 were not run ([results](#8-results))  
**Date:** December 2026

---

## 1. Motivation: Outliers vs. Boundedness vs. Circle Geometry

Extreme low-bit activation quantization (2–4 bits) in standard Euclidean neural networks (`ReLU`, `GELU`, `SiLU`) is bottlenecked by **unbounded dynamic ranges and activation outliers** (in large Transformers, Sun et al. (2024) find a few extreme values in the residual stream). Even a handful of extreme values inflates a uniform quantizer's step size and wastes most of the $`2^b`$ bins on near-empty tails, forcing modern quantizers to add per-layer calibration (PTQ) or learned clipping/step-size parameters such as **PACT** (Choi et al., 2018) and **LSQ** (Esser et al., 2020).

Unit-circle ($S^1$) phase activations offer a different quantization geometry:

```math
\hat{\Phi} = \Delta_\phi \cdot \mathrm{round}\left(\frac{\Phi}{\Delta_\phi}\right), \qquad \Delta_\phi = \frac{2\pi}{2^b}, \qquad \hat{\mathbf{v}} = \begin{pmatrix}\cos\hat{\Phi} \\ \sin\hat{\Phi}\end{pmatrix} \in \Omega_{2^b} \subset S^1
```

where $`\Omega_{2^b}`$ is the set of $`2^b`$-th roots of unity (4, 8, or 16 discrete points on $S^1$ for $b = 2, 3, 4$ bits). Because $\cos$ and $\sin$ are strictly $`2\pi`$-periodic:
1. **Zero activation outliers & zero clipping range:** Every pre-activation $`\Phi \in \mathbb{R}`$ wraps modulo $`2\pi`$ onto the same fixed $`2^b`$-level grid with **no scale parameter** and **no calibration dataset**.
2. **Non-vanishing STE gradients:** Under the Straight-Through Estimator ($`\partial \hat{\Phi} / \partial \Phi = 1`$), the gradient never clips to zero at boundaries (unlike `tanh`, `ReLU6`, `PACT`, or `LSQ`), propagating a unit-norm tangent direction around $S^1$:

```math
\frac{\partial \mathcal{L}}{\partial \Phi} = -\sin(\hat{\Phi})\,\frac{\partial \mathcal{L}}{\partial \hat{v}_1} + \cos(\hat{\Phi})\,\frac{\partial \mathcal{L}}{\partial \hat{v}_2}
```

3. **One $b$-bit index per neuron:** Between layers, each unit can be stored or communicated as a single $b$-bit integer index $`q = \mathrm{round}(\Phi/\Delta_\phi) \bmod 2^b \in \lbrace 0, \dots, 2^b - 1 \rbrace`$—the same activation storage cost per unit as a $b$-bit scalar—before decoding to $`(\cos\hat{\Phi}, \sin\hat{\Phi})`$.

### Four Confounders That Must Be Controlled Upfront
To avoid testing a straw man, this plan treats four objections as first-class experimental controls:

1. **Boundedness vs. $S^1$ geometry (`tanh` control):** `tanh` is *also* strictly bounded in $[-1, 1]$ with zero unbounded outliers. Beating naive `ReLU` proves nothing about the unit circle unless `s1_phase` also beats **`tanh_fixed`** (uniform $[-1, 1]$ quantization, zero learned scale) and **`tanh_lsq`** (learned step size).
2. **Absolute accuracy vs. relative drop:** A weak FP32 model often looks "more quantization-robust" because it has less accuracy to lose. **Absolute quantized test performance**—not relative drop from FP32—decides the gate.
3. **Hardware realism & parameter/bit accounting:** Decoding $H_s$ phase indices into $`2 H_s`$ values $`(\cos\hat{\Phi}, \sin\hat{\Phi})`$ doubles the outgoing weight count per unit, and at $b \ge 3$ requires a tiny $`2^b`$-entry lookup table (LUT) rather than native INT×INT tensor-core GEMMs (only $b = 2$ on the unshifted grid $`\lbrace (\pm 1, 0), (0, \pm 1) \rbrace`$ is strictly multiplication-free signed 1-hot). We therefore match **total trainable parameters** strictly (which actually gives `s1_phase` **20–33% fewer activation bits per layer** than scalar baselines), and do not claim native INT-GEMM speedups without LUT/phasor hardware.

4. **Periodicity vs. $S^1$ geometry (`cos` control):** a plain `cos` unit is also bounded, periodic and needs no learned scale, and it beat the $S^1$ models in Gap 01 and on the oscillator task in Gap 04. `s1_phase` must beat **`cos_fixed`** too, or the gain cannot be credited to the circle.

### What Was Known Before This Plan
Rounding noise as a share of signal energy, for normally distributed pre-activations (mean 0, variance 1) and the best step size for each learned grid. No network was trained. For `s1_phase`, phases are assumed uniform on the circle.

| Quantizer | 2 bits | 3 bits | 4 bits |
| :--- | :---: | :---: | :---: |
| **`s1_phase`** | 0.199 | 0.051 | 0.013 |
| ReLU, unsigned | 0.047 | 0.013 | 0.004 |
| GELU, signed without offset (not used) | 0.223 | 0.072 | 0.034 |
| GELU, with offset | 0.066 | 0.021 | 0.008 |
| `tanh`, symmetric levels, learned step | 0.052 | 0.013 | 0.003 |
| `tanh`, fixed levels ending at ±1 | 0.092 | 0.017 | 0.004 |

* **Phase rounding is coarser, not finer.** `s1_phase` needs about one more bit than ReLU for the same relative noise. Having no outliers can only help where the baselines really have them.
* **Noise is not accuracy,** so this does not settle the question, but it makes a 2-bit PTQ win unlikely. P1 therefore uses 3 bits.

**Core Research Question:** Under matched trainable parameter budgets, does zero-scale uniform phase quantization onto the $`2^b`$-th roots of unity ($b \in \lbrace 2, 3, 4 \rbrace$) outperform both **learned-scale unbounded activations** (`ReLU`/`GELU` with MSE-calibrated PTQ or LSQ QAT) and **bounded controls** (`tanh` and `cos`) on non-periodic ML tasks?

---

## 2. Fairness Rules (Carried Over from Gaps 04 & 06)

1. **Activation quantization first (`W32Ab`: FP32 weights, $b$-bit activations):** Keep weights in FP32 for the gate to isolate activation quantization cleanly without confounding weight-quantization error. Joint `W4Ab` quantization is reserved for step 5 if the gate passes.
2. **Matched parameter counts (within 1%):** Count every trainable parameter, including biases, LayerNorm affine weights, and learned step sizes and offsets. Because `s1_phase` outputs 2 channels per phase unit, its hidden width $`H_s`$ is reduced accordingly—simultaneously giving it *fewer* activation bits per layer than scalar baselines.
3. **Fair Euclidean PTQ (no min-max straw man):** For post-training quantization of FP32 `relu`, `gelu`, and `tanh`, calibrate each layer's step size (and offset for `gelu`) on training examples by minimizing layerwise quantization MSE (`*_mse`). Report naive min-max PTQ only as a diagnostic to visualize outlier sensitivity; **MSE-calibrated PTQ** is the gate baseline.
4. **Fair Euclidean QAT (LSQ):** Give `relu`, `gelu`, and `tanh` per-layer trainable step sizes with Esser et al. (2020) gradient scaling (`1 / sqrt(N * Q_p)`). `gelu` also gets a learned offset, as in LSQ+ (Bhalgat et al., 2020), because GELU never goes below about -0.17 and a signed grid would waste half of its four levels at 2 bits. Also include `tanh_fixed` and `cos_fixed` (no learned scale) to match `s1_phase`'s zero-scale simplicity.
5. **Interior-verified tuning on separate seeds:** Tune `lr`, `wd`, and `init_scale` (plus phase-bias init for `s1_phase` and `cos`) on seeds `100, 101` until the best config sits strictly inside the search grid; evaluate on fresh seeds `0..4`.
   * **Both phase initializations (random and zero) are searched for `s1_phase` and `cos`,** so these two models get about twice as many settings as the others.
   * **Always tune on the validation split, never on test.** The dataset is fixed here, so seeds change only the initialization and batch order.
   * **PTQ models are tuned on FP32 validation accuracy,** then quantized without further choices. QAT models are tuned on their quantized validation accuracy.
6. **Outlier diagnostics mandatory:** Log per-layer FP32 activation kurtosis and max-to-RMS ratio for every model on each task run, so we know whether outliers actually occurred.
7. **Primary metric is absolute quantized performance:** Report FP32 accuracy/loss, quantized accuracy/loss, and the FP32-to-quantized gap, but apply the gate strictly to **absolute quantized performance**.

---

## 3. Experimental Suite

Two standard non-periodic benchmarks: a small MLP, which alone decides the gate, and a small Transformer, which runs only if the gate passes.

**Why the Transformer is not in the gate:** a similar model took about 104 ms per step on the Apple M1, or 4.3 minutes per run. Tuning every model fully would take roughly 40 to 70 hours. The MLP takes about 5 to 9 seconds per run.

### Experiment 1 (Gate — Task A): 4-Layer MLP on Fashion-MNIST
A clean, fast vision classification benchmark with zero periodic inductive bias.

* **Architecture:** `784 -> H -> H -> H -> 10` (3 hidden layers, no LayerNorm, so activation scales are not masked; same structure for all models).
* **Parameter budget:** Baseline scalar width $H = 256$ (~335K params, $`768 b`$ hidden activation bits/sample). `s1_phase` width $`H_s = 206`$ (~336K params, within 0.3%, $`618 b`$ hidden activation bits/sample — 19.5% fewer bits).
* **Training:** Standard train/val/test split (55k / 5k / 10k), AdamW with cosine decay, 25 epochs, batch size 256.
* **Regimes evaluated in gate:**
  1. **FP32 + PTQ ($`b \in \lbrace 4, 3, 2 \rbrace`$):** Train FP32 once per seed, log activation kurtosis and max/RMS, then evaluate zero-calibration PTQ (`s1_phase`, `tanh_fixed`, `cos_fixed`) vs. MSE-calibrated PTQ (`relu_mse`, `gelu_mse`, `tanh_mse`) on 1,024 training examples. Only $b = 3$ counts towards P1.
  2. **2-bit QAT (W32A2, 4 levels):** Train from scratch with STE quantization at $b = 2$ bits (the harshest regime where differences are largest).
* **Metric:** Test classification accuracy (%) — median across 5 seeds.

### Experiment 2 (Task B, Only if Gate Passes): 4-Layer Causal Transformer (Tiny-GPT) FFN on TinyShakespeare
A small modern residual Transformer where activations may develop heavier tails than in a shallow MLP. Sun et al. (2024) found their extreme values in the residual stream of much larger models, while this plan quantizes only the FFN hidden activations, so check the logged max/RMS before crediting any result to outliers.

* **Architecture:** 4-layer Pre-LN causal Transformer (`d_model = 128`, 4 heads, context length 128, character-level vocabulary of 65). Embeddings, LayerNorm, causal self-attention, residual stream, and output head are **identical** across all models; **only the FFN hidden activation + quantizer** changes (`128 -> H -> [Act + Quant] -> 128`).
* **Parameter budget:** Baseline FFN width $H = 512$ (131.7K params/FFN, ~850K total params, $`512 b`$ FFN activation bits/token/layer). `s1_phase` FFN width $`H_s = 342`$ (131.8K params/FFN, within 0.07%, $`342 b`$ activation bits/token/layer — 33% fewer bits).
* **Training:** TinyShakespeare (90% train / 5% val / 5% test split by contiguous blocks), AdamW with cosine decay, 2,500 steps, batch size 64.
* **Tuning budget:** 9 settings (3 values of `lr` by 3 of `init_scale`, with `wd` taken from Task A) on one tuning seed, the same for every model. If a best setting is on the edge of the grid, say so. About 5 hours for PTQ and 6 for QAT.
* **Regimes (only those whose primary test passed on Task A):**
  1. **FP32 + PTQ ($`b \in \lbrace 4, 3, 2 \rbrace`$):** Train FP32 once per seed, log per-layer FFN activation kurtosis and max/RMS, then evaluate zero-calibration PTQ vs. MSE-calibrated PTQ (64 training sequences).
  2. **2-bit QAT (W32A2, 4 levels):** Train from scratch with 2-bit quantized FFN activations.
* **Metric:** Test bits-per-character (`bpc = cross_entropy / ln(2)`, lower is better) — median across 5 seeds.

### Experiment 3 (Step 5 — Only if Gate Passes)
1. **Full QAT bit-width sweep ($`b \in \lbrace 4, 3, 2 \rbrace`$)** on both tasks.
2. **Phase-rounded cosine (`cos_phase`):** round the phase as in `s1_phase`, but output only $`\cos\hat{\Phi}`$, at equal width $H$. Together with `cos_fixed` from the gate, this separates **rounding the phase** from **having a 2D output**.
3. **Activation-bit-matched check (`s1_phase_eqbits`):** Run `s1_phase` at width $`H_s = H`$ (labeled explicitly as unequal-parameter) only where parameter-matched `s1_phase` loses narrowly outside the primary tests (another bit width, or Task B), to check whether width shrinkage caused the loss.
4. **Joint weight + activation quantization (`W4A2`, `W4A3`, `W4A4`):** Add 4-bit symmetric LSQ weight quantization to verify whether any activation advantage survives when weights are also low-bit.
5. **Phase-grid alignment check at $b = 2$:** Compare unshifted roots $`\lbrace 0, \pi/2, \pi, 3\pi/2 \rbrace`$ (multiplication-free 1-hot signed) vs. half-shifted $`\lbrace \pi/4, 3\pi/4, 5\pi/4, 7\pi/4 \rbrace`$ (equivalent to 2× 1-bit signs) in PTQ and QAT.

---

## 4. Models Compared

| Model | Hidden Block (`W32Ab`) | Quantizer (PTQ / QAT) | Learned Scale? | Role | Stage |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`s1_phase`** | `Linear -> Q_S1(b) -> [cos, sin]` | Fixed uniform $`2^b`$ roots of unity (STE) | No | Proposed $S^1$ unit | Gate |
| **`relu_lsq`** | `Linear -> ReLU -> Q_u(b)` | Unsigned MSE-clip (PTQ) / LSQ (QAT) | Yes | Standard unbounded baseline | Gate |
| **`gelu_lsq`** | `Linear -> GELU -> Q_a(b)` | MSE-fitted step and offset (PTQ) / LSQ+ (QAT) | Yes | Standard Transformer baseline | Gate |
| **`tanh_lsq`** | `Linear -> tanh -> Q_s(b)` | Symmetric MSE-clip (PTQ) / LSQ (QAT) | Yes | Bounded Euclidean control (scaled) | Gate |
| **`tanh_fixed`** | `Linear -> tanh -> Q_fixed(b)` | Fixed uniform $[-1, 1]$ grid (STE) | No | Bounded Euclidean control (zero-scale) | Gate |
| **`cos_fixed`** | `Linear -> cos -> Q_fixed(b)` | Fixed uniform $[-1, 1]$ grid (STE) | No | Bounded periodic control (zero-scale) | Gate |
| `cos_phase` | `Linear -> Q_S1(b) -> cos` | Fixed uniform phase grid (STE) | No | Phase rounding without the 2D output | Step 5 |

In PTQ, the `*_lsq` models appear as `relu_mse`, `gelu_mse` and `tanh_mse`. `tanh_mse` and `tanh_fixed` quantize the same trained FP32 network.

**Exact quantization definitions:**
* **`s1_phase`:** $`\hat{\Phi} = \Delta_\phi \cdot \mathrm{round}(\Phi / \Delta_\phi)`$ with $`\Delta_\phi = 2\pi / 2^b`$, forward output $`[\cos\hat{\Phi}, \sin\hat{\Phi}]`$, backward STE $`\partial \hat{\Phi}/\partial \Phi = 1`$. Initialize phase bias $`b_j \sim \mathcal{U}[0, 2\pi)`$ (compare against $b_j = 0$ during tuning, for `cos` as well).
* **Unsigned uniform (`relu`):** $`Q_u(x; s) = s \cdot \mathrm{round}(\mathrm{clip}(x/s, 0, 2^b - 1))`$ with $`2^b`$ levels ($`0, 1, \dots, 2^b - 1`$).
* **Asymmetric uniform (`gelu`):** $`Q_a(x; s, \beta) = \beta + s \cdot \mathrm{round}(\mathrm{clip}((x - \beta)/s, 0, 2^b - 1))`$ with learned (QAT) or fitted (PTQ) step $s$ and offset $`\beta`$, as in LSQ+.
* **Symmetric uniform (`tanh_lsq`):** $`Q_s(x; s) = s \cdot (k + 1/2)`$ with $`k = \mathrm{clip}(\lfloor x/s \rfloor, -2^{b-1}, 2^{b-1} - 1)`$. The $`2^b`$ levels are symmetric around zero, for example $`\pm s/2, \pm 3s/2`$ at 2 bits.
* **Fixed uniform (`tanh_fixed`, `cos_fixed`):** the same symmetric grid with $`s = 2/(2^b - 1)`$, so the outer levels are exactly -1 and 1 (at 2 bits: $`\pm 1/3, \pm 1`$).
* **LSQ gradient scaling (Esser et al., 2020):** Scale the gradient of step size $s$ by $`g = 1 / \sqrt{N_{\mathrm{elem}} \cdot Q_p}`$, and initialize $`s = 2 \cdot \mathbb{E}[\vert x \vert] / \sqrt{Q_p}`$ from the first batch (for `gelu`, use the MSE-fitted step and offset, as LSQ+ recommends).

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means **both** a practical effect size on the median across 5 fresh seeds **and** a win on **at least 4 of 5 paired seeds**:
* **Task A (Fashion-MNIST):** at least **+0.50 percentage points** higher median test accuracy.
* **Task B (TinyShakespeare):** at least **0.020 bpc** lower median test BPC.

### Primary (these decide the gate, on Task A only)
* **P1 (Calibration-free PTQ, 3 bits):** zero-calibration `s1_phase` is better than **all five** baselines (`relu_mse`, `gelu_mse`, `tanh_mse`, `tanh_fixed`, `cos_fixed`), and its median FP32 accuracy is within 1.0 pp of the best FP32 model.
* **P2 (QAT, 2 bits):** zero-scale `s1_phase` is better than **all five** baselines (`relu_lsq`, `gelu_lsq`, `tanh_lsq`, `tanh_fixed`, `cos_fixed`).

Each primary test uses one bit width and one task, chosen in advance, so `s1_phase` gets only one chance at each. PTQ at 2 and 4 bits is reported as secondary.

### Secondary (reported, do not decide the gate)
* **H1 (Outlier link, only if Task B runs):** On whichever task exhibits higher FP32 activation kurtosis / max-to-RMS ratio (predicted: Task B Tiny-GPT > Task A Fashion-MNIST), the gap between unbounded baselines (`relu`, `gelu`) and bounded models (`tanh`, `cos`, `s1_phase`) widens more sharply in PTQ.
* **H2 (Decomposition):** Report explicitly whether `s1_phase` beats `relu`/`gelu`, and whether `tanh` (boundedness) or `cos_fixed` (periodicity) already captures most or all of that gain.
* **H3 (Zero-scale stability):** Measure training divergence rate across the hyperparameter tuning grid for zero-scale `s1_phase` vs. `relu_lsq` / `gelu_lsq` at 2 bits.
* **H4 (Transformer, only if the gate passes):** each primary test that passed on Task A also passes on Task B, using the 0.020 bpc margin and an FP32 allowance of 0.04 bpc for P1.

### Gate Decision Rule (fixed before any evaluation run)

| P1 (PTQ) | P2 (2-bit QAT) | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Pass | `s1_phase` beats scaled, bounded and periodic baselines in both regimes on Task A | Run Task B (both regimes), then step 5 |
| Pass | Fail | Useful only for calibration-free PTQ | Run Task B (PTQ only), then the PTQ parts of step 5 |
| Fail | Pass | Useful only when trained at 2 bits | Run Task B (QAT only), then the QAT parts of step 5 |
| Fail | Fail | Not supported | Stop and write up as negative |

**If a test fails,** the write-up says which baselines `s1_phase` failed to beat:
* **Loses to or ties `cos_fixed`, beats the rest:** periodicity explains the gain, not the circle.
* **Loses to or ties `tanh`, beats `relu` and `gelu`:** boundedness explains the gain.
* **Beats `tanh`, but not `relu` or `gelu`:** better than another bounded unit, but no practical advantage.
* **Beats none of them:** no advantage at all.

---

## 6. Execution Plan

1. **Read core prior art first:** **WrapNet** (Ni et al., 2021), **LSQ** (Esser et al., 2020), **LSQ+** (Bhalgat et al., 2020), **PACT** (Choi et al., 2018), **BiPer** (Vargas et al., 2024), **Deep Phasor Networks** (Olin-Ammentorp & Bazhenov, 2021), and **Noest (1988)** (`../papers/noest1988_phasor_neural_networks.pdf`).
   * **Done before the gate. None of them answers this question,** so the plan is unchanged. Noest and Deep Phasor Networks were read in their main sections, and WrapNet, BiPer, LSQ and LSQ+ were searched for their methods. PACT was not read.
   * **Noest (1988)** uses roots of unity as neuron states, but in an associative memory with fixed Hebbian couplings, not a network trained by gradients.
   * **Deep Phasor Networks** train continuous phases. With one hidden layer they scored below ReLU on Fashion-MNIST (83.7% against 85.7%). No rounding of phases was found.
   * **WrapNet** applies a cyclic function to the integer sum before a standard ReLU, to survive overflow. **BiPer** binarizes *weights* with a square wave.
   * This covers a few papers, not the whole literature, so it is not enough to claim novelty.
2. **Build `quant_lib.py` + `test_quant_lib.py`:**
   * Implement exact `s1_phase`, `lsq_quant` (with optional offset), `fixed_quant`, and per-layer MSE PTQ calibration.
   * Unit tests:
     * Verify `s1_phase` forward activations take **at most $`2^b`$ distinct unit-norm states** ($`\Vert\hat{\mathbf{v}}\Vert_2 = 1`$ to float32 precision).
     * Verify the fixed and symmetric grids have exactly $`2^b`$ levels, symmetric around zero, and that rounding noise matches the table in section 1.
     * Verify STE backward passes non-zero finite gradients through `s1_phase` and matches analytical tangent gradients.
     * Verify parameter counts match within 1% on the Fashion-MNIST MLP (and on Tiny-GPT before Task B).
     * Verify LSQ gradient scaling matches Esser et al. (2020) and MSE PTQ strictly beats or matches naive min-max MSE on synthetic heavy-tailed tensors.
3. **Run the gate on Task A (took 2 h 20 min on an Apple M1, as two parallel jobs):**
   * Tune `lr`, `wd`, and `init_scale` on seeds `100, 101` (interior-verified).
   * Evaluate FP32 + PTQ ($`b \in \lbrace 4, 3, 2 \rbrace`$) and 2-bit QAT on seeds `0..4`; save raw CSVs/JSONs to `results/` and summarize in `gate_experiments.ipynb`.
   * Apply the Gate Decision Rule without moving the goalposts.
4. **If the gate passes:** run Task B (Experiment 2) for the regimes that passed, about 5 to 11 hours.
5. **Then** run Experiment 3 (3/4-bit QAT sweep, `cos_phase`, `W4Ab` joint quantization, and 2-bit grid alignment). Time it first.

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Noest, A. J. (1988).** *Discrete-state phasor neural networks.* **Phys. Rev. A**, 38(4), 2196–2199. [PDF](../papers/noest1988_phasor_neural_networks.pdf) · [DOI](https://doi.org/10.1103/PhysRevA.38.2196)
2. **Aizenberg, I. (2011).** *Complex-Valued Neural Networks with Multi-Valued Neurons.* Springer. [PDF](../papers/aizenberg2011_mvn.pdf) · [DOI](https://doi.org/10.1007/978-3-642-20353-4)
3. **Frady, E. P., & Sommer, F. T. (2019).** *Robust computation with rhythmic spike patterns.* **PNAS**, 116(36), 18050–18059. [PDF](../papers/frady2019_phasor_spike_patterns.pdf) · [arXiv:1901.07718](https://arxiv.org/abs/1901.07718)
4. **Choi, J., Wang, Z., Venkataramani, S., Chuang, P. I.-J., Srinivasan, V., & Gopalakrishnan, K. (2018).** *PACT: Parameterized Clipping Activation for Quantized Neural Networks.* [PDF](../papers/choi2018_pact.pdf) · [arXiv:1805.06085](https://arxiv.org/abs/1805.06085)
5. **Esser, S. K., McKinstry, J. L., Bablani, D., Appuswamy, R., & Modha, D. S. (2020).** *Learned Step Size Quantization (LSQ).* **ICLR 2020**. [PDF](../papers/esser2020_lsq.pdf) · [arXiv:1902.08153](https://arxiv.org/abs/1902.08153)
6. **Ni, R., Chu, H.-M., Castañeda, O., Chiang, P.-y., Studer, C., & Goldstein, T. (2021).** *WrapNet: Neural Net Inference with Ultra-Low-Precision Arithmetic.* **ICLR 2021**. [PDF](../papers/ni2021_wrapnet.pdf) · [arXiv:2007.13242](https://arxiv.org/abs/2007.13242)
7. **Vargas, E., Correa, C., Hinojosa, C., & Arguello, H. (2024).** *BiPer: Binary Neural Networks using a Periodic Function.* [PDF](../papers/vargas2024_biper.pdf) · [arXiv:2404.01278](https://arxiv.org/abs/2404.01278)
8. **Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024).** *Massive Activations in Large Language Models.* **COLM 2024**. [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)
9. **Bhalgat, Y., Lee, J., Nagel, M., Blankevoort, T., & Kwak, N. (2020).** *LSQ+: Improving low-bit quantization through learnable offsets and better initialization.* **CVPR Workshops 2020**. [PDF](../papers/bhalgat2020_lsq_plus.pdf) · [arXiv:2004.09576](https://arxiv.org/abs/2004.09576)
10. **Olin-Ammentorp, W., & Bazhenov, M. (2021).** *Deep Phasor Networks: Connecting Conventional and Spiking Neural Networks.* [PDF](../papers/olin2021_deep_phasor_networks.pdf) · [arXiv:2106.11908](https://arxiv.org/abs/2106.11908)

---

## 8. Results

**Verdict: not supported.** Rounding phases on the circle keeps *less* accuracy than every baseline, both after training (3 bits) and during training (2 bits). `s1_phase` lost all 50 paired comparisons. By the rule in section 5, the study stops here, without the Transformer.

Code: [`run_gate.py`](run_gate.py) and [`gate_experiments.ipynb`](gate_experiments.ipynb). Every best setting was inside its search grid.

### Primary tests

| Test | Baseline | `s1_phase` | Baseline accuracy | Gap (points) | Seeds won |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** (PTQ, 3 bits) | `relu_mse` | 88.82 | 89.36 | -0.54 | 0/5 |
| | `gelu_mse` | 88.82 | 89.42 | -0.60 | 0/5 |
| | `tanh_mse` | 88.82 | 89.18 | -0.36 | 0/5 |
| | `tanh_fixed` | 88.82 | 89.01 | -0.19 | 0/5 |
| | `cos_fixed` | 88.82 | 89.67 | -0.85 | 0/5 |
| **P2** (QAT, 2 bits) | `relu_lsq` | 88.50 | 89.44 | -0.94 | 0/5 |
| | `gelu_lsq` | 88.50 | 89.47 | -0.97 | 0/5 |
| | `tanh_lsq` | 88.50 | 89.38 | -0.88 | 0/5 |
| | `tanh_fixed` | 88.50 | 89.27 | -0.77 | 0/5 |
| | `cos_fixed` | 88.50 | 89.27 | -0.77 | 0/5 |

* **P1: fail. P2: fail.** Passing needed a lead of at least 0.50 points over all five baselines.
* **Which baselines did it fail to beat?** All of them, which is the "no advantage at all" case in section 5.
* **The starting model was not the problem.** In full precision `s1` reaches 89.69%, within 0.24 points of the best model, so the FP32 condition in P1 is met.

### All bit widths

Median test accuracy (%) over 5 seeds. PTQ uses the `*_mse` versions of ReLU and GELU, and QAT uses LSQ.

| Activation | FP32 | PTQ, 4 bits | PTQ, 3 bits | PTQ, 2 bits | QAT, 2 bits |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`s1_phase`** | 89.69 | 89.48 | 88.82 | 81.49 | 88.50 |
| `cos_fixed` | 89.93 | 89.74 | 89.67 | 88.92 | 89.27 |
| ReLU | 89.86 | 89.78 | 89.36 | 87.92 | 89.44 |
| GELU | 89.92 | 89.66 | 89.42 | 88.30 | 89.47 |
| `tanh`, fitted or learned step | 89.38 | 89.35 | 89.18 | 88.58 | 89.38 |
| `tanh_fixed` | 89.38 | 89.27 | 89.01 | 88.17 | 89.27 |

![Accuracy by bit width, and 2-bit training results](results/gate.png)

### What we learned

* **Outliers are real, but calibration handles them.** The median max/RMS was 16.8 for ReLU and 6.7 for GELU, against 1.4 for the circle. When the largest value sets the range, ReLU falls to 52.08% at 2 bits. Fitting the step by mean squared error brings it back to 87.92%.
* **Phase rounding costs about one extra bit, as the noise table in section 1 suggested.** `s1_phase` at 4 bits (89.48%) is close to the baselines at 3 bits (89.01 to 89.67%). This agrees with coarser rounding being the cause, but no experiment isolated it.
* **H2 (decomposition): there is no gain to explain.** `s1_phase` does not beat ReLU or GELU. Being bounded or periodic is not harmful in itself, because `tanh` and `cos` hold up well.
* **`cos_fixed` is the interesting one (exploratory).** It needs no calibration, yet has the highest median at 2 and 3 bits after training. Its lead over the best calibrated baseline is only 0.25 to 0.34 points, below our 0.50 margin, so this is a lead to follow, not a finding.
* **H3 (stability): no advantage.** No tuning run diverged at 2 bits for `s1_phase`, `relu_lsq` or `gelu_lsq`. On the settings all three shared, the worst `s1_phase` run was lower (85.0%, against 88.6% and 88.4%).
* **H1 and H4 were not tested,** because they need the Transformer.

### Limits

* **One small task.** All full-precision models are within 0.6 points of each other on Fashion-MNIST. A large Transformer may have outliers that are harder to calibrate away.
* **Equal parameters, not equal activation bits.** `s1_phase` uses 19.5% fewer activation bits per layer. The equal-bits check belonged to step 5 and was not run.
* **LSQ was trained from scratch.** Esser et al. (2020) start from a trained full-precision model, so the learned-step baselines may be slightly weaker than they could be. That would only widen the gap.
* **Only activations were rounded,** and QAT was run only at 2 bits.
