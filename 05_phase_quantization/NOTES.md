# Gap 05 Research Plan: Outlier-Free Extreme Phase Quantization (2–4 Bit)

**Project Type:** Independent Classical ML Side Project  
**Status:** Planned — Gate Experiment Defined  
**Date:** December 2026

---

## 1. Motivation: Outliers vs. Boundedness vs. Circle Geometry

Extreme low-bit activation quantization (2–4 bits) in standard Euclidean neural networks (`ReLU`, `GELU`, `SiLU`) is bottlenecked by **unbounded dynamic ranges and activation outliers** (especially in deep residual/Transformer architectures; Sun et al., 2024). Even a handful of extreme values inflates a uniform quantizer's step size and wastes most of the $`2^b`$ bins on near-empty tails, forcing modern quantizers to add per-layer calibration (PTQ) or learned clipping/step-size parameters such as **PACT** (Choi et al., 2018) and **LSQ** (Esser et al., 2020).

Unit-circle ($S^1$) phase activations offer a different quantization geometry:

```math
\hat{\Phi} = \Delta_\phi \cdot \operatorname{round}\!\left(\frac{\Phi}{\Delta_\phi}\right), \qquad \Delta_\phi = \frac{2\pi}{2^b}, \qquad \hat{\mathbf{v}} = \begin{pmatrix}\cos\hat{\Phi} \\ \sin\hat{\Phi}\end{pmatrix} \in \Omega_{2^b} \subset S^1
```

where $`\Omega_{2^b}`$ is the set of $`2^b`$-th roots of unity (4, 8, or 16 discrete points on $S^1$ for $b = 2, 3, 4$ bits). Because $\cos$ and $\sin$ are strictly $`2\pi`$-periodic:
1. **Zero activation outliers & zero clipping range:** Every pre-activation $`\Phi \in \mathbb{R}`$ wraps modulo $`2\pi`$ onto the same fixed $`2^b`$-level grid with **no scale parameter** and **no calibration dataset**.
2. **Non-vanishing STE gradients:** Under the Straight-Through Estimator ($`\partial \hat{\Phi} / \partial \Phi = 1`$), the gradient never clips to zero at boundaries (unlike `tanh`, `ReLU6`, `PACT`, or `LSQ`), propagating a unit-norm tangent direction around $S^1$:

```math
\frac{\partial \mathcal{L}}{\partial \Phi} = -\sin(\hat{\Phi})\,\frac{\partial \mathcal{L}}{\partial \hat{v}_1} + \cos(\hat{\Phi})\,\frac{\partial \mathcal{L}}{\partial \hat{v}_2}
```

3. **One $b$-bit index per neuron:** Between layers, each unit can be stored or communicated as a single $b$-bit integer index $`q = \operatorname{round}(\Phi/\Delta_\phi) \bmod 2^b \in \lbrace 0, \dots, 2^b - 1 \rbrace`$—the same activation storage cost per unit as a $b$-bit scalar—before decoding to $`(\cos\hat{\Phi}, \sin\hat{\Phi})`$.

### Three Confounders That Must Be Controlled Upfront
To avoid testing a straw man, this plan treats three objections as first-class experimental controls:

1. **Boundedness vs. $S^1$ geometry (`tanh` control):** `tanh` is *also* strictly bounded in $[-1, 1]$ with zero unbounded outliers. Beating naive `ReLU` proves nothing about the unit circle unless `s1_phase` also beats **`tanh_fixed`** (uniform $[-1, 1]$ quantization, zero learned scale) and **`tanh_lsq`** (learned step size).
2. **Absolute accuracy vs. relative drop:** A weak FP32 model often looks "more quantization-robust" because it has less accuracy to lose. **Absolute quantized test performance**—not relative drop from FP32—decides the gate.
3. **Hardware realism & parameter/bit accounting:** Decoding $H_s$ phase indices into $`2 H_s`$ values $`(\cos\hat{\Phi}, \sin\hat{\Phi})`$ doubles the outgoing weight count per unit, and at $b \ge 3$ requires a tiny $`2^b`$-entry lookup table (LUT) rather than native INT×INT tensor-core GEMMs (only $b = 2$ on the unshifted grid $`\lbrace (\pm 1, 0), (0, \pm 1) \rbrace`$ is strictly multiplication-free signed 1-hot). We therefore match **total trainable parameters** strictly (which actually gives `s1_phase` **20–33% fewer activation bits per layer** than scalar baselines), and do not claim native INT-GEMM speedups without LUT/phasor hardware.

**Core Research Question:** Under matched trainable parameter budgets, does zero-scale uniform phase quantization onto the $`2^b`$-th roots of unity ($b \in \lbrace 2, 3, 4 \rbrace$) outperform both **learned-scale unbounded activations** (`ReLU`/`GELU` with MSE-calibrated PTQ or LSQ QAT) and **bounded Euclidean controls** (`tanh`) on non-periodic ML tasks?

---

## 2. Fairness Rules (Carried Over from Gaps 04 & 06)

1. **Activation quantization first (W32A$b$):** Keep weights in FP32 for the gate to isolate activation quantization cleanly without confounding weight-quantization error. Joint W4A$b$ quantization is reserved for Step 4 if the gate passes.
2. **Matched parameter counts (within 1%):** Count every trainable parameter, including biases, LayerNorm affine weights, and LSQ step-size parameters. Because `s1_phase` outputs 2 channels per phase unit, its hidden width $`H_s`$ is reduced accordingly—simultaneously giving it *fewer* activation bits per layer than scalar baselines.
3. **Fair Euclidean PTQ (no min-max straw man):** For post-training quantization of FP32 `relu`, `gelu`, and `tanh`, calibrate each layer's clipping bound on a held-out calibration batch by minimizing layerwise quantization MSE (`*_mse`). Report naive min-max PTQ only as a diagnostic to visualize outlier sensitivity; **MSE-calibrated PTQ** is the gate baseline.
4. **Fair Euclidean QAT (LSQ):** Give `relu`, `gelu`, and `tanh` per-layer trainable step sizes with Esser et al. (2020) gradient scaling (`1 / sqrt(N * Q_p)`). Also include `tanh_fixed` (zero learned scale) to match `s1_phase`'s zero-scale simplicity.
5. **Interior-verified tuning on separate seeds:** Tune `lr`, `wd`, and `init_scale` (plus phase-bias init for `s1_phase`) on validation seeds `100, 101` until the best config sits strictly inside the search grid; evaluate on fresh seeds `0..4`.
6. **Outlier diagnostics mandatory:** Log per-layer FP32 activation kurtosis and max-to-RMS ratio for every model on both tasks so we know whether outliers actually occurred.
7. **Primary metric is absolute quantized performance:** Report FP32 accuracy/loss, quantized accuracy/loss, and the FP32-to-quantized gap, but apply the gate strictly to **absolute quantized performance**.

---

## 3. Experimental Suite

Two standard non-periodic benchmarks chosen to test both a well-behaved MLP regime and a modern residual Transformer regime where activation outliers actually arise, while keeping full gate runtime within ~2 hours on an Apple M1.

### Experiment 1 (Gate — Task A): 4-Layer MLP on Fashion-MNIST
A clean, fast vision classification benchmark with zero periodic inductive bias.

* **Architecture:** `784 -> H -> H -> H -> 10` (3 hidden layers, Pre-LN or plain—test plain first to avoid masking MLP activation scales; exact same structure across all models).
* **Parameter budget:** Baseline scalar width $H = 256$ (~335K params, $`768\,b`$ hidden activation bits/sample). `s1_phase` width $`H_s = 206`$ (~336K params, within 0.3%, $`618\,b`$ hidden activation bits/sample — 19.5% fewer bits).
* **Training:** Standard train/val/test split (55k / 5k / 10k), AdamW with cosine decay, 25 epochs, batch size 256.
* **Regimes evaluated in gate:**
  1. **FP32 + PTQ ($`b \in \lbrace 4, 3, 2 \rbrace`$):** Train FP32 once per seed, log activation kurtosis and max/RMS, then evaluate zero-calibration PTQ (`s1_phase`, `tanh_fixed`) vs. MSE-calibrated PTQ (`relu_mse`, `gelu_mse`, `tanh_mse`) on 1,024 calibration examples.
  2. **2-bit QAT (W32A2, 4 levels):** Train from scratch with STE quantization at $b = 2$ bits (the harshest regime where differences are largest).
* **Metric:** Test classification accuracy (%) — median across 5 seeds.

### Experiment 2 (Gate — Task B): 4-Layer Causal Transformer (Tiny-GPT) FFN on TinyShakespeare
A small modern residual Transformer where FFN/residual activations are known to develop heavier tails than shallow MLPs.

* **Architecture:** 4-layer Pre-LN causal Transformer (`d_model = 128`, 4 heads, context length 128, character-level vocabulary of 65). Embeddings, LayerNorm, causal self-attention, residual stream, and output head are **identical** across all models; **only the FFN hidden activation + quantizer** changes (`128 -> H -> [Act + Quant] -> 128`).
* **Parameter budget:** Baseline FFN width $H = 512$ (131.7K params/FFN, ~850K total params, $`512\,b`$ FFN activation bits/token/layer). `s1_phase` FFN width $`H_s = 342`$ (131.8K params/FFN, within 0.07%, $`342\,b`$ activation bits/token/layer — 33% fewer bits).
* **Training:** TinyShakespeare (90% train / 5% val / 5% test split by contiguous blocks), AdamW with cosine decay, 2,500 steps, batch size 64.
* **Regimes evaluated in gate:**
  1. **FP32 + PTQ ($`b \in \lbrace 4, 3, 2 \rbrace`$):** Train FP32 once per seed, log per-layer FFN activation kurtosis and max/RMS, then evaluate zero-calibration PTQ vs. MSE-calibrated PTQ (64 calibration sequences).
  2. **2-bit QAT (W32A2, 4 levels):** Train from scratch with 2-bit quantized FFN activations.
* **Metric:** Test bits-per-character (`bpc = cross_entropy / ln(2)`, lower is better) — median across 5 seeds.

### Experiment 3 (Step 4 — Only if Gate Passes)
1. **Full QAT bit-width sweep ($`b \in \lbrace 4, 3, 2 \rbrace`$)** on both tasks.
2. **Scalar periodic ablation (`cos_fixed` & `cos_phase`):** Test `cos(Wx + b)` quantized uniformly on $[-1, 1]$ at equal width $H$ (same params AND same activation bits as baselines) to separate **periodicity** from **2D $S^1$ phase-index encoding**.
3. **Activation-bit-matched check (`s1_phase_eqbits`):** Run `s1_phase` at width $`H_s = H`$ (labeled explicitly as unequal-parameter) only if parameter-matched `s1_phase` loses by a narrow margin, to check whether width shrinkage caused the loss.
4. **Joint weight + activation quantization (W4A2, W4A3, W4A4):** Add 4-bit symmetric LSQ weight quantization to verify whether any activation advantage survives when weights are also low-bit.
5. **Phase-grid alignment check at $b = 2$:** Compare unshifted roots $`\lbrace 0, \pi/2, \pi, 3\pi/2 \rbrace`$ (multiplication-free 1-hot signed) vs. half-shifted $`\lbrace \pi/4, 3\pi/4, 5\pi/4, 7\pi/4 \rbrace`$ (equivalent to 2× 1-bit signs) in PTQ and QAT.

---

## 4. Models Compared

| Model | Hidden Block (W32A$b$) | Quantizer (PTQ / QAT) | Learned Scale? | Role | Stage |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **`s1_phase`** | `Linear -> Q_S1(b) -> [cos, sin]` | Fixed uniform $`2^b`$ roots of unity (STE) | No | Proposed $S^1$ unit | Gate |
| **`relu_lsq`** | `Linear -> ReLU -> Q_u(b)` | Unsigned MSE-clip (PTQ) / LSQ (QAT) | Yes | Standard unbounded baseline | Gate |
| **`gelu_lsq`** | `Linear -> GELU -> Q_s(b)` | Signed MSE-clip (PTQ) / LSQ (QAT) | Yes | Standard Transformer baseline | Gate |
| **`tanh_lsq`** | `Linear -> tanh -> Q_s(b)` | Signed MSE-clip (PTQ) / LSQ (QAT) | Yes | Bounded Euclidean control (scaled) | Gate |
| **`tanh_fixed`** | `Linear -> tanh -> Q_fixed(b)` | Fixed uniform $[-1, 1]$ grid (STE) | No | Bounded Euclidean control (zero-scale) | Gate |
| `cos_fixed` | `Linear -> cos -> Q_fixed(b)` | Fixed uniform $[-1, 1]$ grid (STE) | No | Periodic scalar ablation | Step 4 |

**Exact quantization definitions:**
* **`s1_phase`:** $`\hat{\Phi} = \Delta_\phi \operatorname{round}(\Phi / \Delta_\phi)`$ with $`\Delta_\phi = 2\pi / 2^b`$, forward output $`[\cos\hat{\Phi}, \sin\hat{\Phi}]`$, backward STE $`\partial \hat{\Phi}/\partial \Phi = 1`$. Initialize phase bias $`b_j \sim \mathcal{U}[0, 2\pi)`$ (compare against $b_j = 0$ during tuning).
* **Unsigned uniform (`relu`):** $`Q_u(x; s) = s \cdot \operatorname{round}(\operatorname{clip}(x/s, 0, 2^b - 1))`$ with $`2^b`$ levels ($`0, 1, \dots, 2^b - 1`$).
* **Signed symmetric/asymmetric (`gelu`, `tanh`):** $`Q_s(x; s) = s \cdot \operatorname{round}(\operatorname{clip}(x/s, -2^{b-1}, 2^{b-1} - 1))`$ with $`2^b`$ levels (for `tanh_fixed`, $`s = 1 / 2^{b-1}`$, or exact $[-1, 1]$ endpoint grid $`2 / (2^b - 1)`$ — verify both in unit tests and pick the cleaner MSE-optimal fixed grid on $[-1, 1]$ before running!).
* **LSQ gradient scaling (Esser et al., 2020):** Scale the gradient of step size $s$ by $`g = 1 / \sqrt{N_{\text{elem}} \cdot Q_p}`$, and initialize $`s = 2\,\mathbb{E}[|x|] / \sqrt{Q_p}`$ from the first batch.

---

## 5. Falsifiable Hypotheses & Gate Criteria

"Better" means **both** a practical effect size on the median across 5 fresh seeds **and** a win on **at least 4 of 5 paired seeds**:
* **Task A (Fashion-MNIST):** at least **+0.50 percentage points** higher median test accuracy.
* **Task B (TinyShakespeare):** at least **0.020 bpc** lower median test BPC.

### Primary (these decide the gate)
* **P1 (Calibration-free PTQ):** At $b = 2$ or $b = 3$ bits in PTQ, zero-calibration `s1_phase` is better than **all four** gate baselines (`relu_mse`, `gelu_mse`, `tanh_mse`, `tanh_fixed`) on at least one of Task A or Task B, while its FP32 baseline stays competitive (not worse than the best FP32 model by more than 1.0 pp on Task A or 0.04 bpc on Task B).
* **P2 (Extreme 2-bit QAT):** At $b = 2$ bits in QAT, zero-scale `s1_phase` is better than **all four** gate baselines (`relu_lsq`, `gelu_lsq`, `tanh_lsq`, `tanh_fixed`) on at least one of Task A or Task B.

### Secondary (reported, do not decide the gate)
* **H1 (Outlier link):** On whichever task exhibits higher FP32 activation kurtosis / max-to-RMS ratio (predicted: Task B Tiny-GPT > Task A Fashion-MNIST), the gap between unbounded baselines (`relu`, `gelu`) and bounded/circular models (`tanh`, `s1_phase`) widens more sharply in PTQ.
* **H2 (Boundedness decomposition):** Report explicitly whether `s1_phase` beats `relu`/`gelu` **and** whether `tanh_fixed`/`tanh_lsq` already captures most or all of that gain.
* **H3 (Zero-scale stability):** Measure training divergence rate across the hyperparameter tuning grid for zero-scale `s1_phase` vs. `relu_lsq` / `gelu_lsq` at 2 bits.

### Gate Decision Rule (fixed before any evaluation run)

| P1 (PTQ) | P2 (2-bit QAT) | Conclusion | Next |
| :---: | :---: | :--- | :--- |
| Pass | Pass | Strong positive: $S^1$ phase quantization beats both LSQ and bounded `tanh` | Proceed to Step 4 (full sweep + W4A$b$ + `cos_fixed`) |
| Pass | Fail | Calibration-free PTQ niche only (QAT erases the gap) | Proceed to PTQ-focused Step 4 (`cos_fixed` + W4A$b$ PTQ) |
| Fail | Pass | QAT optimization / representation advantage at 2 bits | Proceed to QAT-focused Step 4 (3/4-bit + `cos_fixed` + W4A$b$) |
| Fail | Fail (beats `relu`/`gelu`, loses/ties `tanh`) | Boundedness explains the gain, not $S^1$ geometry | Stop and write up as negative |
| Fail | Fail (loses to `relu`/`gelu` too) | Not supported | Stop and write up as negative |

---

## 6. Execution Plan

1. **Read core prior art first:** Check **WrapNet** (Ni et al., 2021), **LSQ** (Esser et al., 2020), **PACT** (Choi et al., 2018), **BiPer** (Vargas et al., 2024), and **Noest (1988)** (`papers/noest1988_phasor_neural_networks.pdf`). Confirm whether WrapNet or BiPer already compares $`2^b`$-root-of-unity phase quantization against LSQ and bounded `tanh` on MLPs/Transformers.
2. **Build `quant_lib.py` + `test_quant_lib.py`:**
   * Implement exact `s1_phase`, `lsq_quant`, `fixed_quant`, and per-layer MSE PTQ calibration.
   * Unit tests:
     * Verify `s1_phase` forward activations take **at most $`2^b`$ distinct unit-norm states** ($`\|\hat{\mathbf{v}}\|_2 = 1`$ to float32 precision).
     * Verify STE backward passes non-zero finite gradients through `s1_phase` and matches analytical tangent gradients.
     * Verify parameter counts match within 1% on both Fashion-MNIST MLP and Tiny-GPT.
     * Verify LSQ gradient scaling matches Esser et al. (2020) and MSE PTQ strictly beats or matches naive min-max MSE on synthetic heavy-tailed tensors.
3. **Run the Gate (~1.5–2 hours on Apple M1):**
   * Tune `lr`, `wd`, and `init_scale` on seeds `100, 101` (interior-verified).
   * Evaluate FP32 + PTQ ($`b \in \lbrace 4, 3, 2 \rbrace`$) and 2-bit QAT on seeds `0..4` for Task A and Task B; save raw CSVs/JSONs to `results/` and summarize in `gate_experiments.ipynb`.
   * Apply the Gate Decision Rule without moving the goalposts.
4. **If the gate passes:** Run Experiment 3 (`cos_fixed` ablation, 3/4-bit QAT sweep, W4A$b$ joint quantization, and 2-bit grid alignment).

Results go in this file under [`## 8. Results`](#8-results), whichever way they turn out.

---

## 7. Key References

1. **Noest, A. J. (1988).** *Discrete-state phasor neural networks.* **Phys. Rev. A**, 38(4), 2196–2199. [PDF](../papers/noest1988_phasor_neural_networks.pdf) · [DOI](https://doi.org/10.1103/PhysRevA.38.2196)
2. **Aizenberg, I. (2011).** *Complex-Valued Neural Networks with Multi-Valued Neurons.* Springer. [PDF](../papers/aizenberg2011_mvn.pdf) · [DOI](https://doi.org/10.1007/978-3-642-20353-4)
3. **Frady, E. P., & Sommer, F. T. (2019).** *Robust computation with rhythmic spike patterns.* **PNAS**, 116(36), 18050–18059. [PDF](../papers/frady2019_phasor_spike_patterns.pdf) · [arXiv:1901.07718](https://arxiv.org/abs/1901.07718)
4. **Choi, J., Wang, Z., Venkataramani, S., Chuang, P. I.-J., Srinivasan, V., & Gopalakrishnan, K. (2018).** *PACT: Parameterized Clipping Activation for Quantized Neural Networks.* [arXiv:1805.06085](https://arxiv.org/abs/1805.06085)
5. **Esser, S. K., McKinstry, J. L., Bablani, D., Appuswamy, R., & Modha, D. S. (2020).** *Learned Step Size Quantization (LSQ).* **ICLR 2020**. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153)
6. **Ni, R., Chu, H.-M., Castañeda, O., Chiang, P.-y., Studer, C., & Goldstein, T. (2021).** *WrapNet: Neural Net Inference with Ultra-Low-Resolution Arithmetic.* **ICLR 2021**. [arXiv:2007.13242](https://arxiv.org/abs/2007.13242)
7. **Vargas, E., Correa, C., Hinojosa, C., & Arguello, H. (2024).** *BiPer: Binary Neural Networks using a Periodic Function.* [arXiv:2404.01278](https://arxiv.org/abs/2404.01278)
8. **Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024).** *Massive Activations in Large Language Models.* **COLM 2024**. [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)

---

## 8. Results

*Pending execution of Step 1 (prior-art check) and Step 3 (Gate).*
