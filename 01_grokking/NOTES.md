# Side-Project Research Note: Can Native Unit-Circle ($S^1$) Neurons Eliminate Grokking in Modular Arithmetic?

**Project Type:** Independent Classical ML Side Project  
**Core Topic:** Geometric Deep Learning on the Torus ($\mathbb{T}^n \to S^1$), Periodic Inductive Biases, and Grokking Dynamics  
**Date:** December 2026

---

## 1. Motivation & Research Gap

When standard real-valued neural networks (ReLU MLPs or Transformers) are trained on small algorithmic tasks such as modular addition $(a + b) \bmod p$ or modular multiplication $(a \cdot b) \bmod p$, they exhibit **grokking** (Power et al., 2022): the model rapidly memorizes the training split (100% train accuracy, ~0% test accuracy) and only generalizes tens of thousands of optimization steps later under weight decay.

Mechanistic interpretability (Nanda et al., *ICLR* 2023; Gromov, 2023; He et al., 2026) revealed **how** grokked networks finally solve these tasks:
1. Gradient descent painstakingly discovers **circular / unit-circle embeddings**, mapping discrete tokens $`x \in \mathbb{Z}_p`$ to phases $`\omega_k x = \frac{2\pi k}{p} x`$ on $S^1$.
2. Hidden layers self-organize into **Fourier / phasor filters**, implementing modular addition geometrically as phase rotation and constructive/destructive wave interference ($`\cos(\omega_k(a+b)) = \cos(\omega_k a)\cos(\omega_k b) - \sin(\omega_k a)\sin(\omega_k b)`$).

**The Gap:** Standard Euclidean neurons (ReLU/GELU) have to *fight* their own piecewise-linear geometry to approximate circular rotations and trigonometric interference. Conversely, **native unit-circle ($S^1$) neurons** already live on the exact manifold where cyclic group characters reside—yet we do not have a clean, fair, parameter-matched test of whether replacing ReLU layers with singularity-free $S^1$ angular layers:
* accelerates or eliminates the grokking phase transition,
* reduces the minimum training fraction required to generalize (sample efficiency), and
* improves generalization on harder non-linear modular tasks (such as $(a \cdot b) \bmod p$ or $(a^2 + b^2) \bmod p$).

---

## 2. Fairness Principle (No Cheating on Input Encoding!)

A critical methodological trap in modular-arithmetic experiments is leaking the cyclic topology of $\mathbb{Z}_p$ into the input encoding (e.g., hardcoding $\theta(a) = 2\pi a / p$ for the $S^1$ model while giving one-hot vectors to the ReLU baseline).

**Strict Fairness Rule:** Every model receives **only discrete token indices** $a, b \in \lbrace 0, \dots, p-1 \rbrace$ mapped through **randomly initialized learnable embedding tables** (no prior knowledge that token `a+1` is adjacent to token `a`), trained with identical optimizer settings, train/test splits, and matched parameter counts.

---

## 3. Unit-Circle ($S^1$) Neuron Formulations

We evaluate two singularity-free, differentiable $S^1$ layer formulations alongside a standard ReLU MLP baseline:

### 3.1 Smooth Trigonometric $S^1$ Layer (`S1-Trig`) — Strictly $2\pi$-Periodic
Given input angles $\boldsymbol{\theta} \in \mathbb{T}^n$, each neuron computes a learned weighted trigonometric combination and projects onto the unit circle $S^1$:

```math
\Phi_j(\boldsymbol{\theta}) = b_j + \sum_{k=1}^{n} w_{jk}\sin(\theta_k + \phi_{jk}) \equiv b_j + \sum_{k=1}^{n}\left(A_{jk}\cos\theta_k + B_{jk}\sin\theta_k\right)
```

```math
\mathbf{v}_j(\boldsymbol{\theta}) = \begin{pmatrix} \cos\Phi_j(\boldsymbol{\theta}) \\ \sin\Phi_j(\boldsymbol{\theta}) \end{pmatrix} \in S^1
```

* **Properties:** Infinitely differentiable ($C^\infty$), **strictly $2\pi$-periodic** in every input angle, **zero origin singularities** (unlike phasor normalization $\mathbf{z}/\Vert\mathbf{z}\Vert_2$), and fast on GPUs via a single linear projection on $[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]$.
* **Expressivity:** Because $\cos(w\sin\theta)$ and $\sin(w\sin\theta)$ expand into Bessel-function harmonic series ($`J_m(w)`$), even a single hidden layer generates rich multi-frequency harmonics automatically.

### 3.2 Linear-Phase $S^1$ Layer (`S1-Phase`) — Direct Rotation Inductive Bias
Computes a linear phase combination before projecting onto the unit circle:

```math
\Phi_j(\boldsymbol{\theta}) = b_j + \sum_{k=1}^{n} W_{jk}\theta_k, \qquad \mathbf{v}_j(\boldsymbol{\theta}) = \begin{pmatrix} \cos\Phi_j(\boldsymbol{\theta}) \\ \sin\Phi_j(\boldsymbol{\theta}) \end{pmatrix} \in S^1
```

* **Properties:** Directly encodes additive phase superposition ($`\Phi \propto \theta_a + \theta_b`$), matching the exact Fourier-addition circuit discovered in grokking—while relaxing strict $2\pi$-periodicity on raw input angles (which is recovered in subsequent layers if followed by `S1-Trig`).

---

## 4. Falsifiable Hypotheses & Diagnostics

* **H1 (Grokking Acceleration):** At matched parameter count and weight decay on $(a + b) \bmod p$ ($p = 97$, 30% train fraction), `S1-Phase` and `S1-Trig` reach 99% test accuracy in dramatically fewer epochs than a standard ReLU MLP—and maintain generalization at lower training fractions (e.g., 15–25% where ReLU fails to grok).
* **H2 (Task Specificity — Addition vs. Multiplication):** While `S1-Phase` has a natural inductive bias for additive groups $(a + b) \bmod p$, strictly periodic `S1-Trig` (which mixes harmonics non-linearly) should show stronger relative advantage on non-linear modular tasks like $(a \cdot b) \bmod p$ or $(a^2 + ab + b^2) \bmod p$.
* **H3 (Phase Alignment & Collapse Diagnostic):** Tracking the **Kuramoto order parameter** $R$ (circular dispersion of hidden angles across the batch, defined below) distinguishes healthy uniform circular representations ($R \approx 0$) from **phase collapse** ($R \to 1$, where neurons lock onto a single angle and lose capacity).

```math
R = \frac{1}{H}\sum_{j=1}^{H} \left|\frac{1}{B}\sum_{i=1}^{B} e^{i\Phi_{i,j}}\right| \in [0, 1]
```

---

## 5. Planned Weekend Experiment Roadmap

1. **Experiment 1 (Quick Script — `s1_grokking_exp.py`):** Compare `ReLU-MLP`, `S1-Trig`, and `S1-Phase` on $(a + b) \bmod 97$ (30% train split, AdamW, weight decay `1.0`) for 2,000–5,000 steps; log train/test accuracy, exact step to 99% test accuracy, and phase dispersion $R$.
2. **Experiment 2 (Sample Efficiency Curve):** Sweep training fraction $f \in \lbrace 0.15, 0.20, 0.30, 0.40, 0.50 \rbrace$ across 5 random seeds.
3. **Experiment 3 (Harder Algebra):** Switch task to modular multiplication $(a \cdot b) \bmod 97$ and modular quadratic $(a^2 + b^2) \bmod 97$ (1-line change in `make_data`).
4. **Experiment 4 (Interpretability Plot):** After training, take the FFT of the learned angle embeddings $\boldsymbol{\theta}(0), \dots, \boldsymbol{\theta}(p-1)$ and visualize whether `S1` neurons discover cleaner, sparser Fourier frequencies than ReLU MLPs.

---

## 6. Key References

1. Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [PDF](../papers/power2022_grokking.pdf) · [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
2. Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability.* **ICLR 2023**. [PDF](../papers/nanda2023_progress_measures_grokking.pdf) · [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
3. Gromov, A. (2023). *Grokking modular arithmetic.* [PDF](../papers/gromov2023_grokking_modular_arithmetic.pdf) · [arXiv:2301.02679](https://arxiv.org/abs/2301.02679)
4. Aizenberg, I. (2011). *Complex-Valued Neural Networks with Multi-Valued Neurons.* **Springer** (book). [PDF](../papers/aizenberg2011_mvn.pdf) · [DOI](https://doi.org/10.1007/978-3-642-20353-4)
5. Sitzmann, V., et al. (2020). *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
6. Miyato, T., Löwe, S., Geiger, A., & Welling, M. (2025). *Artificial Kuramoto Oscillatory Neurons (AKOrN).* **ICLR 2025 Oral**. [PDF](../papers/miyato2025_akorn.pdf) · [arXiv:2410.13821](https://arxiv.org/abs/2410.13821)
