# Side-Project Research Note: Can Native Unit-Circle ($S^1$) Neurons Eliminate Grokking in Modular Arithmetic?

**Project Type:** Independent Classical ML Side Project  
**Status:** Concluded (negative): grokking is shortened, not eliminated, and tuned `quadratic` and `cos` beat both $S^1$ models ([results](#5-results-december-2026))  
**Core Topic:** Geometric Deep Learning on the Torus ($\mathbb{T}^n \to S^1$), Periodic Inductive Biases, and Grokking Dynamics  
**Date:** December 2026

---

## 1. Motivation & Research Gap

When standard real-valued neural networks (ReLU MLPs or Transformers) are trained on small algorithmic tasks such as modular addition $(a + b) \bmod p$ or modular multiplication $(a \cdot b) \bmod p$, they exhibit **grokking** (Power et al., 2022): the model rapidly memorizes the training split (100% train accuracy, ~0% test accuracy) and only generalizes tens of thousands of optimization steps later under weight decay.

Mechanistic interpretability (Nanda et al., *ICLR* 2023; Gromov, 2023) revealed **how** grokked networks finally solve these tasks:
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

## 5. Results (December 2026)

Full details, figures and limits are in [`grokking_experiments.ipynb`](grokking_experiments.ipynb); raw data is in [`results/`](results/). All models have about 23.9k parameters (27.6k on $S_5$). "Solved" means at least 99% test accuracy. Settings were tuned per model on separate seeds.

| Model | Addition, shared settings: median solve step | Addition, tuned: median solve step | Tuned, 20% data: seeds solved | Tuned, 15% data: seeds solved | $S_5$, tuned: seeds solved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Quadratic | 2200 | **300** | 5/5 | 4/5 | 3/3 |
| `cos` | not solved | 350 | 5/5 | 4/5 | 3/3 |
| `S1-Trig` | **1300** | 450 | 4/5 | 0/5 | 0/3 |
| `S1-Phase` | 2250 | 800 | 2/5 | 0/5 | 0/3 |
| ReLU | 4225 (4/5 seeds) | 850 | 0/5 | 0/5 | 3/3 |
| `sin` | not solved | 1150 | 0/5 | 0/5 | 2/3 |

The first two columns use 30% training data and 5 seeds; $S_5$ uses 50% and 3 seeds, with a limit of 6,000 steps.

### Verdict on the hypotheses

* **H1 (Grokking Acceleration): partly supported.** `S1-Trig` generalizes sooner than ReLU and from less data, but tuning shrinks the speedup from about 3x to 2x, and `S1-Phase` is no faster than tuned ReLU. Grokking is shortened, not eliminated.
* **H2 (Task Specificity): not supported.** Multiplication by nonzero numbers mod a prime is addition mod $p-1$ with relabelled tokens, which learned embeddings can absorb, so it is not a harder test. On $(a^2 + ab + b^2) \bmod p$, no model got above chance with shared settings.
* **H3 (Phase Collapse): not tested** in this study.
* **Circle geometry vs. periodicity:** neither explains the gains well. Plain `cos` and the non-periodic quadratic activation beat both $S^1$ models after tuning. *(Note: Huang & Li, 2025 [[arXiv:2511.23443](https://arxiv.org/abs/2511.23443)] independently prove expressivity and sample-complexity benefits of `sin` over ReLU on modular addition; our results complement theirs by showing that with small biases under weight decay, even `cos` and `quadratic` outperform `sin` by ~3x in steps and solve 15–20% splits where `sin` fails.)*

## 6. Next Steps

1. Test whether **even activations** are what matters: $\cos\Phi$ behaves like $1 - \Phi^2/2$ near zero, while $\sin\Phi$ is almost linear. Compare `cos`, `sin` and `S1` at several initial phase scales and biases.
2. Repeat the sweep with settings tuned at each training fraction and a wider learning-rate grid.
3. Run $S_5$ for longer to see whether the $S^1$ models eventually solve it.
4. Otherwise, move on to problems whose inputs and outputs are really circular (Gap 4), where the geometry is part of the task.

---

## 7. Key References

1. Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [PDF](../papers/power2022_grokking.pdf) · [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
2. Liu, Z., Michaud, E. J., & Tegmark, M. (2022). *Omnigrok: Grokking Beyond Algorithmic Data.* **ICLR 2023**. [PDF](../papers/liu2022_omnigrok.pdf) · [arXiv:2210.01117](https://arxiv.org/abs/2210.01117)
3. Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability.* **ICLR 2023**. [PDF](../papers/nanda2023_progress_measures_grokking.pdf) · [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
4. Gromov, A. (2023). *Grokking modular arithmetic.* [PDF](../papers/gromov2023_grokking_modular_arithmetic.pdf) · [arXiv:2301.02679](https://arxiv.org/abs/2301.02679)
5. Chughtai, B., Chan, L., & Nanda, N. (2023). *A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations.* **ICML 2023**. [PDF](../papers/chughtai2023_toy_model_universality.pdf) · [arXiv:2302.03025](https://arxiv.org/abs/2302.03025)
6. Varma, V., Shah, R., Kenton, Z., Kramár, J., & Kumar, R. (2023). *Explaining Grokking Through Circuit Efficiency.* **ICLR 2024**. [PDF](../papers/varma2023_grokking_circuit_efficiency.pdf) · [arXiv:2309.02390](https://arxiv.org/abs/2309.02390)
7. Huang, T., & Li, Z. (2025). *Provable Benefits of Sinusoidal Activation for Modular Addition.* [PDF](../papers/huang2025_sinusoidal_modular_addition.pdf) · [arXiv:2511.23443](https://arxiv.org/abs/2511.23443)
8. Aizenberg, I. (2011). *Complex-Valued Neural Networks with Multi-Valued Neurons.* **Springer** (book). [PDF](../papers/aizenberg2011_mvn.pdf) · [DOI](https://doi.org/10.1007/978-3-642-20353-4)
9. Sitzmann, V., et al. (2020). *Implicit Neural Representations with Periodic Activation Functions (SIREN).* **NeurIPS 2020**. [PDF](../papers/sitzmann2020_siren.pdf) · [arXiv:2006.09661](https://arxiv.org/abs/2006.09661)
10. Miyato, T., Löwe, S., Geiger, A., & Welling, M. (2025). *Artificial Kuramoto Oscillatory Neurons (AKOrN).* **ICLR 2025 Oral**. [PDF](../papers/miyato2025_akorn.pdf) · [arXiv:2410.13821](https://arxiv.org/abs/2410.13821)
