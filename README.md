# Unit-Circle ($S^1$) & Toroidal Neural Networks (`unit-circle-nn`)

> **Exploring singularity-free, non-linear unit-circle ($S^1$) and toroidal ($\mathbb{T}^d$) neural architectures: grokking, deep phase stability, periodic extrapolation, circular domains, outlier-free phase quantization, and activation spectral bias.**

---

## 1. Overarching Research Vision

Modern deep learning relies almost exclusively on unbounded Euclidean activations (`ReLU`, `GELU`, `SiLU`) operating in $\mathbb{R}^d$. While broadly effective, Euclidean activations struggle whenever problems involve **periodicity, modular/cyclic structure, phase interference, circular topology, or extreme low-bit quantization** (due to activation outliers).

This repository investigates **native unit-circle ($S^1$) neural building blocks**, where every neuron maps radian input angles $\boldsymbol{\theta} \in \mathbb{T}^{d_{\text{in}}}$ to a strictly bounded output vector $\mathbf{v} = (\cos\Phi, \sin\Phi) \in S^1$, so that every hidden layer lives natively on a torus $\mathbb{T}^d = (S^1)^d$:

**Smooth Trigonometric $S^1$ Layer (strictly $2\pi$-periodic, $C^\infty$, singularity-free):**

```math
\Phi_j(\boldsymbol{\theta}) = b_j + \sum_{k=1}^{n} w_{jk}\sin(\theta_k + \phi_{jk}) \equiv b_j + \sum_{k=1}^{n}\left(A_{jk}\cos\theta_k + B_{jk}\sin\theta_k\right), \qquad \mathbf{v}_j = \begin{pmatrix}\cos\Phi_j \\ \sin\Phi_j\end{pmatrix} \in S^1
```

**Additive-Phase $S^1$ Layer (direct Fourier rotation inductive bias):**

```math
\Phi_j(\boldsymbol{\theta}) = b_j + \sum_{k=1}^{n} W_{jk}\theta_k, \qquad \mathbf{v}_j = \begin{pmatrix}\cos\Phi_j \\ \sin\Phi_j\end{pmatrix} \in S^1
```

**Winding-Preserving Residual (continuous $S^1$ skip connection):**

```math
\theta_j^{(\ell+1)} = \theta_j^{(\ell)} + g_j\,\Phi_j(\boldsymbol{\theta}^{(\ell)}), \qquad \Phi_j \text{ from the smooth trigonometric layer}
```

Rather than treating $S^1$ neurons as a generic drop-in replacement for every task, this project tests them systematically on **classical ML gaps where circular and phase geometry are genuinely native**, always using fair, parameter-matched baselines and zero input-encoding leakage.

### Prior Work

**The $S^1$ layer is not new.** This project tests an existing idea and does not propose a new architecture. The closest matches we found are:

* **Phasor networks.** Neurons on the unit circle go back at least to Noest (1988) and Aizenberg (2011). Deep Phasor Networks (Olin-Ammentorp & Bazhenov, 2021) and spiking phasor networks (Bybee et al., 2022) train them with backpropagation. Both report lower accuracy than `ReLU`, on Fashion-MNIST and CIFAR-10 respectively. Bybee et al. divide a weighted sum by its length, which is undefined at zero without a threshold. The layers here take $`\cos`$ and $`\sin`$ of a phase instead and avoid that problem.
* **Fourier Analysis Networks (FAN; Dong et al., 2024).** Their FSNN baseline stacks $`\cos`$ and $`\sin`$ units with shared weights. Apart from bias terms, it is essentially the smooth $S^1$ layer above. It failed to learn in their language-modeling test, and they argue that stacking it spends most weights on frequencies. FAN mixes such pairs with ordinary units instead. We did not test FAN.

* **Learning frequencies (Gap 03).** Belcák & Wattenhofer (2022) had already shown that networks with periodic activations fail to extrapolate, and Lange et al. (2021) had already combined a global frequency search with a neural network. We found these papers only after running our experiments ([search notes](03_periodic_extrapolation/NOTES.md#10-literature-search-on-learning-frequencies)).

What this repository adds is a set of controlled comparisons, above all against plain `cos` at equal parameters. Apart from the Gap 03 overlap above, we did not find these exact comparisons in the papers we checked, but the search was not exhaustive.

---

## 2. Research Roadmap (Six Gaps)

| # | Folder | Research Question | Core Hypothesis & Baselines | Status |
| :---: | :--- | :--- | :--- | :---: |
| **01** | [`01_grokking/`](01_grokking/) | **Eliminating Grokking in Modular & Group Arithmetic** | Tested whether native $S^1$ layers eliminate grokking on $(a+b)\bmod p$, $(a\cdot b)\bmod p$, and $S_5$ using random discrete embeddings. **Verdict:** grokking is shortened, not eliminated. `S1-Trig` beats even tuned ReLU on addition (about 2x sooner), but tuned `quadratic` and `cos` do better, and both $S^1$ models solved 0/3 seeds on $S_5$ within 6,000 steps ([details](01_grokking/NOTES.md#5-results-december-2026)). | **Concluded (negative)** |
| **02** | [`02_phase_collapse/`](02_phase_collapse/) | **Deep $S^1$ Signal Propagation & Initialization** | Does mean-field theory predict when deep $S^1$ networks collapse or become chaotic, and does $S^1$ differ from plain `cos`? **Verdict:** the theory works at initialization, but `cos` follows the same curve, so it gives no reason to expect an advantage. Training 20-layer networks was not pursued, because Gap 03 found no advantage for $S^1$ ([details](02_phase_collapse/NOTES.md#8-results)). | **Concluded (theory confirmed, no advantage; training not tested)** |
| **03** | [`03_periodic_extrapolation/`](03_periodic_extrapolation/) | **Out-of-Domain Periodic & Coupled-Oscillator Extrapolation** | Can any network continue sums of waves, phase-modulated (FM) waves or coupled-oscillator trajectories beyond the training window, and does $S^1$ do it best? **Verdict:** none could. $S^1$, `cos` and learnable Fourier features all fit the training window and failed beyond it, so the comparison was not run. A classical frequency-estimation method solved the sum of waves almost exactly ([details](03_periodic_extrapolation/NOTES.md#8-results)). | **Concluded (negative)** |
| **04** | [`04_toroidal_domains/`](04_toroidal_domains/) | **End-to-End Toroidal Networks ($`\mathbb{T}^{d_0} \to \mathbb{T}^{d_L}`$)** | When inputs and outputs are angles (robot-arm kinematics, coupled phase-oscillator flows), do tied `cos`/`sin` pairs or a winding-preserving residual outperform parameter-matched baselines? **Verdict:** no. The residual beat GELU networks on the oscillators, but lost to a quadratic network on the arm and to a plain `cos` network on the oscillators ([details](04_toroidal_domains/NOTES.md#8-results)). | **Concluded (negative)** |
| **05** | [`05_phase_quantization/`](05_phase_quantization/) | **Low-Bit Phase Quantization (2–4 Bit)** | $S^1$ activations need no clipping range, because phases wrap around the circle. Does rounding them to 4, 8 or 16 points keep more accuracy than fairly quantized `ReLU`, `GELU`, `tanh` and `cos` networks of the same size? **Verdict:** no. On Fashion-MNIST it lost to all five baselines on every seed, both when rounded to 3 bits after training and when trained at 2 bits. Outliers did occur in `ReLU`, but fitting the step size handled them ([details](05_phase_quantization/NOTES.md#8-results)). | **Concluded (negative)** |
| **06** | [`06_activation_frequency/`](06_activation_frequency/) | **Activation Spectral Bias & the $`2^L`$ Harmonic Crossover** | Emerged from Gaps 01 & 04: on circular inputs $`[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}]`$, does target harmonic order $M$ relative to the polynomial ceiling $`2^L`$ predict the exact crossover between `quadratic` and `cos_rand` (against `GELU`, `ReLU`, and `Hat`)? **Verdict:** only partly. On synthetic targets at $L = 2$, a plain quadratic network beats `cos` at order 4 and loses at order 5, as predicted (though `GELU` also beats `cos` up to order 5, and `Hat` matches `ReLU` on test error). On the Gap 04 oscillator flow, `cos` is ahead at every flow time, even where almost all the energy is below the ceiling ([details](06_activation_frequency/NOTES.md#8-results)). | **Mixed (gate passed, flow test failed)** |

### Overall Conclusions

**Static feedforward $S^1$ layers (`[cos Φ, sin Φ]`) did not clearly beat the best tuned, parameter-matched baseline on any task.** They did beat some baselines: tuned `ReLU` on modular addition (Gap 01), `GELU` networks on the oscillators and plain `cos` on the robot arm (Gap 04). Before tuning, `S1-Trig` was also the fastest model on modular addition, but `quadratic` and `cos` overtook it once every model was tuned. Gap 03 could not rank the networks because all of them failed, Gap 02 measured untrained networks, and Gap 06 did not test $S^1$.

1. **A simpler activation was at least as good each time, most often plain `cos`.** `cos` did better than $S^1$ on grokking (Gap 01), coupled-oscillator flows (Gap 04) and low-bit quantization (Gap 05), and follows the same infinite-width signal-propagation curve at initialization (Gap 02). One likely reason is width: a tied $`(\cos\Phi, \sin\Phi)`$ pair doubles the outgoing weights, so $S^1$ layers are about 20–30% narrower at equal parameters. We did not isolate this as the cause.
2. **Rounding on the circle is coarser.** In calculations at 2 and 3 bits, it has about 4× the relative error of `ReLU` or `tanh` with a fitted step, and about 2.5–3× that of `GELU`. In trained networks, $S^1$ at 4 bits was close to the baselines at 3 bits. Fitting the step size already handled most of the `ReLU` and `GELU` outlier problem on Fashion-MNIST (Gap 05).
3. **No network extrapolated (Gap 03).** $S^1$, `cos` and learnable Fourier features all fit the training window and failed beyond it. The $S^1$ residual network can represent the phase-modulated wave exactly with hand-set weights, but training did not find that solution. In a follow-up, supplying the true frequencies and keeping them fixed cut the error from about 1.1 to between 0.40 and 0.64 on this wave. If training could move them, about half or more of that gain was lost. So wrong frequencies are a large part of the failure, but not all of it. Much of this was already known (see [Prior Work](#prior-work)).
4. **Not tested:** networks that mix $S^1$ and ordinary units (FAN), networks with iterative synchronization (AKOrN, KoPE), trained networks with 20 or more layers, and large models.

This repository is concluded as a completed empirical audit of static feedforward $S^1$ networks.

### Possible Future Directions

None of these is planned, and each would need a full literature search first.

**Forecasting from very short recordings**
* **What is already solved:** Lange et al. (2021) find the frequencies and learn the signal's shape together, but their synthetic test has one frequency and at least 80 cycles of data.
* **Why it is interesting:** the [true-frequency check](03_periodic_extrapolation/NOTES.md#9-follow-up-true-frequency-check) in Gap 03 showed that networks extrapolate much better when they start with the right frequencies and cannot change them.
* **First question to ask:** does the method of Lange et al. still work with three frequencies and only 1 to 6 cycles of each? If not, is it because the data cannot determine the signal?
* **Main obstacles:** the task may be impossible with so little data, and signal processing already has a large literature on short recordings.

**Iterative oscillator networks (AKOrN, KoPE)**
* **What is different:** units adjust their phases to each other over several steps, instead of computing one fixed phase per layer. AKOrN also uses unit vectors in more than two dimensions. None of our results apply to these networks.
* **Why it is interesting:** the authors report gains on specific tasks. For AKOrN (Miyato et al., 2025), these are object discovery, reasoning and robustness. For KoPE (Xiao et al., 2026), they are training efficiency and structured vision tasks. We have not reproduced any of this.
* **First question to ask:** at equal parameters *and* equal computing time, do the synchronization steps beat an ordinary network that repeats its layers the same number of times?
* **Main obstacles:** an active research field, and probably more computing power than a laptop.

**Phase-based hardware (optical and spiking)**
* **What is different:** in some optical and spiking systems, a phase is a natural way to represent a signal. There, $S^1$ units would not need to beat `cos` on accuracy. Lower energy use or simpler hardware could be enough.
* **Why it is interesting:** Bybee et al. (2022) map phasor networks to spike timing. They tested this in simulation, not on a physical chip.
* **First question to ask:** for one specific device, how much energy or time does a phase-based network save at equal accuracy, once converting signals in and out is included?
* **Main obstacles:** it needs hardware knowledge and a realistic device model or simulator. Our results were measured in software and say nothing about energy.

---

## 3. Repository Structure

```text
unit-circle-nn/
├── README.md                  # Overarching vision, math, and 6-gap roadmap (this file)
├── environment.yml            # Conda environment
├── .gitignore                 # Standard Python / PyTorch ignores
├── papers/                    # Local copies of reference PDFs
├── 01_grokking/
│   ├── NOTES.md                    # Gap 1 research note, hypotheses, and negative results
│   ├── grokking_experiments.ipynb  # Full study: six activations, tuning, data sweep, S5
│   ├── grokking_lib.py             # Batched training engine used by the notebook
│   ├── results/                    # Saved CSVs and figures
│   └── s1_grokking_exp.py          # Original minimal ReLU vs. S1 script
├── 02_phase_collapse/
│   ├── NOTES.md                    # Gap 2 theory, plan, and results
│   ├── init_experiments.ipynb      # Initialization study: S1 and cos networks up to 32 layers
│   ├── deep_s1_lib.py              # Random deep networks and their measurements
│   ├── run_init.py                 # Runs the study and saves results
│   ├── test_deep_s1_lib.py         # Checks on initialization, gradients and normalization
│   └── results/                    # Saved CSVs and figures
├── 03_periodic_extrapolation/
│   ├── NOTES.md                    # Gap 3 plan, negative results, follow-up, and literature search
│   ├── feasibility_experiments.ipynb  # Feasibility check: five networks on three tasks
│   ├── true_freq_check.ipynb       # Follow-up: networks given the true frequencies
│   ├── extrap_lib.py               # Tasks, models, batched training and classical references
│   ├── run_feasibility.py, run_true_freq.py  # Run the experiments and save results
│   ├── test_extrap_lib.py          # Checks on tasks, models and training
│   └── results/                    # Saved CSVs, predictions and figures
├── 04_toroidal_domains/
│   ├── NOTES.md                    # Gap 4 plan, decision rule, and negative results
│   ├── gate_experiments.ipynb      # Gate study: six models on two angle-to-angle tasks
│   ├── toroidal_lib.py             # Tasks, models, batched training and tuning
│   ├── run_gate.py                 # Runs the gate and saves results
│   ├── test_toroidal_lib.py        # Checks on tasks, models and training
│   └── results/                    # Saved CSVs and figures
├── 05_phase_quantization/
│   ├── NOTES.md                    # Gap 5 plan, decision rule, and negative results
│   ├── gate_experiments.ipynb      # Gate study: six activations rounded to 2, 3 and 4 bits
│   ├── quant_lib.py                # Data, quantizers, batched training and tuning
│   ├── run_gate.py                 # Runs the gate and saves results
│   ├── test_quant_lib.py           # Checks on quantizers, gradients and training
│   └── results/                    # Saved CSVs and figures
└── 06_activation_frequency/
    ├── NOTES.md                    # Gap 6 plan, decision rule, and results
    ├── gate_experiments.ipynb      # Gate study: four models across target orders 2 to 6
    ├── flow_experiments.ipynb      # Follow-up: oscillator flow-time sweep, ReLU and Hat
    ├── freq_lib.py                 # Targets, models, batched training and tuning
    ├── flow_lib.py                 # Flow-time sweep, built on the Gap 4 engine
    ├── run_gate.py, run_flow.py    # Run the experiments and save results
    ├── test_freq_lib.py            # Checks on targets, the quadratic ceiling and training
    ├── test_flow_lib.py            # Checks on the flow sweep, including reproducing Gap 4
    └── results/                    # Saved CSVs and figures
```

---

## 4. Quickstart

Create the conda environment (training automatically uses `cuda`, Apple Silicon `mps`, or `cpu`):

```bash
conda env create -f environment.yml
conda activate unit-circle-nn
jupyter lab
```

Open any study notebook (`01_grokking/grokking_experiments.ipynb`, `02_phase_collapse/init_experiments.ipynb`, `03_periodic_extrapolation/feasibility_experiments.ipynb`, `03_periodic_extrapolation/true_freq_check.ipynb`, `04_toroidal_domains/gate_experiments.ipynb`, `05_phase_quantization/gate_experiments.ipynb`, `06_activation_frequency/gate_experiments.ipynb`, or `06_activation_frequency/flow_experiments.ipynb`). All notebooks load saved results from their `results/` folders by default; to recompute from scratch, set `RERUN = True` in `01_grokking/grokking_experiments.ipynb` (about 40 minutes on an Apple M1) or clear `results/` and run the corresponding script (`run_init.py`, `run_feasibility.py`, `run_true_freq.py`, `run_gate.py` or `run_flow.py`) for Gaps 02 to 06. Gap 05 downloads Fashion-MNIST (about 30 MB) on first use.

---

## 5. Key Background Literature

* **Phasor & Multi-Valued Neurons:**
  * Noest (1988) — *Discrete-state phasor neural networks* (*Phys. Rev. A*) · [PDF](papers/noest1988_phasor_neural_networks.pdf) · [DOI](https://doi.org/10.1103/PhysRevA.38.2196)
  * Aizenberg (2011) — *Complex-Valued Neural Networks with Multi-Valued Neurons* (Springer book) · [PDF](papers/aizenberg2011_mvn.pdf) · [DOI](https://doi.org/10.1007/978-3-642-20353-4)
  * Frady & Sommer (2019) — *Robust computation with rhythmic spike patterns* (*PNAS*) · [PDF](papers/frady2019_phasor_spike_patterns.pdf) · [arXiv](https://arxiv.org/abs/1901.07718)
  * Bybee, Frady, & Sommer (2022) — *Deep Learning in Spiking Phasor Neural Networks* · [PDF](papers/bybee2022_spiking_phasor_networks.pdf) · [arXiv](https://arxiv.org/abs/2204.00507)
* **Periodic & Oscillatory Deep Learning:**
  * Dong et al. (2024) — *FAN: Fourier Analysis Networks* · [PDF](papers/dong2024_fan.pdf) · [arXiv](https://arxiv.org/abs/2410.02675)
  * Sitzmann et al. (2020) — *Implicit Neural Representations with Periodic Activation Functions (SIREN)* (*NeurIPS 2020*) · [PDF](papers/sitzmann2020_siren.pdf) · [arXiv](https://arxiv.org/abs/2006.09661)
  * Miyato et al. (2025) — *Artificial Kuramoto Oscillatory Neurons (AKOrN)* (*ICLR 2025 Oral*) · [PDF](papers/miyato2025_akorn.pdf) · [arXiv](https://arxiv.org/abs/2410.13821)
  * Xiao, Wang, Han, Shan, & Li (2026) — *Kuramoto Oscillatory Phase Encoding (KoPE)* (*ICML 2026*) · [PDF](papers/xiao2026_kope.pdf) · [arXiv](https://arxiv.org/abs/2604.07904)
* **Grokking & Circular Representations:**
  * Power et al. (2022) — *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets* · [PDF](papers/power2022_grokking.pdf) · [arXiv](https://arxiv.org/abs/2201.02177)
  * Liu, Michaud, & Tegmark (2022 / *ICLR 2023*) — *Omnigrok: Grokking Beyond Algorithmic Data* · [PDF](papers/liu2022_omnigrok.pdf) · [arXiv](https://arxiv.org/abs/2210.01117)
  * Gromov (2023) — *Grokking modular arithmetic* · [PDF](papers/gromov2023_grokking_modular_arithmetic.pdf) · [arXiv](https://arxiv.org/abs/2301.02679)
  * Nanda et al. (2023) — *Progress measures for grokking via mechanistic interpretability* (*ICLR 2023*) · [PDF](papers/nanda2023_progress_measures_grokking.pdf) · [arXiv](https://arxiv.org/abs/2301.05217)
  * Chughtai, Chan, & Nanda (2023) — *A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations* (*ICML 2023*) · [PDF](papers/chughtai2023_toy_model_universality.pdf) · [arXiv](https://arxiv.org/abs/2302.03025)
  * Varma et al. (2023 / *ICLR 2024*) — *Explaining Grokking Through Circuit Efficiency* · [PDF](papers/varma2023_grokking_circuit_efficiency.pdf) · [arXiv](https://arxiv.org/abs/2309.02390)
  * Huang & Li (2025) — *Provable Benefits of Sinusoidal Activation for Modular Addition* · [PDF](papers/huang2025_sinusoidal_modular_addition.pdf) · [arXiv](https://arxiv.org/abs/2511.23443)
* **Spectral Bias & Polynomial/Activation Theory:**
  * Choraria et al. (2022) — *The Spectral Bias of Polynomial Neural Networks* · [PDF](papers/choraria2022_polynomial_spectral_bias.pdf) · [arXiv](https://arxiv.org/abs/2202.13473)
  * Hong, Siegel, Tan, & Xu (2022) — *On the Activation Function Dependence of the Spectral Bias of Neural Networks* · [PDF](papers/hong2022_activation_spectral_bias.pdf) · [arXiv](https://arxiv.org/abs/2208.04924)
* **Low-Bit Quantization & Phase Networks:**
  * Choi et al. (2018) — *PACT: Parameterized Clipping Activation for Quantized Neural Networks* · [PDF](papers/choi2018_pact.pdf) · [arXiv](https://arxiv.org/abs/1805.06085)
  * Esser et al. (2020) — *Learned Step Size Quantization (LSQ)* (*ICLR 2020*) · [PDF](papers/esser2020_lsq.pdf) · [arXiv](https://arxiv.org/abs/1902.08153)
  * Bhalgat et al. (2020) — *LSQ+: Improving low-bit quantization through learnable offsets and better initialization* (*CVPR Workshops 2020*) · [PDF](papers/bhalgat2020_lsq_plus.pdf) · [arXiv](https://arxiv.org/abs/2004.09576)
  * Ni et al. (2021) — *WrapNet: Neural Net Inference with Ultra-Low-Precision Arithmetic* (*ICLR 2021*) · [PDF](papers/ni2021_wrapnet.pdf) · [arXiv](https://arxiv.org/abs/2007.13242)
  * Olin-Ammentorp & Bazhenov (2021) — *Deep Phasor Networks: Connecting Conventional and Spiking Neural Networks* · [PDF](papers/olin2021_deep_phasor_networks.pdf) · [arXiv](https://arxiv.org/abs/2106.11908)
  * Vargas et al. (2024) — *BiPer: Binary Neural Networks using a Periodic Function* · [PDF](papers/vargas2024_biper.pdf) · [arXiv](https://arxiv.org/abs/2404.01278)
* **Deep Signal Propagation & Periodic Extrapolation:**
  * Poole et al. (2016) — *Exponential expressivity in deep neural networks through transient chaos* (*NeurIPS 2016*) · [PDF](papers/poole2016_transient_chaos.pdf) · [arXiv](https://arxiv.org/abs/1606.05340)
  * Schoenholz et al. (2017) — *Deep Information Propagation* (*ICLR 2017*) · [PDF](papers/schoenholz2017_deep_information_propagation.pdf) · [arXiv](https://arxiv.org/abs/1611.01232)
  * Ziyin, Hartwig, & Ueda (2020) — *Neural Networks Fail to Learn Periodic Functions and How to Fix It* (*NeurIPS 2020*) · [PDF](papers/ziyin2020_snake_periodic.pdf) · [arXiv](https://arxiv.org/abs/2006.08195)
  * Gashler & Ashmore (2014) — *Training Deep Fourier Neural Networks To Fit Time-Series Data* · [PDF](papers/gashler2014_deep_fourier_networks.pdf) · [arXiv](https://arxiv.org/abs/1405.2262)
  * Godfrey & Gashler (2017) — *Neural Decomposition of Time-Series Data for Effective Generalization* · [PDF](papers/godfrey2017_neural_decomposition.pdf) · [arXiv](https://arxiv.org/abs/1705.09137)
  * Lange, Brunton, & Kutz (2021) — *From Fourier to Koopman: Spectral Methods for Long-term Time Series Prediction* (*JMLR*) · [PDF](papers/lange2021_fourier_to_koopman.pdf) · [arXiv](https://arxiv.org/abs/2004.00574)
  * Belcák & Wattenhofer (2022) — *Periodic Extrapolative Generalisation in Neural Networks* · [PDF](papers/belcak2022_periodic_extrapolation.pdf) · [arXiv](https://arxiv.org/abs/2209.10280)
  * Hayes, Saitis, & Fazekas (2022) — *Sinusoidal Frequency Estimation by Gradient Descent* · [PDF](papers/hayes2022_sinusoidal_frequency_gradient_descent.pdf) · [arXiv](https://arxiv.org/abs/2210.14476)
  * Mallen, Lange, & Kutz (2024) — *Deep Probabilistic Koopman: Long-term time-series forecasting under periodic uncertainties* (*International Journal of Forecasting*) · [arXiv](https://arxiv.org/abs/2106.06033)
  * Tancik et al. (2020) — *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (*NeurIPS 2020*) · [PDF](papers/tancik2020_fourier_features.pdf) · [arXiv](https://arxiv.org/abs/2006.10739)
  * Xu et al. (2021) — *How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks* (*ICLR 2021*) · [PDF](papers/xu2021_how_networks_extrapolate.pdf) · [arXiv](https://arxiv.org/abs/2009.11848)
