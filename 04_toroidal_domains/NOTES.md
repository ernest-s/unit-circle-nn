# Gap 04 Research Plan: Toroidal Neural Networks and Winding ($`\mathbb{T}^{d_{\text{in}}} \to \mathbb{T}^{d_{\text{out}}}`$)

**Project Type:** Independent Classical ML Side Project  
**Status:** Active (Planning, revised after review)  
**Date:** December 2026

---

## 1. Motivation & Lessons Carried Over from Gap 01

In [`01_grokking/`](../01_grokking/NOTES.md), $S^1$ layers beat ReLU on modular addition in the best case (`S1-Trig`) but lost to tuned `quadratic` and `cos` baselines, and were the slowest models on $S_5$. One possible reason is that even activations produce products of the two operands directly, but **this has not been tested**. Discrete tokens also have no circular structure of their own, so Gap 01 says little about tasks whose inputs and outputs really are angles.

**What does not set $S^1$ layers apart here.** Once inputs are encoded as $(\cos\theta, \sin\theta)$ and outputs are normalized 2D vectors:
* Every such model is exactly $2\pi$-periodic, including `quad_circ` and `gelu_circ`.
* `cos` units are not incomplete: a bias turns them into `sin` units, since $\cos(\Phi - \pi/2) = \sin\Phi$.
* `s1_trig` is a `cos` network whose units come in tied pairs with phases $\Phi$ and $\Phi - \pi/2$.

**What might.** When an input angle makes a full turn, an output angle may also make a whole number of turns. This *winding number* is a topological property of the target map.
* A layer $\Phi = W[\cos\theta, \sin\theta] + b$ is an ordinary periodic function, so the phases it produces never wind.
* A residual $\theta + g \Phi(\theta)$ keeps the winding of $\theta$ and stays continuous.

**Research questions:**
1. Does tying `cos`/`sin` pairs help, compared with untied `cos` units?
2. Does a winding-preserving residual help, compared with Euclidean networks that also have skip connections?

---

## 2. Fairness Rules

1. **Equal circular I/O:** Every primary model receives $`[\cos\boldsymbol{\theta}, \sin\boldsymbol{\theta}] \in \mathbb{R}^{2d_{\text{in}}}`$, uses the same normalized 2D readout, and trains with the same circular loss. `relu_raw` is only a reference for seam failure at $\pm\pi$.
2. **Matched parameter counts:** Within 1% at each depth. Paired units have two outputs each, so also report the number of units and hidden features.
3. **Separate seeds:** Tune `lr`, `wd` and `init_scale` per model on seeds `100, 101`; evaluate on seeds `0..4`. If the best setting is at the edge of the grid, extend the grid before evaluating.
4. **Skip connections on both sides:** The $S^1$ residual model is compared with a Euclidean model that also has skip connections (`gelu_res`).
5. **Trivial references:** Report simple non-learned predictions for each task, so small errors are not mistaken for learning.

---

## 3. Benchmark Tasks

### Task 1: Planar Arm Kinematics ($`\mathbb{T}^4 \to \mathbb{T}^4`$)
Relative joint angles $`\boldsymbol{\theta} \in \mathbb{T}^4`$ give cumulative link orientations $`\alpha_k = \sum_{j \le k}\theta_j`$. Predict the bearing from each joint to the end-effector:

```math
\psi_m(\boldsymbol{\theta}) = \mathrm{atan2}\left(\sum_{k=m}^{4} L_k \sin\alpha_k,\ \sum_{k=m}^{4} L_k \cos\alpha_k\right), \qquad m = 1, \dots, 4
```

* **Link lengths** are $`L = (1, 0.5, 0.25, 0.125)`$. Each link is longer than all later links combined, so the sums never vanish and every target is smooth. (Lengths such as $`(1, 0.8, 0.6, 0.4)`$ let the arm fold until $`\psi_1`$ or $`\psi_2`$ is undefined.)
* **Winding:** $`\psi_m`$ turns once with each of $`\theta_1, \dots, \theta_m`$ and not with later joints.
* **Trivial reference:** $`\hat\psi_m = \alpha_m`$, which ignores later links. It is exact for $`\psi_4`$, so report errors per output as well as the mean.

### Task 2: Coupled Phase-Oscillator Flow ($`\mathbb{T}^8 \to \mathbb{T}^8`$)
Integrate a Kuramoto-Sakaguchi system with RK4 and learn the flow map $`\boldsymbol{\theta}(0) \mapsto \boldsymbol{\theta}(T)`$:

```math
\frac{d\theta_j}{dt} = \omega_j + \sum_{k \ne j} W_{jk}\sin(\theta_k - \theta_j + \gamma_{jk}), \qquad j = 1, \dots, 8
```

* **Starting settings:** $`W_{jk} \sim \mathcal{N}(0, K^2/8)`$ with $K = 1$, $`\omega_j \sim \mathcal{N}(0, 0.25)`$, $`\gamma_{jk} \sim \mathcal{U}(-\pi/2, \pi/2)`$, $T = 1$, RK4 step $0.01$, all drawn once from a fixed seed.
* **Difficulty check:** Before training any model, measure the median displacement of $\theta$ over time $T$. If it is below 20° or above 90°, change $T$, then freeze the system.
* **Winding:** The flow deforms continuously from the identity, so output $j$ turns once with $`\theta_j`$ and not with the others.
* **Trivial reference:** no change, $`\hat{\boldsymbol{\theta}}(T) = \boldsymbol{\theta}(0)`$.
* **Rollout test:** Iterate the learned map for up to 20 steps.

### Task 3 (only if the gate passes): 3D Rotation Composition
Predict $`R_3 = R_1 R_2`$ from two rotations. Inputs and outputs use the 6D form (the first two matrix columns), orthonormalized on output, and the error is the geodesic rotation angle. Euler angles are avoided because limiting the inputs does not keep the output away from gimbal lock. $SO(3)$ is not a torus, so this is an exploratory test outside the $S^1$ setting. The target is bilinear in the matrix entries, which may favor `quad_circ`.

---

## 4. Models & Loss

### Shared Readout and Loss
A linear layer maps the last hidden features to one 2D vector $`\mathbf{u}_m`$ per target angle, normalized as $`\hat{\mathbf{v}}_m = \mathbf{u}_m / \sqrt{\Vert\mathbf{u}_m\Vert_2^2 + \epsilon}`$. The loss is:

```math
\mathcal{L}_{\text{circ}} = \frac{1}{M}\sum_{m=1}^{M}\left(1 - \hat{v}_{m,x}\cos\psi_m - \hat{v}_{m,y}\sin\psi_m\right)
```

The $S^1$ models use this readout too. Ending with $(\cos\Phi, \sin\Phi)$ from a periodic $\Phi$ would give outputs that cannot wind, so they could not represent either task. In a check on the one-dimensional identity map, that output layer left a worst-case error of about 177°, against 0.1° or less with the shared readout.

### Models

| Model | Hidden layer | Purpose | Stage |
| :--- | :--- | :--- | :---: |
| `gelu_circ` | `Linear -> GELU` | Smooth Euclidean baseline | Gate |
| `gelu_res` | `gelu_circ` with hidden skips and an input-to-output skip | Euclidean residual control | Gate |
| `quad_circ` | `Linear -> LayerNorm -> x^2` | Gap 01 winner | Gate |
| `cos_rand` | `Linear -> cos`, biases drawn from $[0, 2\pi)$ | Untied version of `s1_trig` | Gate |
| `s1_trig` | $\Phi = W[\cos\theta, \sin\theta] + b \mapsto (\cos\Phi, \sin\Phi)$ | Tied `cos`/`sin` pairs | Gate |
| **`s1_res`** (primary) | $\theta \leftarrow \theta + g \Phi(\theta)$ | Winding-preserving residual | Gate |
| `relu_circ`, `relu_raw` | `Linear -> ReLU` | Standard and seam-failure references | Later |

**`gelu_res`:** hidden layers after the first compute $h + g \mathrm{GELU}(Wh + b)$, and the readout becomes $`\mathbf{u}_m + s_m(\cos\theta_m, \sin\theta_m)`$ with learnable $`s_m`$.

**`s1_res`:** each of the $H$ hidden phases starts as a copy of one input angle, assigned evenly across units, and each layer applies:

```math
\theta^{(\ell+1)} = \theta^{(\ell)} + g^{(\ell)}\,\Phi^{(\ell)}, \qquad \Phi^{(\ell)} = W^{(\ell)}\left[\cos\theta^{(\ell)}, \sin\theta^{(\ell)}\right] + b^{(\ell)}
```

The hidden features passed to the readout are $`[\cos\theta^{(L)}, \sin\theta^{(L)}]`$. This is continuous for every value of $g$, and each unit keeps the winding of the input it started from. The earlier version, with a wrapped difference $\mathrm{atan2}(\sin(\Phi - \theta), \cos(\Phi - \theta))$, is dropped: it jumps where $\Phi$ and $\theta$ are opposite, and at $g = 0.5$ this caused output jumps of about 180° in all 64 units tested.

---

## 5. Metrics & Hypotheses

### Metrics
1. **Mean and 95th-percentile angular error** in degrees, per output and averaged.
2. **Sample efficiency:** error for $`N_{\text{train}} \in \lbrace 100, 300, 1000, 3000, 10000 \rbrace`$.
3. **Held-out wedge:** exclude $`\theta_1 \in [-\pi/4, \pi/4]`$ or $`|\theta_1| > 3\pi/4`$ from training and measure the error inside it.
4. **Rollout error (Task 2)** after 1, 5, 10 and 20 steps, next to the no-change reference.
5. **Kuramoto order parameter** $`R^{(\ell)}`$ per layer (depth study only). A low $R$ alone does not mean a layer is useful, so read it together with the error.

### Hypotheses
"Better" means at least 15% lower mean angular error (median over 5 seeds) and a win on at least 4 of 5 paired seeds.

* **H1 (Winding-preserving residual, primary):** On both Task 1 and Task 2 at $`N_{\text{train}} = 1000`$, `s1_res` is better than each of `gelu_circ`, `gelu_res`, `quad_circ` and `cos_rand`.
* **H2 (Tied pairs):** `s1_trig` is better than `cos_rand` on both tasks. *Expected to fail:* a rough tie would mean that pairing itself adds nothing.
* **H3 (Rollout and wedge):** `s1_res` is better than `gelu_res` at 20 rollout steps on Task 2, and inside the held-out wedge on both tasks.
* **H4 (Depth):** From $L = 2$ to $L = 8$, the error of `s1_trig` rises by at least 15% while that of `s1_res` does not.
* **Task 3 is exploratory** and has no pass/fail prediction.

---

## 6. Execution Plan

1. **Build `toroidal_lib.py`:** task generators, matched model factory, loss and metrics. Test that targets have the stated winding, that `s1_res` has no output jumps, and that parameter counts match.
2. **Gate ($L = 2$, $`N_{\text{train}} = 1000`$, Tasks 1 and 2):** Tune and evaluate the six gate models. **Continue only if H1 holds on both tasks.** Otherwise, diagnose, write up the result and stop. Report H2 either way.
3. **If the gate passes:** data-size curves, held-out wedge and rollout tests (H3), with the ReLU references added.
4. **Then:** depth study at $`L \in \lbrace 2, 4, 8 \rbrace`$ (H4) and Task 3.

Results go in this file under `## 8. Results`, whichever way they turn out.

---

## 7. Related Work to Check First

* Rezende et al. (2020), *Normalizing Flows on Tori and Spheres*: smooth maps on circles and tori, including how to keep them invertible. Read this before claiming that winding-preserving layers are new.
