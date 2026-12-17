# Sparse Signal Recovery from Random Measurements (`RAND`)

MATLAB implementation of **Algorithm 3 (Support Set Determination / `RAND`)**, based on our **IEEE ISIT 2026** paper:

> **Sparse Signal Recovery from Random Measurements**  
> Man Ting Wong and Siu-Wing Cheng  
> Hong Kong University of Science and Technology  
> *2026 IEEE International Symposium on Information Theory (ISIT 2026)*  
> Paper: [IEEE Xplore (11653919)](https://ieeexplore.ieee.org/document/11653919) · [arXiv:2601.10569](https://arxiv.org/abs/2601.10569)

## Why Use `RAND`?

Traditional compressed sensing and sparse regression methods recover an unknown `s`-sparse signal `z ∈ ℝⁿ` from noisy linear measurements `b = Az + w` by solving convex optimization problems (e.g., LASSO / L1-minimization) or iterative greedy linear systems. Those solvers can become expensive as `n` and `s` grow.

`RAND` recovers the support set `supp(z)` **without solving any optimization problem or linear system**:

- **Optimization-free & `O(kn log n)` time:** The most complex operation is computing a median and batched matrix-vector products (`Aᵀb`).
- **No prior knowledge of sparsity `s` or noise `σ_w` required at recovery time:** Unlike OMP, BIHT, and NBIHT (which require an upper bound on `s`), `RAND` estimates its own threshold directly from the measurements.
- **Distribution-free:** Unlike Approximate Message Passing (AMP), it requires no prior distribution on `z`.
- **High-performance vectorized MATLAB code:** [`alt_t.m`](./alt_t.m) uses contiguous stacked matrices, `vecnorm`, and batched 3D multiplication (`pagemtimes`).

### How It Works

Using `2 * r₀` i.i.d. Gaussian sensing matrices `A⁽ʳ⁾ ~ N(0, 1/k)` of size `k × n` (with `r₀ = ⌈ln n⌉` and `k = ⌈2s ln n⌉` in experiments):

1. **First `r₀` matrices (threshold estimation):** Compute `σ = median({‖b⁽ʳ⁾‖₂})` to form the threshold `2σ / √k`.
2. **Second `r₀` matrices (support voting):** Compute `v⁽ʳ⁾ = (A⁽ʳ⁾)ᵀ b⁽ʳ⁾` and count, for each coordinate `i ∈ {1, ..., n}`, how many trials satisfy `|vᵢ⁽ʳ⁾| > 2σ / √k`. Coordinates exceeding the majority count `⌈r₀ / 2⌉` are returned as the estimated support.

---

## Benchmark Comparison

Experiments from Section III of the paper compare `RAND` against standard compressed sensing and 1-bit compressed sensing baselines on synthetic binary signals (`z ∈ {0, 1}ⁿ`, `n ∈ {2000, 4000, 8000}`, sparsity `s/n ∈ {1%, 2%, 4%, 8%}`, `k = ⌈2s ln n⌉`, noise `σ_w = 0.1`, `273` independent trials per setting, Intel i9-12900KF / MATLAB R2023b).

Support recovery accuracy is measured by the Jaccard index `R = |supp(x) ∩ supp(z)| / |supp(x) ∪ supp(z)|`, and speedup is `T_baseline / T_RAND`:

| Baseline Method | Category | Requires `s` as Input? | `RAND` Speedup (`T_baseline / T_RAND`) | Support Accuracy vs. `RAND` |
| :--- | :--- | :---: | :---: | :--- |
| **GPSR** | L1-minimization (LASSO) | No | **2.8× – 59.17× faster** | `RAND` achieves higher accuracy |
| **[DWS](https://github.com/zzmartin/dws)** | Dynamic Working Set (LASSO) | No | **1.95× – 23.92× faster** | `RAND` achieves higher accuracy |
| **OMP** | Greedy recovery | Yes | **2.65× – 308.25× faster** | Comparable (both top performers) |
| **BIHT** | 1-bit compressed sensing | Yes | **≥ 169× faster** | `RAND` achieves much higher accuracy |
| **NBIHT** | Normalized 1-bit CS | Yes | **5.48× avg** (`0.63×` worst-case at large `n, s`) | `RAND` achieves much higher accuracy |

> **Looking for a single-matrix LASSO solver?** Check out our companion working-set solver **[DWS (Dynamic Working Set)](https://github.com/zzmartin/dws)**, which outperforms Skglm, Celer, GPSR, Picasso, Blitz, and Fireworks when sparsity is below 8% of `n` and works with arbitrary single sensing matrices.

---

## Repository Contents

- [`alt_t.m`](./alt_t.m) — Vectorized, high-performance MATLAB implementation of Algorithm 3 (`RAND`) for synthetic binary signal experiments, returning recovered support, accuracy counts, and per-stage timings.

## Requirements

- **MATLAB R2020b or later** (required for `pagemtimes`; paper benchmarks used MATLAB R2023b).
- No external toolboxes are required.

---

## Usage

### Single Trial Example

```matlab
n       = 4000;                  % Signal dimension
s       = ceil(0.02 * n);        % Sparsity (e.g., 2% of n)
k       = ceil(2 * s * log(n));  % Measurements per sensing matrix
tr      = ceil(log(n));          % r0: matrices per half (2*tr total)
z_value = 1;                     % Value assigned to non-zero entries (binary signal)
t       = 2;                     % Threshold multiplier (2*sigma/sqrt(k))
sigma   = 0.1;                   % Noise standard deviation parameter (sigma_w)

[n_guess, n_correct, s_out, sigma_est, sol, z, ...
 random_time, b_norm_time, sigma_by_median, ...
 finding_yi_time, predict_with_yi_time, gpsr_lr_time] = ...
    alt_t(k, n, s, z_value, t, tr, sigma);

% Support prediction accuracy R = |supp(x) ∩ supp(z)| / |supp(x) ∪ supp(z)|
R = n_correct / (n_guess + s_out - n_correct);

% Total recovery runtime (excluding synthetic data generation)
recovery_time = b_norm_time + sigma_by_median + finding_yi_time + predict_with_yi_time;

fprintf('Accuracy R = %.4f | Recovery time = %.4f s\n', R, recovery_time);
```

### Paper Experiment Parameters (Section III-A)

| Parameter | Paper Setting | MATLAB Expression |
| :--- | :--- | :--- |
| Signal dimension `n` | `{2000, 4000, 8000}` | `nn = [2000 4000 8000]` |
| Sparsity ratio `s / n` | `{1%, 2%, 4%, 8%}` | `ss = [0.01 0.02 0.04 0.08]` |
| Sparsity `s` | `⌈(s/n) * n⌉` | `s = ceil(ss(j) * n)` |
| Measurements per matrix `k` | `⌈2s ln n⌉` | `k = ceil(2 * s * log(n))` |
| Matrices per half `r₀` (`tr`) | `⌈ln n⌉` (`2 * r₀` total) | `tr = ceil(log(n))` *(if your driver sets `trails = 2*ceil(log(n))`, pass `trails / 2`)* |
| Non-zero signal value | `1` (`z ∈ {0, 1}ⁿ`) | `z_value = 1` |
| Threshold multiplier | `2` | `t = 2` |
| Noise parameter `σ_w` | `0.1` (`w ~ N(0, σ_w² / k)`) | `sigma = 0.1` |
| Trials per `(n, s)` | `273` | `exp = 273` |

---

## Variable Reference (`alt_t.m`)

```matlab
function [n_guess, n_correct, s, sigma, sol, z, ...
          random_time, b_norm_time, sigma_by_median, ...
          finding_yi_time, predict_with_yi_time, gpsr_lr_time] = ...
    alt_t(k, n, s, z_value, t, tr, sigma)
```

### Input Arguments

| Variable | Paper Symbol | Description |
| :--- | :---: | :--- |
| `k` | `k` | Number of measurements (rows) in each sensing matrix `A⁽ʳ⁾ ∈ ℝ^(k×n)`. |
| `n` | `n` | Dimension of the unknown sparse signal `z ∈ ℝⁿ`. |
| `s` | `s` | Sparsity of `z`, i.e., `|supp(z)|`. |
| `z_value` | `zᵢ` for `i ∈ supp(z)` | Constant value assigned to the `s` non-zero entries of `z` (`1` for binary signals). |
| `t` | `2` | Multiplier for the classification threshold `t * σ / √k`. Set to `2` to match Algorithm 3. |
| `tr` | `r₀` | Number of random matrices **per half** (`ceil(log(n))`). The function internally doubles this (`two_ln_n = 2 * tr`) to generate `2 * r₀` matrices in total. |
| `sigma` | `σ_w` | Noise scale parameter (`0.1` in experiments). Noise is drawn via `(sigma_noise / sqrt(k)) * randn(...)`. **Note:** this variable name is reused as an output for the *estimated* `σ`. |

### Output Arguments

| Variable | Description |
| :--- | :--- |
| `n_guess` | Number of coordinates predicted to be in the support (`|supp(sol)|`). |
| `n_correct` | Number of true-positive support coordinates (`|supp(sol) ∩ supp(z)|`). |
| `s` | Ground-truth sparsity passed in (echoed back for convenience when computing `R`). |
| `sigma` | **Estimated** `σ = median({‖b⁽ʳ⁾‖₂ : r = 1..r₀})` from the first `r₀` measurements (overwrites the input noise parameter `sigma`). |
| `sol` | `n × 1` binary indicator vector of the recovered support (`1` at predicted support indices, `0` elsewhere). |
| `z` | `n × 1` ground-truth synthetic sparse signal generated inside the function. |
| `random_time` | Wall-clock time (s) to generate `A_first`, `b_first`, `A_second`, `b_second`, and permute `A_second` into `A2_blocks`. *(Synthetic data generation overhead, not part of recovery runtime.)* |
| `b_norm_time` | Wall-clock time (s) to compute the L2-norms `‖b⁽ʳ⁾‖₂` for the first `r₀` measurement vectors. |
| `sigma_by_median` | Wall-clock time (s) to compute `sigma = median(b_norms)`. |
| `finding_yi_time` | Wall-clock time (s) to compute `|(A⁽ʳ⁾)ᵀ b⁽ʳ⁾|` for the second `r₀` matrices using `pagemtimes`. |
| `predict_with_yi_time` | Wall-clock time (s) to compute the threshold `t * σ / √k`, count threshold exceedances per coordinate, and extract the support indices. |
| `gpsr_lr_time` | Legacy timing output for an optional commented-out `GPSR_BB` debiasing step; always returns `0`. |

### Key Internal Variables

| Variable | Description |
| :--- | :--- |
| `sigma_noise` | Copy of the input noise parameter `sigma` (`σ_w`) before `sigma` is overwritten by the median norm estimate. |
| `ln_n`, `two_ln_n` | Number of matrices per half (`tr`, i.e., `r₀`) and total number of matrices (`2 * tr`, i.e., `2 * r₀`). |
| `m1`, `m2` | Number of matrices in the first half (`ln_n`, for `σ` estimation) and second half (`two_ln_n - ln_n`, for `Aᵀb` voting). |
| `s_idx` | Randomly sampled ground-truth support indices (`randperm(n, s)`). |
| `A_first`, `b_first` | Vertically stacked sensing matrices (`(k * m1) × n`) and noisy measurements (`(k * m1) × 1`) for the first `r₀` trials. |
| `B_first`, `b_norms` | `b_first` reshaped to `k × m1` and its column-wise L2-norms (`‖b⁽ʳ⁾‖₂`). |
| `A_second`, `b_second` | Vertically stacked sensing matrices (`(k * m2) × n`) and noisy measurements (`(k * m2) × 1`) for the second `r₀` trials. |
| `A2_blocks`, `B2_blocks` | 3D tensor views of `A_second` (`n × k × m2`, transposed per page) and `b_second` (`k × 1 × m2`) for batched multiplication via `pagemtimes`. |
| `Atbs` | `n × m2` matrix where entry `(i, r)` stores `|vᵢ⁽ʳ⁾| = |((A⁽ʳ⁾)ᵀ b⁽ʳ⁾)ᵢ|`. |
| `sq_k_dsigma` | `√k / σ`; used to convert the input multiplier `t` into the threshold `t * σ / √k` (overwriting `t` in place). |
| `y_count` | `n × 1` vector of counts `cᵢ` of trials where `|vᵢ⁽ʳ⁾| > t * σ / √k`. |
| `list` | Indices of coordinates whose count exceeds `⌈0.5 * r₀⌉` (the predicted support set `S`). |
| `intersection_set` | Overlap between predicted support `list` and ground-truth support `s_idx`. |

---

## Disclaimer

This code is uploaded on a **best-effort** basis from a larger, multi-stage research project. While `alt_t.m` implements the core vectorized support-set recovery algorithm (Algorithm 3 / `RAND`) presented in the IEEE ISIT 2026 paper, other versions and benchmarking harnesses existed over the course of the project, so minor discrepancies, legacy variable names, commented-out code, or unoptimized details may be present.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{wong2026sparse,
  author    = {Wong, Man Ting and Cheng, Siu-Wing},
  title     = {Sparse Signal Recovery from Random Measurements},
  booktitle = {2026 IEEE International Symposium on Information Theory (ISIT)},
  year      = {2026},
  doi       = {10.1109/ISIT62367.2026.11653919},
  url       = {https://ieeexplore.ieee.org/document/11653919}
}
```
