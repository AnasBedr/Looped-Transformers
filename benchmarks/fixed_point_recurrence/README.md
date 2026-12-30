# Fixed-Point Convergence & Depth-Recurrence Micro-Benchmark

A self-contained, deterministic PyTorch micro-benchmark operationalizing the **Group I Reporting Protocol (Section 10.4)**, the **Seven-Tuple Prelude–Core–Coda Formalism (Definition 2.1, Section 2.1)**, the **Four Evaluation Settings (Section 2.2.2)**, and the **Dynamical Stability & Fixed-Point Diagnostics (Section 3.5)** of *A Survey of Looped Transformers* ([HAL `hal-05922742`](https://hal.science/hal-05922742)).

## Motivation

Controlled comparisons between looped and unrolled Transformers frequently conflict because studies vary parameter budgets, FLOP budgets, state-interface operators $\Phi$, and halting depths simultaneously. This benchmark isolates those axes on three classic Group I algorithmic state-tracking tasks that span the abelian vs. non-abelian expressivity hierarchy (Section 3.1, Theorem 3.1):

| Task | Algebraic Structure | Vocab / Classes | Prefix Target $y_t$ |
|---|---|:---:|---|
| `parity_z2` | Abelian group $\mathbb{Z}_2$ | 2 / 2 | $\left(\sum_{i=0}^{t} x_i\right) \bmod 2$ |
| `modsum_z5` | Abelian group $\mathbb{Z}_5$ | 5 / 5 | $\left(\sum_{i=0}^{t} x_i\right) \bmod 5$ |
| `group_s3` | Non-abelian symmetric group $S_3$ | 6 / 6 | $x_0 \circ x_1 \circ \dots \circ x_t$ via exact $6\times 6$ Cayley table |

All five model variants share an identical Prelude–Core–Coda backbone ($L_{\text{pre}}=1$, $L_{\text{coda}}=1$, pre-RMSNorm causal attention with RoPE, GELU FFN, $d_{\text{model}}=128$, $n_{\text{heads}}=4$, $d_{\text{ff}}=256$, trained on $S_{\text{train}}=16$ with $R_{\text{train}}=4$ for looped variants and evaluated at $S \in \{16, 32, 48\}$ and $R_{\text{test}} \in \{1, 2, 4, 8, 16\}$):

1. **`unrolled_iso_param`** — Non-looped baseline ($L_{\text{core}}=1, L_{\text{eff}}=3$) matching $N_{\text{unique}}$ of the looped cores (Iso-Parameter control).
2. **`unrolled_iso_flop`** — Non-looped baseline ($L_{\text{core}}=4$ distinct blocks, $L_{\text{eff}}=6$) matching $L_{\text{eff}}$ and forward FLOPs of the looped models at $R_{\text{train}}=4$ (Iso-FLOP control).
3. **`looped_pure_carry`** — Weight-tied core ($L_{\text{core}}=1$) with pure state carry $\Phi_{\text{id}}(H, X) = H$: $H^{(r)} = F_\theta(H^{(r-1)})$.
4. **`looped_input_inject`** — Weight-tied core with additive input recall $\Phi_{\text{add}}(H, X) = H + X$ (Eq. 7): $H^{(r)} = F_\theta(H^{(r-1)} + X_{\text{pre}})$.
5. **`looped_rlt_damped`** — Weight-tied core with input recall and rectified convex damping (Eq. 35):
   $$H^{(r)} = (1 - \eta) H^{(r-1)} + \eta \cdot \operatorname{RMSNorm}\!\big(F_\theta(H^{(r-1)} + X_{\text{pre}})\big), \quad \eta = \sigma(\alpha) \in (0, 1).$$

Looped variants share an identical progressive supervision objective with linearly increasing step weights $w_r = r / \sum_{k=1}^{R_{\text{train}}} k$ over $r = 1, \dots, R_{\text{train}}$, and all variants are evaluated on identical deterministic held-out batches per `(task, seed, S)`.

---

## Quickstart

Run the unit test suite (verifies $S_3$ group axioms, prefix targets, exact Iso-Parameter / Iso-FLOP accounting, JVP/VJP Jacobian spectral norm accuracy on a known linear map, all five model variants, and `scripts/build_portal.py --check`):

```bash
PYTHONPATH=. pytest -v -s benchmarks/fixed_point_recurrence/tests/test_benchmark.py
```

Reproduce the full 3-seed benchmark (45 runs across 3 tasks × 5 variants × 3 seeds):

```bash
PYTHONPATH=. python3 benchmarks/fixed_point_recurrence/run_benchmark.py \
  --seeds 0 1 2 \
  --train-steps 1200 \
  --device auto \
  --output benchmarks/fixed_point_recurrence/results/benchmark_results.json
```

Quick CPU smoke run (~30 seconds):

```bash
PYTHONPATH=. python3 benchmarks/fixed_point_recurrence/run_benchmark.py \
  --tasks parity_z2 \
  --seeds 0 \
  --train-steps 100 \
  --eval-samples 128 \
  --device cpu \
  --output /tmp/fixed_point_smoke.json
```

---

## Section 10.4 Twelve-Point Reporting Protocol (Group I Compliance)

| Protocol Item | Implementation in This Benchmark |
|---|---|
| **1. Unique & Effective Params** | Exact $N_{\text{unique}}$, $N_{\text{core}}$, and $N_{\text{eff}}(R_{\text{train}})$ reported in `results/benchmark_results.json` (Proposition 2.1). |
| **2. Effective Depth & Schedule** | Fixed $L_{\text{pre}}=1$, $L_{\text{core}}\in\{1,4\}$, $L_{\text{coda}}=1$; trained at $R_{\text{train}}=4$, tested at $R_{\text{test}}\in\{1,2,4,8,16\}$. |
| **3. State Interface $\Phi$** | Controlled ablation across pure carry ($\Phi_{\text{id}}$), additive input recall ($\Phi_{\text{add}}$, Eq. 7), and rectified convex damping (Eq. 35). |
| **4. Fair-Comparison Controls** | Both Iso-Parameter (`unrolled_iso_param`) and Iso-FLOP (`unrolled_iso_flop` at $R=4$) baselines trained under identical optimizer/schedule. |
| **5. Depth–Performance Curves** | Token accuracy and final-position accuracy recorded across $R \in \{1, 2, 4, 8, 16\}$ and $S \in \{16, 32, 48\}$. |
| **6. Overthinking Drop ($\Delta_{\text{OT}}$)** | Reported as $\max_{r \in \mathcal{R}} \operatorname{Acc}(r) - \operatorname{Acc}(R_{\max})$ for both token-level and final-position accuracy. |
| **7. Dynamical Telemetry** | Absolute residual $\|H^{(r)} - H^{(r-1)}\|_2$, relative residual $\|H^{(r)} - H^{(r-1)}\|_2 / \|H^{(r)}\|_2$, RMS hidden norm, step cosine similarity, and local Jacobian spectral norm proxy $\|J_T(H^{(r-1)})\|_2$ via $O(1)$-memory directional-JVP / exact-VJP power iteration. |
| **11. Reproducibility** | PyTorch `2.16.0+cu132`, `NVIDIA GeForce RTX 4090`, deterministic seeds `{0, 1, 2}`, total wall time `714.43 s`, full JSON artifact saved in `results/benchmark_results.json`. |

---

## Parameter & Analytic FLOP Accounting (Propositions 2.1–2.2)

Exact parameter counts and analytic forward FLOPs per sequence (`parity_z2`; `modsum_z5` adds `+768` embedding/head params and `group_s3` adds `+1,024`):

| Variant | $L_{\text{core}}$ | $L_{\text{eff}}(R{=}4)$ | $N_{\text{unique}}$ | $N_{\text{eff}}(R{=}4)$ | FLOPs / seq ($S{=}16, R{=}4$) | FLOPs / seq ($S{=}32, R{=}4$) | FLOPs / seq ($S{=}32, R{=}16$) |
|---|:---:|:---:|---:|---:|---:|---:|---:|
| `unrolled_iso_param` | 1 | 3 | 394,624 | 394,624 | 12.98M | 26.76M | — |
| `unrolled_iso_flop` | 4 | 6 | 788,608 | 788,608 | 25.96M | 53.49M | — |
| `looped_pure_carry` | 1 | 6 | 394,624 | 788,608 | 25.96M | 53.49M | 160.45M |
| `looped_input_inject` | 1 | 6 | 394,624 | 788,608 | 25.96M | 53.49M | 160.45M |
| `looped_rlt_damped` | 1 | 6 | 394,753 | 788,737 | 25.96M | 53.49M | 160.45M |

`looped_rlt_damped` adds only $d_{\text{model}} + 1 = 129$ parameters (`RMSNorm` weight + scalar damping logit $\alpha$). Its learned damping rate $\eta = \sigma(\alpha)$ converges tightly across seeds: `0.5369 ± 0.0045` on `parity_z2`, `0.5930 ± 0.0162` on `modsum_z5`, and `0.6428 ± 0.0070` on `group_s3`.

---

## Empirical Results (3-Seed Mean ± Std, RTX 4090)

### 1. In-Distribution Accuracy ($S=16$), Overthinking Drop ($\Delta_{\text{OT}}$), and Length Extrapolation ($S=32, 48$)

All entries report **mean ± std** across seeds `{0, 1, 2}` on 512 held-out sequences per seed. For looped variants, $R=4$ is the training depth and $R=8, 16$ test 2×–4× test-time depth extrapolation.

#### Task A: `parity_z2` ($\mathbb{Z}_2$ Prefix Parity)

| Variant | $S{=}16$ Final Acc ($R{=}4$ / Unrolled) | $S{=}16$ Final Acc ($R{=}16$) | $S{=}16$ $\Delta_{\text{OT}}$ (Final) | $S{=}32$ Tok Acc ($R{=}4$ → $R{=}8$ → $R{=}16$) | $S{=}48$ Tok Acc ($R{=}4$ → $R{=}16$) |
|---|---:|---:|---:|---:|---:|
| `unrolled_iso_param` | 0.9408 ± 0.0305 | — | 0.0000 | 0.7588 ± 0.0055 | 0.6702 ± 0.0031 |
| `unrolled_iso_flop` | 0.9928 ± 0.0030 | — | 0.0000 | 0.8020 ± 0.0200 | 0.6956 ± 0.0087 |
| `looped_pure_carry` | 0.9915 ± 0.0063 | 0.8275 ± 0.2357 | +0.1667 ± 0.2384 | 0.7983 → 0.7865 → 0.7150 | 0.6948 → 0.6372 |
| `looped_input_inject` | **0.9974 ± 0.0023** | **0.9753 ± 0.0311** | **+0.0221 ± 0.0334** | **0.8258 → 0.8530 → 0.8497** | **0.7133 → 0.7319** |
| `looped_rlt_damped` | 0.9792 ± 0.0158 | 0.9447 ± 0.0452 | +0.0345 ± 0.0304 | 0.7885 → 0.8044 → 0.8119 | 0.6905 → 0.7091 |

#### Task B: `modsum_z5` ($\mathbb{Z}_5$ Modular Prefix Sum)

| Variant | $S{=}16$ Final Acc ($R{=}4$ / Unrolled) | $S{=}16$ Final Acc ($R{=}16$) | $S{=}16$ $\Delta_{\text{OT}}$ (Final) | $S{=}16$ $\Delta_{\text{OT}}$ (Token) | $S{=}32$ Tok Acc ($R{=}4$ → $R{=}16$) |
|---|---:|---:|---:|---:|---:|
| `unrolled_iso_param` | 0.9525 ± 0.0069 | — | 0.0000 | 0.0000 | 0.6793 ± 0.0067 |
| `unrolled_iso_flop` | **0.9831 ± 0.0090** | — | 0.0000 | 0.0000 | **0.7224 ± 0.0076** |
| `looped_pure_carry` | 0.9642 ± 0.0124 | 0.5592 ± 0.0679 | +0.4049 ± 0.0651 | +0.2845 ± 0.0090 | 0.6997 → 0.5176 |
| `looped_input_inject` | 0.9525 ± 0.0074 | 0.6341 ± 0.0244 | +0.3184 ± 0.0263 | +0.2233 ± 0.0590 | 0.6767 → 0.5238 |
| `looped_rlt_damped` | 0.9590 ± 0.0122 | **0.9212 ± 0.0149** | **+0.0378 ± 0.0271** | **+0.0197 ± 0.0161** | 0.6889 → **0.6746** |

#### Task C: `group_s3` (Non-Abelian $S_3$ Prefix Composition; chance = `0.1667`)

| Variant | $S{=}16$ Token Acc ($R{=}4$ / Unrolled) | $S{=}16$ Final Acc ($R{=}4$ / Unrolled) | $S{=}16$ Best Final Acc | $S{=}16$ Final Acc ($R{=}16$) | $S{=}16$ $\Delta_{\text{OT}}$ (Token) |
|---|---:|---:|---:|---:|---:|
| `unrolled_iso_param` | 0.4777 ± 0.0108 | 0.1882 ± 0.0294 | 0.1882 ± 0.0294 | — | 0.0000 |
| `unrolled_iso_flop` | **0.6530 ± 0.0271** | 0.3053 ± 0.0190 | 0.3053 ± 0.0190 | — | 0.0000 |
| `looped_pure_carry` | 0.6487 ± 0.0322 | **0.3255 ± 0.0098** | **0.3353 ± 0.0192** | **0.2624 ± 0.0911** | +0.1853 ± 0.0165 |
| `looped_input_inject` | 0.5685 ± 0.0575 | 0.2845 ± 0.0098 | 0.3001 ± 0.0228 | 0.2467 ± 0.0350 | +0.0831 ± 0.0125 |
| `looped_rlt_damped` | 0.5133 ± 0.0091 | 0.2871 ± 0.0155 | 0.2982 ± 0.0049 | 0.2214 ± 0.0637 | **+0.0671 ± 0.0497** |

---

### 2. Fixed-Point Dynamical Telemetry & The "Scale-Drift Mirage" ($S=16$)

Below we compare the trajectory telemetry across depths $R \in \{1, 4, 8, 16\}$ at $S=16$ for all three looped interfaces:

| Task / Variant | $R$ | Abs. Residual $\|H^{(r)}{-}H^{(r-1)}\|_2$ | Rel. Residual $\frac{\|\Delta H\|}{\|H^{(r)}\|}$ | RMS Hidden Norm | Step Cosine Sim. | Local $\|J_T(H)\|_2$ |
|---|:---:|---:|---:|---:|---:|---:|
| **`parity_z2` · `looped_pure_carry`** | 1 | 12.285 | 0.7573 | 1.642 | 0.6589 | 8.743 |
| | 4 | 11.433 | 0.2708 | 4.036 | 0.9792 | 3.753 |
| | 16 | **9.337** | *0.0617* | **13.987** (8.5×) | *0.9996* | 1.206 |
| **`parity_z2` · `looped_input_inject`** | 1 | 19.765 | 0.7706 | 2.469 | 0.6529 | 17.871 |
| | 4 | 25.954 | 0.2911 | 8.553 | 0.9829 | 7.316 |
| | 16 | **22.895** | *0.0614* | **34.074** (13.8×) | *0.9999* | 1.604 |
| **`parity_z2` · `looped_rlt_damped`** | 1 | 5.012 | 0.4694 | 1.020 | 0.8906 | 3.765 |
| | 4 | 1.444 | 0.1326 | 0.983 | 0.9875 | 4.651 |
| | 16 | **0.050** (101× ↓) | **0.0051** | **1.009** (stable) | 0.9989 | 12.009 |
| **`modsum_z5` · `looped_pure_carry`** | 1 | 9.560 | 0.7731 | 1.124 | 0.6669 | 9.314 |
| | 16 | **3.706** | *0.0662* | **5.313** (4.7×) | *0.9993* | 1.114 |
| **`modsum_z5` · `looped_input_inject`** | 1 | 12.524 | 0.7625 | 1.489 | 0.6374 | 12.610 |
| | 16 | **7.278** | *0.0593* | **11.126** (7.5×) | *0.9999* | 1.059 |
| **`modsum_z5` · `looped_rlt_damped`** | 1 | 3.777 | 0.3498 | 0.967 | 0.9411 | 3.123 |
| | 16 | **0.0078** (484× ↓) | **0.0007** | **0.984** (stable) | 1.0000 | 3.610 |
| **`group_s3` · `looped_pure_carry`** | 1 | 7.680 | 0.7061 | 0.991 | 0.7239 | 9.579 |
| | 16 | **4.209** | *0.0748* | **5.631** (5.7×) | *0.9988* | 1.641 |
| **`group_s3` · `looped_input_inject`** | 1 | 12.154 | 0.7283 | 1.520 | 0.7097 | 11.676 |
| | 16 | **8.920** | *0.0630* | **13.030** (8.6×) | *0.9997* | 1.988 |
| **`group_s3` · `looped_rlt_damped`** | 1 | 4.881 | 0.5102 | 0.880 | 0.8413 | 4.616 |
| | 16 | **0.180** (27× ↓) | **0.0161** | **0.994** (stable) | 0.9991 | 8.168 |

---

## Key Analytical Takeaways (Connecting to Survey Sections 2–3 & 10)

1. **The Scale-Drift Mirage in Relative Residuals (Section 3.5 / Open Challenge C2):**
   Both `looped_pure_carry` and `looped_input_inject` display monotonically decaying relative residuals ($\approx 0.76 \to 0.06$), step cosine similarity approaching `0.9999`, and declining local $\|J_T(H)\|_2 \to 1.06\text{--}1.99$. Inspecting only relative residuals or cosine similarity would falsely diagnose fixed-point convergence. The full telemetry reveals the mechanism: because Pre-RMSNorm residual blocks are scale-invariant at their input, repeated residual additions drift linearly along an attractor ray ($\text{RMS norm } 2.47 \to 34.07$ on `parity_z2`, a **13.8× norm inflation**), keeping absolute step norms huge (`9.3`–`22.9`) while shrinking the relative ratio purely as $O(1/r)$ and driving the pre-norm Jacobian toward the residual identity $I$.
2. **Rectified Convex Damping (`looped_rlt_damped`) Eliminates Scale Drift and Suppresses Overthinking:**
   Bounding the proposal with `RMSNorm` inside a learned convex update $(1-\eta)H^{(r-1)} + \eta \operatorname{RMSNorm}(F_\theta(H^{(r-1)} + X_{\text{pre}}))$ holds the hidden state on a unit-norm shell (`0.98`–`1.01`) while collapsing **both** absolute and relative residuals geometrically—by **101×** on `parity_z2`, **484×** on `modsum_z5` (`abs_residual = 0.0078`), and **27×** on `group_s3`. On `modsum_z5` ($S=16$), this reduces the 4×-depth overthinking drop from `+0.4049` (`pure_carry`) and `+0.3184` (`input_inject`) down to **`+0.0378`** (more than an **8×–10× reduction**), confirming the survey's *iteration depth vs. stability* trade-off. Notably, even while the trajectory contracts geometrically to a genuine fixed point, the ambient worst-case singular value $\|J_T(H)\|_2$ remains $> 1$ (`3.6`–`12.0`), empirically underscoring the distinction between worst-case non-normal operator norms and on-manifold local contraction ($\rho(J_T) < 1$).
3. **Test-Time Depth Extrapolation Yields Real OOD Length Gains When Anchored by Input Recall:**
   On `parity_z2` at $S=32$ ($2\times S_{\text{train}}$) and $S=48$ ($3\times S_{\text{train}}$), `looped_input_inject` improves token accuracy monotonically with extra test-time iterations: from `0.7508` ($R{=}1$) $\to$ `0.8258` ($R{=}4$) $\to$ **`0.8530`** ($R{=}8$) at $S=32$, outperforming `unrolled_iso_flop` (`0.8020`) by **+5.1 percentage points** and `unrolled_iso_param` (`0.7588`) by **+9.4 points** using half the unique parameters of the Iso-FLOP baseline. `looped_rlt_damped` exhibits the same monotonic OOD improvement (`0.7518` $\to$ `0.8119` at $S=32$; `0.6682` $\to$ `0.7091` at $S=48$) without norm drift, whereas unanchored `looped_pure_carry` degrades sharply past $R=4$ (`0.7983` $\to$ `0.7150`).
4. **Non-Abelian Expressivity Boundary on $S_3$ (Theorem 3.1):**
   On `group_s3` ($S=16$), the shallow `unrolled_iso_param` model ($L_{\text{eff}}=3$) stalls near random chance on the final position (`0.1882` vs. `0.1667` chance). Looping a single shared core to $L_{\text{eff}}=6$ lifts final-position accuracy to `0.3255 ± 0.0098` (`looped_pure_carry`, matching/slightly exceeding `unrolled_iso_flop` at `0.3053 ± 0.0190` with half the unique parameters), while damped recurrence trades slightly lower peak capacity (`0.5133` vs. `0.6487` token accuracy) for markedly lower token overthinking drop (`+0.0671` vs. `+0.1853`).

---

## File Layout

```text
benchmarks/fixed_point_recurrence/
├── __init__.py
├── README.md                      # This report and protocol table
├── tasks.py                       # Deterministic Z_2, Z_5, and S_3 group state-tracking generators
├── models.py                      # Unified 7-tuple Prelude-Core-Coda variants + FLOP & Jacobian telemetry
├── run_benchmark.py               # Reproducible multi-seed CLI benchmark runner
├── results/
│   └── benchmark_results.json     # Full 3-seed RTX 4090 telemetry (45 runs + aggregated summaries)
└── tests/
    └── test_benchmark.py          # 12 unit tests covering algebra, controls, Jacobian probe & catalog check
```

## Citation

If you use this benchmark or survey in your research, please cite:

```bibtex
@misc{su2026looped,
  title        = {A Survey of Looped Transformers},
  author       = {Su, Haoyang},
  year         = {2026},
  howpublished = {HAL preprint hal-05922742},
  doi          = {10.6084/m9.figshare.35397742},
  url          = {https://hal.science/hal-05922742}
}
```
