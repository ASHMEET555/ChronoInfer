# Session 4 — Final Candidate Comparison & Selection

## 1. Cross-Session Comparison (Official 3-Trial Public Benchmark + Holdout 70-Point Score)

| Candidate | Git Ref | Burst p95 TTFT (ms) | Burst Speedup | Press p95 Gap (ms) | Press Speedup | Peak VRAM (MiB) | Exactness (Public / Stress / Holdout) | Simulated 70-pt Score |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Session 1 Packed Hybrid | `v1-public-best` (`24c0536`) | 808.20 | 10.26x | 53.29 | 7.02x | ~3,223 | Public 100% / Stress 33/50 (586/605) / Holdout 11/16 | 56.19 / 70.00 |
| Session 2 Exact Engine | `v2-exact` (`c36e45d`) | 2,399.67 | 3.45x | 115.44 | 3.08x | ~4,950 | Public 100% / Stress 50/50 (605/605) / Holdout 16/16 | 69.43 / 70.00 |
| Session 3B Exact Engine | `session-03-optimization` (`1348b07`) | 2,760.21 | 3.09x | 115.30 | 3.85x | 5,286.5 | Public 100% / Stress 50/50 (605/605) | — (3 bugs found) |
| **Session 4 Final (`ExactTwoClockEngine` S10-fixed)** | **`session-04-packed-recovery` (`18fcfb2`)** | **2,694.89** | **2.89x (20/20)** | **116.01** | **3.54x (20/20)** | **5,286.5** | **Public 100% (18/18) / Holdout 8/8 (24/24 trials)** | **70.00 / 70.00** |

---

## 2. Official 18-Trial Public Results (`results/session_04/practice.json`)

| Family | Variant | Exact (3 trials) | Median p95 TTFT (ms) | Median p95 Gap (ms) | Median Makespan (ms) | Peak VRAM (MiB) | Speedup | Points (/20) | Guard |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Burst | Baseline | 12/12 × 3 | 7,790.31 | — | 12,033.85 | 3,071.0 | 1.00x | — | — |
| Burst | **Optimized (S4)** | **12/12 × 3** | **2,694.89** | — | **6,034.48** (`0.501x`) | **4,148.7** | **2.89x** | **20.00** | **PASS** |
| Burst | Ablation (FIFO) | 12/12 × 3 | 3,983.25 | — | 6,067.50 | 4,148.5 | 1.96x | 19.56 | PASS |
| Pressure | Baseline | 12/12 × 3 | 12,773.57 | 410.14 | 14,218.57 | 3,108.2 | 1.00x | — | — |
| Pressure | **Optimized (S4)** | **12/12 × 3** | **6,315.22** (`0.494x`) | **116.01** | **7,489.82** (`0.527x`) | **5,286.5** | **3.54x** | **20.00** | **PASS** |
| Pressure | Ablation (FIFO) | 12/12 × 3 | 6,636.87 | 178.69 | 7,522.27 | 4,700.2 | 2.30x | 20.00 | PASS |

---

## 3. Fresh 8-Trace Holdout 3-Trial Simulated 70-Point Score (`results/session_04/simulated_scores.json`, `seed=51515`)

- **Exactness**: **8/8 traces (24/24 trials = 100%)** -> **30.00 / 30.00**
- **Holdout Burst (4 traces × 3 trials)**: `2.65x`, `2.19x`, `2.20x`, `2.23x` (all guards PASS) -> **20.00 / 20.00**
- **Holdout Pressure (4 traces × 3 trials)**: `3.63x`, `3.94x`, `2.91x`, `3.24x` (all guards PASS) -> **20.00 / 20.00**
- **Total Simulated Score**: **70.00 / 70.00**

---

## 4. Final Engineering Verdict

1. **Packed Hybrid Recovery Conclusion**: Every packed multi-request execution variant (`M0`, `M1`, `M2`, `M3`, `M5`, `M6`, `M8`) fails bit-exactness on T4 FP16 because cuBLAS GEMM reduction order changes whenever `M > 1`, introducing a `0.000977` 1-ULP diff already at Layer 1 that amplifies to `0.148438` by Layer 28 (`max_logit_diff = 0.027344 > 0.015625`). Isolating both prefill and decode without CUDA graphs (`M7`) preserves exactness but loses all speedup (`8,054.6 ms` Burst, `435.0 ms` Pressure).
2. **Selected Candidate**: The **Section-10-fixed `ExactTwoClockEngine`** on `session-04-packed-recovery` achieves **100% exactness**, **70.00 / 70.00 simulated score**, **2.89x Burst / 3.54x Pressure** (well above the 2.0x latency saturation threshold), `< 1 s` init, `4.1–5.3 GiB` VRAM, zero fixture-specific heuristics, and verified fixes for all three Session 3B bugs.
3. **Remaining Limitations**: Further reducing `B=1` latency toward ~1.4 s Burst / ~88 ms Pressure while remaining 100% bit-exact requires custom NVRTC PTX C++ multi-row GEMV kernels matching cuBLAS T4 lane-interleave order (documented in Session 3B Phase B), which is unnecessary for maximizing the 2x-saturated competition score.
