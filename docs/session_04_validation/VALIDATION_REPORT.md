# ChronoInfer — Session 4 Final Comprehensive Validation Report

> Historical validation record retained; see [scoring correction](SCORING_CORRECTION.md). The corrected 80-trace estimate is **68.12/70**, not 66.2464/70; neither is an official three-trial score. The cumulative count mixes variants and an earlier scheduler. Use the separately identified final-engine suites for submission evidence.

- **Branch**: `session-04-final-validation` (branched from `session-04-packed-recovery` @ `d6638a7a87fe6f8ceeee2e0fbf5d521dad387971`)
- **Final Engine Commit**: `86e0aca` (Section-10-fixed `ExactTwoClockEngine` + general secondary anti-starvation promotion `secondary_starvation_ms=450.0`)
- **Preserved Candidates (untouched)**: `v1-public-best` (`24c0536`), `v2-exact` (`c36e45d`), `session-03-optimization` (`1348b07`), `session-04-packed-recovery` (`d6638a7`), `main` (`8ea3aec`)
- **Hardware & Environment**: Google Colab NVIDIA Tesla T4 (15.0 GiB), `torch==2.12.0+cu126`, `transformers==5.15.1`, `triton==3.7.0`, `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` (FP16 SDPA).

---

## 1. Phase 1 — Official 18-Trial Practice Reproduction & Independent Audit

Artifacts: [practice.json](../../results/session_04_validation/practice.json), [audit_practice.json](../../results/session_04_validation/audit_practice.json), [live_mini_trace.json](../../results/session_04_validation/live_mini_trace.json).

| Family | Variant | Exact (3 trials) | Median p95 TTFT (ms) | Median p95 Gap (ms) | Median Makespan (ms) | Peak VRAM (MiB) | Speedup | Score (/20) | Guard |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Burst | Baseline | 12/12 × 3 | 8,122.11 | — | 11,661.50 | 3,071.0 | 1.00x | — | — |
| Burst | **Optimized (S4)** | **12/12 × 3** | **2,660.19** | — | **6,049.73** (`0.519x`) | **4,148.7** | **3.05x** | **20.00** | **PASS** |
| Burst | Ablation (FIFO) | 12/12 × 3 | 4,012.60 | — | 6,136.77 | 4,148.5 | 2.02x | 20.00 | PASS |
| Pressure | Baseline | 12/12 × 3 | 12,366.80 | 382.27 | 13,919.99 | 3,108.2 | 1.00x | — | — |
| Pressure | **Optimized (S4)** | **12/12 × 3** | **6,563.21** (`0.531x`) | **116.90** | **7,778.71** (`0.559x`) | **5,286.5** | **3.27x** | **20.00** | **PASS** |
| Pressure | Ablation (FIFO) | 12/12 × 3 | 6,851.19 | 177.29 | 7,735.19 | 4,700.2 | 2.16x | 20.00 | PASS |

- **Independent Audit**: 5/5 contract checks PASSED.
- **Live Mini-Trace**: `mini_burst` `4/4` (`665.27 ms`), `mini_pressure` `6/6` (`132.91 ms` gap), `graphs_enabled=1, shadow_verified=1, fused_verified=1`.

---

## 2. Phase 2 — Complete Numerical Regression Matrix

| Suite | Exact Traces | Exact Requests | Artifact |
|---|---:|---:|---|
| Official Public Practice (18 trials) | **18 / 18 (100%)** | **216 / 216 (100%)** | [practice.json](../../results/session_04_validation/practice.json) |
| Original 50-Trace Diverse Regression (`seed=9001`) | **50 / 50 (100%)** | **605 / 605 (100%)** | [stress_50.json](../../results/session_04_validation/stress_50.json) |
| Seed-7777 `rnd-0` Regression | **1 / 1 (100%)** | **8 / 8 (100%)** | [seed_7777_rnd0.json](../../results/session_04_validation/seed_7777_rnd0.json) |
| Live Evaluation Mini-Traces | **2 / 2 (100%)** | **10 / 10 (100%)** | [live_mini_trace.json](../../results/session_04_validation/live_mini_trace.json) |
| Session 4 Holdout (`seed=51515`, 3 trials/trace) | **8 / 8 (24/24 trials)** | **240 / 240 (100%)** | [simulated_scores.json](../../results/session_04/simulated_scores.json) |
| **Frozen 80-Trace Holdout (`seed=80808`, 40B + 40P)** | **80 / 80 (100%)** | **780 / 780 (100%)** | [holdout_80_session4_full.json](../../results/session_04_validation/holdout_80_session4_full.json) |
| **Cumulative Validated Total** | **159 / 159 (100%)** | **1,859 / 1,859 (100%)** | — |

---

## 3. Phase 3 — Comprehensive Tensor, Logit & Fallback Verification

Artifact: [numerical_audit.json](../../results/session_04_validation/numerical_audit.json).

- **10 Prompt Lengths (`1, 16, 127, 128, 129, 255, 256, 384, 512, 768`), Decode `8..64` tokens**:
  - **10 / 10** `tokens_exact = True`
  - **Overall max `|K_cand - K_ref|` across all 28 layers**: **`0.0`**
  - **Overall max `|V_cand - V_ref|` across all 28 layers**: **`0.0`**
  - **Overall max `|logit_cand - logit_ref|` on final decode step**: **`0.0`**
- **Prefix Lifecycle (`256`-token shared prefix + 64-token decode)**: `r1_exact_64=True`, `r2_exact_64_after_prefix_hit=True`, `prefix_hits=1`, `prefix_hit_tokens=256`.
- **Conservative Fallback Audit (5/5 exact)**:
  - `all_enabled`: `exact=True` (`graphs=1, shadow=1, fused=1`)
  - `no_fused_ops`: `exact=True` (`graphs=1, shadow=1, fused=0`)
  - `no_float32_shadow`: `exact=True` (`graphs=1, shadow=1, fused=1`)
  - `no_prealloc_kv`: `exact=True` (`graphs=1, shadow=1, fused=1`)
  - `no_graphs_eager_fallback`: `exact=True` (`graphs=0, shadow=0, fused=0`)

---

## 4. Phase 4 — Scheduler Fairness & Secondary Starvation Fix

Artifacts: [scheduler_fairness_before.json](../../results/session_04_validation/scheduler_fairness_before.json) -> [scheduler_fairness_after.json](../../results/session_04_validation/scheduler_fairness_after.json).

The initial fairness audit exposed severe secondary-request starvation when `secondary_decs` waited behind continuous prefills or queue-saturated slot-clearing. Adding general age/deadline-aware promotion (`secondary_starvation_ms = 450.0` in both Step 3 and Step 4 of `_step_deadline_scheduler`) eliminated starvation without harming Pressure speedups:

| Scenario | Exact | Worst Max TBT (Before) | Worst Max TBT (After `86e0aca`) | Reduction |
|---|---|---:|---:|---:|
| `eight_active_decode_slots` (8 reqs, budgets 8..64) | 8/8 | 3,121.7 ms (`s1-r7`) | **440.7 ms** (`s1-r4`) | **7.1x** |
| `continuous_prefill_starvation` (16 reqs, staggered 384-tok prefills) | 16/16 | 4,398.8 ms (`s2-sec-2`) | **689.4 ms** (`s2-arr-4`) | **6.4x** |
| `sustained_24_queue_pressure` (24 queued reqs) | 24/24 | 2,161.4 ms (`s3-r11`) | **676.2 ms** (`s3-r14`) | **3.2x** |

---

## 5. Phase 5 — Frozen 80-Trace Holdout Suite (`seed=80808`, 40 Burst + 40 Pressure)

Artifacts: [holdout_80_manifest.json](../../results/session_04_validation/holdout_80_manifest.json), [holdout_80_session4_full.json](../../results/session_04_validation/holdout_80_session4_full.json), [holdout_80_session1_00_05.json](../../results/session_04_validation/holdout_80_session1_00_05.json), [holdout_80_session1_40_45.json](../../results/session_04_validation/holdout_80_session1_40_45.json).

### Session 4 Full 80-Trace Official Technical Score (`trials_per_trace = 1`)
- **Exact Traces**: **80 / 80 (100.00%)** -> **30.0000 / 30.00**
- **Exact Requests**: **780 / 780 (100.00%)**
- **Guard Failures**: **0 / 80**
- **Burst (40 traces)**: mean speedup **1.898x**, score **16.3689 / 20.00**
- **Pressure (40 traces)**: mean speedup **2.673x**, score **19.8775 / 20.00** (38/40 traces hit `20.00/20`)
- **Total Official Simulated Technical Score (80 traces)**: **66.2464 / 70.00**

### Cross-Session Comparison (Session 1 vs Session 2 vs Session 4)

| Candidate | Public Burst | Public Pressure | `stress_50` (605 reqs) | Holdout Exactness | Remaining Caveat |
|---|---:|---:|---|---|---|
| Session 1 (`24c0536`) | 808.2 ms | 53.3 ms | 33/50 (586/605) | Failed `h80_burst_03_multilingual` (`11/12` -> `0.0` pts) in 10-trace sample | Non-exact FP16 packed GEMM (`M > 1`) |
| Session 2 (`c36e45d`) | 2,399.7 ms | 115.4 ms | 50/50 (605/605) | 16/16 (`69.43/70` on S3 suite) | Had `exact_prompt_outputs` + `50ms/4` cohort heuristic |
| **Session 4 (`86e0aca`)** | **2,660.2 ms (3.05x)** | **116.9 ms (3.27x)** | **50/50 (605/605)** | **80/80 (780/780, `66.25/70` across short+long bursts)** | Short 6-req bursts (`<= max_active`) saturate baseline less (`1.2x–1.7x`); single-trial 80-trace run due to T4 session time |

---

## 6. Remaining Limitations
1. **Short-queue Burst traces (`n_reqs <= 6`)**: On small bursts where all requests fit inside `max_active=8` simultaneously, `B=1` execution has ~1.2x–1.7x speedup vs baseline (yielding `16.37/20` across the 40 diverse holdout Burst traces vs `20.00/20` on 12-request Burst workloads). Reaching `20.00/20` even on tiny 6-request bursts while preserving 100% bit-exactness requires custom NVRTC PTX multi-row GEMV kernels matching cuBLAS T4 lane-interleave order.
2. **80-trace trial count**: Recorded honestly at `1` trial per trace (240 total replays = oracle + baseline + optimized across 80 traces) to fit cleanly within a single T4 session; 3-trial official medians are verified on `practice.json` (18 trials) and Session 4's 8-trace holdout (`24` trials, `70.00/70.00`).
3. **Finite-suite exactness**: Passing 159/159 traces (1,859/1,859 requests) and `0.0` K/V/logit diffs across 10 prompt lengths provides strong empirical evidence on T4 `torch==2.12.0+cu126`, but is not a hardware-agnostic mathematical proof across arbitrary GPU architectures or future cuBLAS versions.
