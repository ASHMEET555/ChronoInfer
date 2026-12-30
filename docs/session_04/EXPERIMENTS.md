# Session 4 — Controlled Optimization Matrix & Experiments (`session-04-packed-recovery`)

- **Hardware & Environment**: Google Colab NVIDIA Tesla T4 (15.0 GiB), `torch==2.12.0+cu126`, `transformers==5.15.1`, `triton==3.7.0`, `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` (FP16 SDPA).
- **Raw Artifacts**:
  - [experiment_matrix.csv](../../results/session_04/experiment_matrix.csv)
  - [numerical_divergences.json](../../results/session_04/numerical_divergences.json)
  - [stress_results.json](../../results/session_04/stress_results.json)
  - [practice.json](../../results/session_04/practice.json)
  - [simulated_scores.json](../../results/session_04/simulated_scores.json)
  - [run_log.jsonl](../../results/session_04/run_log.jsonl)

---

## 1. 11-Configuration Controlled Optimization Matrix (Stage 1 + Stage 2)

| Config | Engine | Stage 1 (Prose 10-req) | Public Burst Exact | Burst p95 TTFT (ms) | Burst Fwds | Public Press Exact | Press p95 Gap (ms) | Press Fwds | Peak VRAM (MiB) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `M0_s1_original_packed` | Packed | **9/10 FAIL** | 12/12 | 756.3 | 34 | 12/12 | 54.0 | 44 | 3,223.0 | Rejected (diverges) |
| `M1_no_speculative` | Packed | 10/10 | 12/12 | 1,056.6 | 52 | 12/12 | 59.5 | 59 | 3,270.3 | **Failed Stage 3 (7/10 traces, 97/100 reqs)** |
| `M2_oracle_128_chunks` | Packed | 10/10 | 12/12 | 1,093.6 | 44 | **11/12 FAIL** | 63.0 | 54 | 3,237.5 | Rejected (Public Pressure fail) |
| `M3_isolated_prefill_packed_decode` | Packed | **9/10 FAIL** | 12/12 | 2,203.4 | 73 | 12/12 | 126.9 | 101 | 3,237.3 | Rejected (packed decode diverges) |
| `M4_packed_prefill_exact_decode` | Packed | 10/10 | 12/12 | 7,673.5 | 296 | 12/12 | 478.1 | 349 | 3,359.5 | Rejected (slower than baseline) |
| `M5_no_prefix_cache` | Packed | **9/10 FAIL** | 12/12 | 971.8 | 35 | 12/12 | 62.6 | 46 | 3,211.2 | Rejected (diverges) |
| `M6_native_causal_mask` | Packed | **9/10 FAIL** | 12/12 | 834.2 | 34 | 12/12 | 56.1 | 44 | 3,223.0 | Rejected (multi-req packing diverges) |
| `M7_persistent_arena_ref_shaped` | Packed | 10/10 | 12/12 | 8,054.6 | 303 | 12/12 | 435.0 | 360 | 3,245.3 | Exact, but eager `B=1` too slow |
| `M8_exact_spec_verify` | Packed | **9/10 FAIL** | 12/12 | 7,956.9 | 34 | 12/12 | 833.3 | 44 | 3,255.4 | Rejected (slow + packed decode diverges) |
| **`M9_exact_fallback_s3b_fixed`** | **Exact** | **10/10 PASS** | **12/12** | **2,599.7** | **302** | **12/12** | **128.1** | **360** | **5,306.0** | **Promoted (`fused=1, shadow=1`)** |
| `M10_exact_fallback_no_fused` | Exact | **10/10 PASS** | 12/12 | 2,695.7 | 302 | 12/12 | 108.9 | 360 | 5,306.8 | Verified (`fused=0, shadow=1`) |

---

## 2. Stage 3 Stress Disqualification of `M1_no_speculative` (`results/session_04/stress_results.json`)

`M1_no_speculative` was the only packed hybrid variant that passed both Stage 1 and Stage 2. When tested on 10 independent random-token burst traces (`seed=7777`, 100 requests total), it failed on **3/10 traces** (**7/10 traces exact, 97/100 requests**), proving that multi-request packed FP16 GEMM (`M > 1`) is fundamentally non-exact even with speculative decoding completely disabled.

---

## 3. Section 10 Verification on T4

- `ExactConfig(use_fused_ops=True)` -> `graphs_enabled=1, shadow_verified=1, fused_verified=1` (FP32 shadow genuinely verified via `force_shadow=True`).
- `ExactConfig(use_fused_ops=False)` -> `graphs_enabled=1, shadow_verified=1, fused_verified=0` (`use_fused_ops` flag now genuinely toggles Triton kernels).
- Live-gap + EWMA headroom scheduler throttles prefill chunks cleanly without 8-stream round-robin, improving Burst TTFT from `2,760.2 ms` (Session 3B) to `2,694.9 ms` (3-trial median).
