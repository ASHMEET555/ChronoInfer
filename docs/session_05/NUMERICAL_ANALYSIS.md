# ChronoInfer Session 5 — Numerical Analysis & Kernel Verification

## 1. Custom NVRTC CUDA Multi-Row GEMV Equivalence (`results/session_05/kernel_validation/gemv_validation.json`)

Every Qwen2.5-1.5B FP16 projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `lm_head`) was validated across all batch sizes `B = 2..8` (**56 projection × batch cases**) against sequential `B × F.linear([1, 1, K])` using BOTH representative Qwen2.5-1.5B activations and adversarial high-cancellation FP16 inputs:

- **Bitwise exact cases**: **56 / 56 (100.00%)** (`torch.equal == True`, `max_abs_diff = 0.0`, `max_ulp_diff = 0`)

| Projection | Shape `(N × K)` | T4 Spec | `B=2` Speedup | `B=4` Speedup | `B=8` Ref (`us`) | `B=8` Exact GEMV (`us`) | `B=8` Speedup | Max ULP Diff |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `q_proj` | `1536 × 1536` | `L=16, S=3, seq` | 0.79x | 1.11x | 251.9 | 79.4 | **3.17x** | **0** |
| `k_proj` | `256 × 1536` | `L=32, S=1, half` | 0.53x | 1.30x | 358.9 | 238.4 | **1.51x** | **0** |
| `v_proj` | `256 × 1536` | `L=32, S=1, half` | 0.53x | 0.92x | 248.3 | 116.5 | **2.13x** | **0** |
| `o_proj` | `1536 × 1536` | `L=16, S=3, seq` | 0.72x | 0.87x | 262.0 | 117.4 | **2.23x** | **0** |
| `gate_proj` | `8960 × 1536` | `L=16, S=3, seq` | 2.01x | 3.14x | 1,127.9 | 299.3 | **3.77x** | **0** |
| `up_proj` | `8960 × 1536` | `L=16, S=3, seq` | 1.99x | 3.12x | 1,060.6 | 260.4 | **4.07x** | **0** |
| `down_proj` | `1536 × 8960` | `L=32, S=1, half` | 1.97x | 2.50x | 928.4 | 164.7 | **5.64x** | **0** |
| `lm_head` | `151936 × 1536` | `L=8, S=1, half` | 1.79x | 3.39x | 29,953.5 | 5,981.4 | **5.01x** | **0** |

## 2. Tail Prefill & `lm_head` Probe (`m = 1, 7, 16, 33, 64, 97, 127`)

- Direct layer loop on `RequestExactKV` with full `lm_head(h_norm)[0, -1, :]`: **`torch.equal == True`** for all `m >= 2` (and `m == 1` dispatches to `_decode_graphs[1]`).
- `logits_to_keep=1` (`lm_head` on last row alone) failed bitwise equality on every `m >= 2` (`eq_1 = False`), and last-16 rows failed at `m=33, 64` — proving why Session 5 retains full `lm_head` on non-128 tail chunks.

## 3. End-to-End Exactness Validation Summary

| Suite | Exact Traces | Exact Trials / Requests | Artifact |
|---|---:|---:|---|
| 56-case Kernel Equivalence (`B=2..8`) | — | **56 / 56 bitwise (`0` ULP)** | `results/session_05/kernel_validation/gemv_validation.json` |
| Official Public Practice (18 trials) | **18 / 18** | **216 / 216 reqs (100%)** | `results/session_05/final/practice.json` |
| Live Mini-Traces (`mini_burst` + `mini_pressure`) | **2 / 2** | **10 / 10 reqs (100%)** | `results/session_05/final/live_mini_trace.json` |
| Seed-7777 `rnd-0` Regression | **1 / 1** | **8 / 8 reqs (100%)** | `results/session_05/regression/seed_7777_rnd0.json` |
| Original 50-Trace Regression (`seed=9001`) | **50 / 50** | **605 / 605 reqs (100%)** | `results/session_05/regression/stress_50.json` |
| Scheduler Fairness Suite (8-slot / starvation / 24-queue) | **3 / 3** | **48 / 48 reqs (100%)** | `results/session_05/numerical_audit/scheduler_fairness.json` |
| **Fresh 80-Trace × 3-Trial Holdout (`seed=50505`)** | **80 / 80** | **240 / 240 trials (100%)** | `results/session_05/holdout/holdout_80_3trial_full.json` |
