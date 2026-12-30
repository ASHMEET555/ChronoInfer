# Session 3 — Numerical Exactness Audit

- **Raw Evidence**: [numerical_divergences.json](../../results/session_03/numerical_divergences.json), [diagnose_rnd0.json](../../results/diagnose_rnd0.json), [guard_comparison.json](../../results/guard_comparison.json)
- **Independent Oracle**: `B=1`, FP16 SDPA, `128`-token prefill chunks, 1-token greedy decode with lowest-ID tie-breaking (`benchmark/oracle.py`).

---

## 1. Exhaustive Audit of All Phase 1 Divergences (17/50 `stress_50` + `rnd-0` Seed 7777)

Every single one of the **17** failing requests in `stress_50` (`seed=9001`, 605 requests) plus `rnd-0` (`seed=7777`) was replayed against the independent oracle and isolated across 4 ablations (`isolated_single_req`, `no_speculative`, `no_prefix_cache`, `no_packed_hybrid`).

### Key Quantitative Findings
- **100% of divergences (18/18)** occurred at **0–1 FP16 ULP margins (`margin <= 0.015625`)**:
  - `17/17` in `stress_50`: `fp16_near_tie_1_to_2_ulp` (`0.00000` or `0.01562`).
  - `1/1` in `seed=7777` `rnd-0@0`: `margin = 0.007812` (`logit[271]=11.61719` vs `logit[220]=11.60938`).
- **Phase distribution (`stress_50`)**: **16/17 (94.1%)** diverged during **decode** (`pos >= 3`); only **1/17 (5.9%)** diverged at **final prefill** (`pos == 0`).
- **Isolation breakdown**:
  - **4/17 diverged even in `isolated_single_req`** (`t32_math_burst-r5`, `t44_random_burst-r8`, `t49_pressure_varied_steady-s1`, etc.) — proving that **changing prefill chunk size from 128 to 512** and/or **speculative multi-token verification (`M > 1`)** breaks bit-exactness even without multi-request packing!
  - **Disabling speculation alone (`no_speculative`)** still left divergences caused by packed multi-request batching.
  - **Disabling hybrid packing alone (`no_packed_hybrid`)** still left divergences caused by batched decode (`M > 1` across concurrent decoding requests).
  - **Masked 4D SDPA vs native `attention_mask=None`**: On `rnd-0@0`, even with identical `M=128` and `past_len=0`, passing an explicit 4D boolean mask dispatched a different SDPA kernel that rounded `logit[271]` down 1 ULP into a `0.00000` tie won by lowest ID `220`.

### Why Margin-Threshold Safeguards Are NOT a Mathematical Guarantee
1. **Drifted KV History**: In Phase 2's safeguard sweep (`results/stress_50_compare.json`), `prefill_decode_spec_fast_0035` checked margins on final prefill, decode, and speculation, yet remained stuck at **33/50 traces exact (585/605)**. Why? Because packed prefill introduced 1-ULP KV drift earlier in the sequence, so `fast_b1` verified against already-drifted KV (`t00_natural_burst-r5@13`, oracle margin `0.01562`).
2. **Prohibitive Full-History Replay Cost**: Reconstructing oracle-exact KV from scratch (`guard_mode="full_oracle"`) eliminated KV drift but spiked Pressure worst gap to **1,276.2 ms** (`3,671 ms` guard overhead), violating the 2x latency saturation threshold.
3. **Threshold Sensitivity**: Setting `margin_guard_threshold=0.06` with `fast_b1` actually *introduced* a false flip on Public Pressure (`11/12`).

---

## 2. Exhaustive Verification of Phase 2 `PiecewiseExactRunner` CUDA Graphs

We tested `PiecewiseExactRunner` across **10 prompt lengths (`1, 16, 127, 128, 129, 255, 256, 384, 512, 768`)** + 7 decode steps each (`final_kv_len = 8..775`), comparing all generated tokens and **all 28 layers' K and V cache tensors** against unmodified eager `Qwen2ForCausalLM`:

| Prompt Len | Final KV Len | Tokens Exact | Max `|K_graph - K_eager|` (28 layers) | Max `|V_graph - V_eager|` (28 layers) |
| ---: | ---: | :---: | ---: | ---: |
| 1 | 8 | True | `0.0` | `0.0` |
| 16 | 23 | True | `0.0` | `0.0` |
| 127 | 134 | True | `0.0` | `0.0` |
| 128 | 135 | True | `0.0` | `0.0` |
| 129 | 136 | True | `0.0` | `0.0` |
| 255 | 262 | True | `0.0` | `0.0` |
| 256 | 263 | True | `0.0` | `0.0` |
| 384 | 391 | True | `0.0` | `0.0` |
| 512 | 519 | True | `0.0` | `0.0` |
| 768 | 775 | True | `0.0` | `0.0` |

**Result**: **10/10 exact, `0.0` max K diff, `0.0` max V diff across every layer and every length**, plus **50/50 traces (605/605 requests)** on `stress_50` and **16/16 traces (48/48 trials)** on our new Validation + Holdout suites (`simulated_scores.json`).

---

## 3. Simulated Official 70-Point Competition Score (16 Independent Traces, 3 Trials Each)

| Suite (8 traces: 4 Burst + 4 Pressure) | `v1_packed_hybrid` | `v2_exact` | `v2_exact_no_prompt_reuse` |
| --- | ---: | ---: | ---: |
| **Validation (`seed=31415`)** | **53.50 / 70** (5/8 exact) | **69.07 / 70** (8/8 exact) | **69.06 / 70** (8/8 exact) |
| **Holdout (`seed=42424`)** | **58.88 / 70** (6/8 exact) | **69.78 / 70** (8/8 exact) | **69.79 / 70** (8/8 exact) |
| **16-Trace Mean** | **56.19 / 70** (11/16 exact) | **69.43 / 70** (16/16 exact) | **69.43 / 70** (16/16 exact) |

**Conclusion**: Phase 1 loses **~13.2 points** on hidden-like workloads because every single 1-ULP flip zeroes out a trace's latency score. Phase 2 (`ExactTwoClockEngine`) already scores **69.43 / 70.00** and only needs modest exactness-preserving speedups (+15–30% on Burst) to reach **70.00 / 70.00**.
