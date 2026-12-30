# ChronoInfer — Session 3B Optimization Summary

- **Branch**: `session-03-optimization`
- **Base Audit Commit**: `74a13ebe6de16ceb2f72c414fd2ac0d3adb92270`
- **Engine Implementation Commits**: `c3282b2`, `1de1389`, `d1201a9`
- **Preserved Fallback Candidates**:
  - `v1-public-best` (`24c0536b5a06575836cf2391b4630849a70228fd`) — untouched
  - `v2-exact` (`c36e45d637201e2b5b7bb074437fc547c5af50e7`) — untouched
- **Hardware & Environment**: Google Colab NVIDIA Tesla T4 (15.0 GiB), `torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` (FP16 SDPA).

---

## 1. Phase A — Implemented Exactness-Preserving Optimizations

All changes live in `src/chronoinfer/exact_engine.py`, `src/chronoinfer/exact_kv.py`, `src/chronoinfer/exact_fused.py`, and `submission.py`, gated behind independent `ExactConfig` feature flags:

| Flag | Default | Mechanism | T4 Verification |
|---|---|---|---|
| `use_prompt_output_cache` | `False` | Removed identical-prompt generated-output caching (`exact_prompt_outputs`) for strict competition contract hygiene. | 100% exact |
| `use_deadline_scheduler` | `True` | Replaced hardcoded `50 ms / max 4` protected-cohort heuristic with general admission-age ordering (`admit_ms`), `primary_cap = max(1, max_active // 2)`, bounded slot-clearing boost, and dynamic prefill chunking (`2` chunks when `<=2` primary decoders, else `1`). | 100% exact; removes all fixture-specific constants |
| `use_prealloc_kv` | `True` | `RequestExactKV` preallocated per-request FP16 KV buffer (`[L, 2, 1, H_kv, cap, D]`) eliminating per-step `torch.cat` / `clone` allocations. | 100% exact |
| `use_float32_shadow` | `True` | Incremental FP32 decode attention shadow (`attend_decode_f32`) matching T4 FP16 math SDPA (`0.0` bit-exact startup check). | `shadow_verified=1` (`0.0` diff) |
| `use_fused_ops` | `True` | Bit-exact Triton fused elementwise ops (`fused_silu_mul`, `fused_rms_norm` with `enable_fp_fusion=False` and `libdevice.exp`), verified at startup (`verify_fused_bit_exact`). | `fused_verified=1` (`0.0` diff) |
| `use_graphs` | `True` | Piecewise CUDA graphs for 128-token prefill chunks and 1-token decode. | `graphs_enabled=1` |
| `use_tail_graphs` | `False` | Lazy tail-chunk CUDA graphs tested and **disabled by default**: lazy capture inside timed replay added ~110 ms per unique tail length, regressing `val_b3` (`2325.5 -> 2433.4 ms`). | Regressed -> disabled |

### Phase A Per-Flag Ablation Measurements (`results/session_03b/phase_a_flags.json` & `s3b_candidate_check.json`)

| Config | Pub Burst TTFT (ms) | Pub Press Gap (ms) | Val Burst `val_b3` (ms) | Holdout `hold_b4` (ms) | Exact |
|---|---:|---:|---:|---:|---|
| Baseline (FIFO) | 8,179.8 | 393.4 | 3,780.3 | 2,257.2 | 100% |
| `v2_baseline_legacy_sched` (no prompt cache) | 2,731.0 (3.00x) | 119.6 (3.29x) | 2,325.5 (1.63x) | 1,121.9 (2.01x) | 100% |
| `A3_prealloc_kv_plus_f32_shadow` | 2,575.9 (3.18x) | 118.1 (3.33x) | 2,208.0 (1.71x) | 1,073.5 (2.10x) | 100% |
| `A4_tail_graphs_only` (rejected) | 2,681.5 (3.05x) | 118.6 (3.32x) | 2,433.4 (1.55x) | 1,106.0 (2.04x) | 100% |
| **Session 3B Final (`d1201a9`: A3 + fused + deadline sched)** | **2,760.2** (3.09x*) | **115.3** (3.85x*) | **2,121.3** | **1,044.5** (2.40x) | **100%** |

*\*3-trial official medians from `results/session_03b/practice_s3b.json` & `audit_s3b.json`.*

---

## 2. Phase B — Ref C Reproduction & Exact Batched Decode Investigation

Independently reproduced pinned Ref C (`AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track @ e97d88c622fbbee9ba3cac30dc4398e8beae0df3`) on the same T4 (`results/session_03b/refc_repro.json`):

- **Init + Warmup**: `68.38 s` (NVRTC kernel compilation + CUDA graph captures)
- **Public Burst**: `12/12` exact, `1,387.48 ms` p95 TTFT, `2,345.4 ms` makespan, `7,943.7 MiB` peak VRAM
- **Public Pressure**: `12/12` exact, `88.85 ms` p95 gap, `2,807.24 ms` TTFT, `3,523.0 ms` makespan, `8,007.0 MiB` peak VRAM

### Exact Batched Decode Feasibility & Blocker

- Probed PyTorch stride-0 weight broadcast (`torch.bmm`/`torch.baddbmm`, `bcast_linear`) on T4 for `B = 2, 4, 8`:
  - **Not faster**: `0.94x–1.01x` vs sequential `F.linear` (T4's 4 MB L2 cache already caches small batch weights poorly for strided `bmm`).
  - **Not bit-exact**: `max_abs_diff = 0.0009765625` at `B = 4` and `0.001953125` on `lm_head`.
- Ref C's own implementation notes confirm Triton GEMV is 2–2.5x slower than cuBLAS on T4. Achieving faster bit-exact multi-row GEMV requires reverse-engineering cuBLAS's T4 lane-interleave reduction order and authoring custom NVRTC C++/PTX kernels (`dotc/gemv_cuda.py`), which exceeds the 45-minute session time-box and adds ~68 s startup latency and ~4.5 GiB VRAM.
- **Provenance**: Concepts for incremental FP32 decode attention shadow (`src/chronoinfer/exact_kv.py`) and `enable_fp_fusion=False` Triton elementwise fusion (`src/chronoinfer/exact_fused.py`) were informed by studying Ref C (`dotc/shadow.py`, `dotc/fused.py`), independently implemented and verified on T4.

---

## 3. Phase D — Final Validation Results (`d1201a9`)

### Official 18-Trial Benchmark & Independent Audit (`results/session_03b/practice_s3b.json`, `audit_s3b.json`)

| Family | Variant | Exact (3 trials) | Median p95 TTFT (ms) | Median p95 Gap (ms) | Median Makespan (ms) | Peak VRAM (MiB) | Speedup | Score (/20) | Guard |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Burst | Baseline | 12/12 × 3 | 8,521.35 | — | 12,040.90 | 3,071.0 | 1.00x | — | — |
| Burst | **Optimized (S3B)** | **12/12 × 3** | **2,760.21** | — | **6,149.04** (`0.511x`) | **4,148.7** | **3.09x** | **20.0** | **PASS** |
| Burst | Ablation (FIFO) | 12/12 × 3 | 4,076.19 | — | 6,272.56 | 4,148.5 | 2.09x | 20.0 | PASS |
| Pressure | Baseline | 12/12 × 3 | 12,560.08 | 443.96 | 13,980.02 | 3,071.0 | 1.00x | — | — |
| Pressure | **Optimized (S3B)** | **12/12 × 3** | **6,439.13** (`0.513x`) | **115.30** | **7,632.52** (`0.546x`) | **5,286.5** | **3.85x** | **20.0** | **PASS** |
| Pressure | Ablation (FIFO) | 12/12 × 3 | 7,737.04 | 180.12 | 7,737.04 | 5,286.0 | 2.46x | 20.0 | PASS |

- **Independent Audit (`audit_s3b.json`)**: 5/5 contract checks PASSED.
- **Live Mini-Trace (`live_mini_trace_s3b.json`)**: `mini_burst` `4/4` exact (`667.57 ms`), `mini_pressure` `6/6` exact (`123.60 ms` gap), `graphs_enabled=1, shadow_verified=1, fused_verified=1`.
- **50-Trace Diverse Regression Suite (`stress_50_s3b.json`, `seed=9001`)**: **50/50 traces (100.00%)**, **605/605 requests (100.00%)** exact against the independent `B=1` FP16 oracle.

---

## 4. Promotion Recommendation

`session-03-optimization` (`d1201a9` + artifacts/notebook) achieves **40/40 normalized latency points**, **100% exactness on all 18 official trials + 50/50 stress traces (605/605 requests) + live mini-trace**, removes both contract-sensitive heuristics (`exact_prompt_outputs` and `50 ms / 4`-stream cohort cap), and improves Pressure makespan (`8148 -> 7632 ms`), Pressure speedup (`3.08x -> 3.85x`), validation `val_b3` (`2325 -> 2121 ms`), and holdout `hold_b4` (`1122 -> 1044 ms`) while keeping startup `< 1 s` and VRAM `4.1–5.3 GiB`.

`v2-exact` (`c36e45d`) and `v1-public-best` (`24c0536`) remain completely untouched on their tags/branches.
