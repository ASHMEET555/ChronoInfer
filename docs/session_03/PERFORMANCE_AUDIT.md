# Session 3 — Performance Regression & Architecture Audit

- **Phase 1 Commit (`v1-public-best`)**: `24c0536b5a06575836cf2391b4630849a70228fd`
- **Phase 2 Commit (`v2-exact`)**: `c36e45d637201e2b5b7bb074437fc547c5af50e7`
- **Audit Branch & Script Commit**: `session-03-optimization` (`c0be097`)
- **Runtime**: Hosted Google Colab NVIDIA Tesla T4 (`15,360 MiB`, SM `7.5`), `torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323` (FP16 SDPA)
- **Raw Evidence**: [profile_comparison.json](../../results/session_03/profile_comparison.json), [forward_breakdown.csv](../../results/session_03/forward_breakdown.csv), [per_request_timings.csv](../../results/session_03/per_request_timings.csv)

---

## 1. Mechanism-by-Mechanism Comparison (`24c0536` vs `c36e45d`)

| Mechanism | Phase 1 (`24c0536`, `ChronoInferEngine`) | Phase 2 (`c36e45d`, `ExactTwoClockEngine`) | Source Functions Responsible | Status in Phase 2 |
| --- | --- | --- | --- | --- |
| **Adapter Export** | `ChronoInferEngine` | `ExactTwoClockEngine` | `submission.py:make_engine` | Replaced |
| **Batching / Forward Shape** | Unified packed `B=1` hybrid (all decodes + drafts + prefill chunks in 1 forward) | Strict isolated `B=1` (1 request per forward: `M=1` decode or `M=128` chunk) | `engine.py:_run_packed_forward` vs `exact_engine.py:_run_decode_token`, `_run_prefill_chunk` | Removed (for exactness) |
| **KV Cache Storage** | Preallocated contiguous `PackedKVArena` `[2, L, 1, H_kv, cap, D]` | Per-request `DynamicCache` (`torch.cat` per layer per step) | `kv_arena.py:PackedKVArena` vs `exact_engine.py:_ExactReq.cache` | Replaced |
| **Speculative Decoding** | Request-local 4-gram lookup (`k=7`, O(1) arena rollback) | None (1 token per decode forward) | `speculative.py:propose_ngram_draft` | Removed (for exactness) |
| **Selective LM Head** | `logits_to_keep` on decode/draft + finishing prefill only | Full `lm_head(h)` on `M=1` and final `M=128`; skipped on non-final `M=128` | `engine.py:_run_packed_forward` vs `exact_engine.py:run_head` | Partial (full head on final chunk for bit-exactness) |
| **Prefix KV Reuse** | 16-token aligned LRU (`ReplayPrefixCache`, idle/finish <=512) | 128-token aligned `DynamicCache` clone (`_apply_exact_reuse`, `_store_prefix_block`) | `prefix_cache.py:ReplayPrefixCache` vs `exact_engine.py:_apply_exact_reuse` | Retained (128-aligned exact) |
| **Prompt Output Reuse** | None | Replay-local `exact_prompt_outputs` (tested with & without) | `exact_engine.py:_flush_cached_outputs` | Added (audit recommends removal) |
| **CUDA Graphs** | None (eager PyTorch) | Piecewise CUDA Graphs for `M=1` & `M=128` (0.22s capture, eager SDPA bridge) | `exact_engine.py:PiecewiseExactRunner` | Added |
| **Scheduler** | Cost-aware step-token-cap (`512` idle, `max(96, 160 - decode_toks)` busy) + aging SRPF | Protected cohort (`<=50ms`, max 4) + bounded slot-clearing boost (`max_extra=1` or `4`) | `scheduler.py:TwoClockScheduler` vs `exact_engine.py:step` | Replaced |

### Why Total Target Forwards Increased (`34 -> 278` Burst, `44 -> 360` Pressure)
1. **Removal of Continuous Decode Batching & Hybrid Packing (`engine.py:_run_packed_forward`)**: In Phase 1, up to 8 active decoding requests + prefill chunks executed in **1 forward pass per step**. In Phase 2 (`exact_engine.py`), every decoding token and every 128-token prefill chunk executes as its own `B=1` forward pass (`253` decode + `25` prefill = `278` forwards on Burst; `308` decode + `52` prefill = `360` forwards on Pressure).
2. **Removal of N-gram Speculation (`speculative.py:propose_ngram_draft`)**: Phase 1 accepted `167/169` (98.8%) drafted tokens on Burst and `159/164` (97.0%) on Pressure, compressing ~276 Burst decode tokens into just `33` decode forwards. Phase 2 executes 1 forward per non-reused decode token (`253` on Burst, `308` on Pressure).
3. **128-Token Chunk Alignment (`exact_engine.py:CHUNK_SIZE = 128`)**: Phase 1 ingested up to 512 tokens in one idle prefill forward; Phase 2 splits a 512-token prompt into four 128-token forwards to match the oracle's exact accumulation tree.

---

## 2. Alternating 3-Trial Reproduction (Identical T4 Runtime)

To eliminate thermal/clock drift bias, variants ran in alternating orders across 3 rounds (`[base, v1, v2, v2_nopre]`, `[v2, v2_nopre, v1, base]`, `[v1, base, v2_nopre, v2]`).

| Workload | Variant | Exact (3x) | Median p95 TTFT | Median p95 Gap | Median Makespan | Peak Alloc MiB | Peak Reserved MiB | Speedup | Score (/20) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Burst** | Baseline | 12/12 | 8,145.65 ms | — | 11,648.56 ms | 3,098.43 | 3,834.0 | 1.00x | — |
| **Burst** | `v1_packed_hybrid` | 12/12 | **784.11 ms** | — | **1,670.80 ms** | 3,308.63 | 3,834.0 | **10.39x** | 20.00 |
| **Burst** | `v2_exact` | 12/12 | 2,398.06 ms | — | 6,076.84 ms | 3,163.95 | 3,834.0 | **3.40x** | 20.00 |
| **Burst** | `v2_exact_no_prompt_reuse` | 12/12 | 2,551.58 ms | — | 6,518.13 ms | 3,160.96 | 3,834.0 | **3.19x** | 20.00 |
| **Pressure** | Baseline | 12/12 | 12,471.21 ms | 387.01 ms | 13,992.67 ms | 3,108.34 | 4,152.0 | 1.00x | — |
| **Pressure** | `v1_packed_hybrid` | 12/12 | **1,863.52 ms** | **60.35 ms** | **2,286.44 ms** | 3,250.54 | 4,152.0 | **6.41x** | 20.00 |
| **Pressure** | `v2_exact` | 12/12 | 6,725.13 ms | 123.27 ms | 8,601.44 ms | 3,469.76 | 4,152.0 | **3.14x** | 20.00 |
| **Pressure** | `v2_exact_no_prompt_reuse` | 12/12 | 6,673.92 ms | 122.56 ms | 8,540.15 ms | 3,469.76 | 4,152.0 | **3.16x** | 20.00 |

---

## 3. Separate GPU Component Microprofiling (CUDA Events)

### A. Per-Forward Latency by Input Shape (`past_len=0`, eager FP16)

| `M` (tokens) | Eager Full Head (ms) | Eager Selective (`logits_to_keep=1`, ms) | `lm_head` Full (ms) | `lm_head` 1-tok (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 33.94 | 34.56 | 2.32 | 4.18 |
| 8 | 39.71 | 39.62 | 2.04 | 3.04 |
| 32 | 39.01 | 40.44 | 2.49 | 4.60 |
| 64 | 39.98 | 41.54 | 2.69 | 4.33 |
| 128 | 48.62 | 57.85 | 2.68 | 5.57 |
| 160 | 54.04 | 50.75 | 7.51 | 4.94 |
| 256 | 72.31 | 65.50 | 8.05 | 4.78 |
| 512 | 155.19 | 144.66 | 14.15 | 4.52 |

*Key T4 insight*: Eager latency is nearly flat from `M=1` (`33.9 ms`) to `M=64` (`40.0 ms`) because T4 is memory-bandwidth & launch-overhead bound until `M >= 96`.

### B. `PiecewiseExactRunner` Component Breakdown (28 Layers)

| Component | `M=1` Decode (`kv=256`) | `M=128` Chunk (`kv=128`) | Optimization Headroom |
| --- | ---: | ---: | --- |
| **Total Graph Forward** | **20.70 ms** (vs 33.9 ms eager) | **35.46 ms** (vs 48.6 ms eager) | Target: ~15 ms decode / ~26 ms chunk |
| Eager SDPA (28 layers) | **6.32 ms** (30.5%) | 3.12 ms (8.8%) | High — Python `sdpa_attention_forward` dispatch + GQA |
| `lm_head` (full M) | **4.91 ms** (23.7%) | 4.57 ms (12.9%) | Skip on non-final chunks (already done); verify exactness of last-16 rows |
| `DynamicCache` `torch.cat` (56x) | **0.86 ms** (4.2%) | 0.89 ms (2.5%) | Eliminated by exact per-request preallocated KV buffer |
| `buf_k.clone()` / `buf_v.clone()` (28x) | **0.55 ms** (2.7%) | 0.60 ms (1.7%) | Eliminated by direct in-place write into preallocated KV |
| `argmax` CPU-GPU sync | **0.083 ms** (0.4%) | 0.096 ms (0.3%) | Negligible |
| Graph replay + GEMMs (QKV/O/MLP) | ~8.0 ms | ~26.2 ms | Bounded by T4 FP16 memory bandwidth (320 GB/s) |

**Primary bottlenecks in Phase 2**:
1. **Eager Python `sdpa_attention_forward` + `DynamicCache` concat/clone** adds **~7.7 ms** per `M=1` decode forward (37% of decode latency!).
2. **Non-128 tail chunks** (`1 < M < 128`) currently fall back to eager PyTorch (`~38–48 ms`) instead of captured CUDA graphs.
3. **Single-chunk scheduling on irregular Burst** (`val_burst_3_multi_math`: `1.63x`) leaves 3.72/20 points on the table because Burst prefills are throttled to 1 chunk/step once 3+ requests begin decoding.
