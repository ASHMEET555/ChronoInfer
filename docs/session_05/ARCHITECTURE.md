# ChronoInfer Session 5 — Architecture

## Overview

ChronoInfer Session 5 (`session-05-exact-packed-recovery`) bridges the performance gap between Session 1's fast inexact packed-hybrid engine (`782–808 ms` Burst / `53–58 ms` Pressure, `33/50` stress exact) and Session 4's sequential `B=1` exact engine (`2,660 ms` Burst / `116.9 ms` Pressure, `50/50` stress exact).

Instead of stacking multiple requests into ordinary cuBLAS FP16 GEMM (which alters partial-sum reduction order and flips 1-ULP near-ties), Session 5 executes `B = 1..8` simultaneous decode streams in a single forward pass using a custom NVRTC CUDA multi-row FP16 GEMV kernel that reads every model weight matrix **once** across all `B` requests while reproducing T4 cuBLAS's `M=1` FP16 reduction order bit-for-bit.

## Module Architecture

```text
submission.py                      -> Official adapter: make_engine(context, variant)
                                      optimized: ChronoInferS5Engine(use_exact_batched_gemv=True)
                                      ablation:  ChronoInferS5Engine(use_exact_batched_gemv=False)

src/chronoinfer/
├── exact_gemv.py                  -> Independent NVRTC CUDA multi-row FP16 GEMV kernel
│                                     (interleaved lanes L, K-segments S, left-fold/halving reduction,
│                                     vectorized uint4/uint2/uint loads, startup bitwise verifier)
├── exact_batched_decode.py        -> Piecewise CUDA graphs for M=128 prefill & B=1..8 batched decode,
│                                     staged FP32 shadow prep inside graphs, zero-copy direct tail prefill,
│                                     mandatory startup single+batched (B=4) bit-exact self-check
├── exact_kv.py                    -> Preallocated per-request FP16 KV buffer + staged FP32 decode shadow
├── exact_fused.py                 -> Bit-exact Triton fused_rms_norm & fused_silu_mul (enable_fp_fusion=False)
├── s5_engine.py                   -> ChronoInferS5Engine + S5Config feature flags:
│                                     simultaneous B=1..8 decode, SRPF+aging 128-aligned prefill,
│                                     replay-local 128-aligned KV prefix reuse, experimental exact speculation
└── engine.py / config.py / ...    -> Preserved Session 1 packed-hybrid modules for S5-M0 control
```

## Exactness Invariants

1. **Bit-exact multi-row linear projections**: Every `(N, K)` projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `lm_head`) is verified with `torch.equal` against `B` separate `F.linear([1, 1, K])` calls on startup before enabling `chronoinfer_exact_gemv`.
2. **Per-row RMSNorm**: Runs `[1, 1, H]` per request row so variance reduction is bit-identical to `B=1`.
3. **Independent per-request KV & attention**: Each request owns its own `RequestExactKV` with staged FP32 decode shadow (`attend_decode_staged_f32`), matching T4 FP16 math SDPA bit-for-bit.
4. **Oracle-aligned 128-token prefill chunks**: Prefill always executes on exact `[0, 128, 256, ...]` boundaries; non-128 tails run zero-copy directly on `RequestExactKV` with full `lm_head(h_norm)[0, -1, :]` (`eq_full=True` verified on T4).
5. **Conservative fallback**: Any unverified projection, failed startup check, or CPU/non-T4 hardware automatically falls back to exact `B=1` / eager execution.
