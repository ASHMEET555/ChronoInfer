# ChronoInfer — Live Technical Demonstration Guide

This guide prepares the participant for the live technical review and Q&A using the validated Session 5 submission (`submission-s5-final`).

---

## 1. Exact Command to Reproduce Live Mini-Traces

On a Google Colab **NVIDIA Tesla T4** with the pinned environment installed (`python benchmark/setup_t4.py`):

```bash
git clone https://github.com/ASHMEET555/ChronoInfer.git
cd ChronoInfer
git checkout submission-s5-final
python benchmark/run_live_mini.py
```

Expected validated output (from [`results/session_05/final/live_mini_trace.json`](../results/session_05/final/live_mini_trace.json)):
- `mini_burst`: `4/4` requests exact, ~`597.5 ms` p95 TTFT.
- `mini_pressure`: `6/6` requests exact, ~`89.2 ms` p95 worst inter-token gap.

For the full 18-trial public benchmark and independent contract audit:
```bash
python benchmark/run_practice.py --trials 3 --out results/practice_repro.json
python benchmark/audit_practice.py --practice results/practice_repro.json --out results/audit_repro.json
```

---

## 2. Source Files to Open During the Demo

Open these 5 files in order to walk through the system cleanly:

1. [`submission.py`](../submission.py) — Official adapter (`make_engine`), showing the single-flag `"optimized"` vs `"ablation"` split (`use_exact_batched_gemv=True` vs `False`).
2. [`src/chronoinfer/s5_engine.py`](../src/chronoinfer/s5_engine.py) — `ChronoInferS5Engine`, `S5Config`, admission (`max_active=8`), online EWMA two-clock scheduler, SRPF + aging, and replay-local prefix cache.
3. [`src/chronoinfer/exact_gemv.py`](../src/chronoinfer/exact_gemv.py) — NVRTC PTX bit-exact multi-row FP16 GEMV kernel + startup equivalence verifier.
4. [`src/chronoinfer/exact_batched_decode.py`](../src/chronoinfer/exact_batched_decode.py) — `ExactBatchedRunner`: piecewise CUDA graphs (`M=128` prefill, `B=1..8` decode) + eager fallback.
5. [`src/chronoinfer/exact_kv.py`](../src/chronoinfer/exact_kv.py) & [`src/chronoinfer/exact_fused.py`](../src/chronoinfer/exact_fused.py) — Preallocated per-request KV, FP32 decode shadow, and Triton fused RMSNorm/RoPE/SwiGLU.

---

## 3. Core Technical Talking Points

### A. Why Ordinary FP16 Batching Caused Numerical Divergence
- The independent oracle runs one request at a time (`M=1` during decode). On a T4, `F.linear` with `M=1` calls a specialized cuBLAS GEMV kernel with a fixed lane/segment FP32/FP16 reduction tree.
- Packing `B > 1` decode tokens into a single `F.linear([B, K])` call switches cuBLAS to a tiled GEMM kernel with a different accumulation order.
- Floating-point addition is non-associative. Even 1-ULP rounding differences accumulate across 28 layers and enter the KV cache, eventually flipping greedy `argmax` on tight-margin tokens (e.g., `seed=7777`, `rnd-0`, pos `0`: token `220` vs oracle `271`, and `19/605` failures in Session 1).

### B. How the Custom Bit-Exact Multi-Row GEMV Works (`exact_gemv.py`)
- Decode on a T4 is memory-bandwidth-bound: running 8 sequential `B=1` decodes reads the ~3 GB FP16 weights 8 times per step.
- Our NVRTC CUDA kernel loads each weight row **once** from HBM and multiplies it against up to `B=8` active request vectors in registers, using the **exact same lane count `L`, segment count `S`, and reduction order** as `M=1` cuBLAS for each `(N, K)` shape:
  - `(L=16, S=3, seq)` for `q_proj`, `o_proj`, `gate_proj`, `up_proj`
  - `(L=32, S=1, half)` for `k_proj`, `v_proj`, `down_proj`
  - `(L=8, S=1, half)` for `lm_head`
- Startup verification checks every projection shape against `F.linear([1, 1, K])` (`56/56` cases bitwise exact, `0` ULP diff; up to `6.33x` kernel speedup on `down_proj` and `4.58x` on `lm_head` at `B=8`).

### C. How the Two-Clock Scheduler Works (`s5_engine.py`)
- **Clock 1 (Burst TTFT):** Prefill work is scheduled via Shortest-Remaining-Prefill-First (SRPF) with linear aging (`aging_weight_tokens_per_ms = 0.25`) so short prompts emit quickly while long prompts cannot starve.
- **Clock 2 (Pressure Worst Gap):** Online EWMA estimates of 128-token prefill chunk latency vs. batched decode latency trigger batched decode whenever active streams approach `target_step_budget_ms = 65.0 ms` or `secondary_promote_ms = 250.0 ms`.
- **General & Contract-Compliant:** Uses zero workload IDs, prompt hashes, or hardcoded arrival rules; enforces `max_active <= 8`, `commits <= 8/request/step`, immediate emission, and fresh replay-local state.

### D. How the Official Ablation Isolates the Main Optimization
- `variant="ablation"` sets only `use_exact_batched_gemv=False`, keeping piecewise CUDA graphs, preallocated KV + FP32 shadow, Triton fused ops, two-clock scheduling, and prefix cache identical.
- In `results/practice.json`, disabling only the custom GEMV degrades Burst p95 TTFT from **`1,603.92 ms` -> `3,601.56 ms`** (`2.25x` slower) and Pressure p95 gap from **`98.16 ms` -> `174.83 ms`** (`1.78x` slower).

### E. Key Runtime Counters That Demonstrate the Benefits
- `gemv_verified` / `batched_verified` / `shadow_verified` / `fused_verified`: Confirm startup numerical self-checks passed before fast paths activate.
- `batched_decode_passes`: Counts multi-request decode steps amortized into a single weight-read pass (`47` batched passes on Burst in `S5-M5` vs `0` in `S5-M2`).
- `prefix_hits`: Replay-local 128-aligned prefix blocks reused without recomputation.
- `peak_allocated_mib`: `4,285.28 MiB` (Burst) / `4,719.32 MiB` (Pressure), well under the 16 GB T4 ceiling.

---

## 4. Questions to Prepare For Independently

1. **Why did you disable speculative decoding and mixed prefill+decode packing in the final engine?**
   - Mixed prefill+decode packing alters GEMM shapes and attention masks, causing FP16 numerical drift (`33/50` stress traces in Session 1). Verified exact speculation (`S5-M4`) added overhead (`1,655 ms` vs `1,629 ms` Burst; higher forward count) without beating exact batched GEMV + two-clock scheduling (`S5-M5`).
2. **What happens if ChronoInfer runs on a GPU other than a Tesla T4 or a different cuBLAS version?**
   - Startup verification in `exact_gemv.py` compares the NVRTC kernel output against `F.linear([1, 1, K])` for every shape. If any bit differs, it automatically falls back to verified `B=1` execution rather than emitting drifted tokens.
3. **Why does peak VRAM increase from ~3.1 GB (baseline) to ~4.7 GB?**
   - Preallocated per-request KV caches, FP32 decode attention shadow buffers, and static CUDA graph pools for `B=1..8` trade ~1.6 GB of abundant T4 VRAM (out of 16 GB) for eliminating allocator churn and launch overhead.
4. **How do you guarantee no state leaks across independent timed replays?**
   - `make_engine` constructs a fresh `ChronoInferS5Engine` instance with an empty replay-local `prefix_cache` (`OrderedDict`) and empty `waiting`/`active` lists. Only immutable model weights and stateless compiled kernels/graphs are cached across replays.
5. **Is `70/70` your official leaderboard score?**
   - No. `70.00/70.00` is our local official-formula score on a frozen 80-trace × 3-trial unseen holdout (`seed=50505`). Hidden evaluation is run exclusively by the organizers.
