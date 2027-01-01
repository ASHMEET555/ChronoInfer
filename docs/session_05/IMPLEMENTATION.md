# ChronoInfer Session 5 — Implementation Details & Attribution

## 1. Custom NVRTC CUDA Multi-Row FP16 GEMV (`src/chronoinfer/exact_gemv.py`)

- Compiles at runtime via PyTorch's bundled NVRTC (`torch.cuda._utils._get_gpu_rtc_library`) targeting `sm_75` (Tesla T4) with zero external CUDA header dependencies (`cvt.f32.f16` / `cvt.rn.f16.f32` inline PTX).
- For `x [B, K]` and `W [N, K]` (`B in 2..8`):
  - Each thread owns `CI_G` consecutive interleaved lanes (`2` or `4` FP16 weights loaded per step via `uint` / `uint2`), sharing every weight load across all `CI_B` active decode rows in registers.
  - Accumulates each `(b, g)` lane in FP32 using `fmaf(h2f(x), h2f(w), acc)` over `CI_SEGS` K-segments, then reduces the `CI_LANES` sums in shared memory via sequential left-fold (`CI_LRED=0`) or pairwise halving (`CI_LRED=1`), adds FP32 bias, and converts once to FP16 via `cvt.rn.f16.f32`.
- **T4 Qwen2.5-1.5B Verified Reduction Specs (`QWEN25_15B_T4_SPECS`)**:
  - `(1536, 1536)` (`q_proj`, `o_proj`) & `(8960, 1536)` (`gate_proj`, `up_proj`): `L=16, S=3, seq`
  - `(256, 1536)` (`k_proj`, `v_proj`) & `(1536, 8960)` (`down_proj`): `L=32, S=1, half`
  - `(151936, 1536)` (`lm_head`): `L=8, S=1, half`

## 2. Piecewise Batched Decode CUDA Graphs & Staged FP32 Shadow (`src/chronoinfer/exact_batched_decode.py`, `exact_kv.py`)

- Captures 9 lightweight piecewise CUDA graph sets (`M=128` prefill + `B=1..8` batched decode) sharing one `torch.cuda.graphs.graph_pool_handle()`.
- Startup compilation + graph capture + multi-request bit-exact self-check completes in **`~10.2 s`** (vs Reference C's `68.4 s`) with peak VRAM **`4.3–4.7 GiB`** (vs Reference C's `8.0–8.2 GiB`).
- Moves per-token FP16->FP32 cast, GQA head expansion, `K * sf`, `q * sf`, and `FP32 -> FP16` attention output conversion **inside** `g_pre[i]` / `g_post[i]` CUDA graphs (`attend_decode_staged_f32`), eliminating ~1,000 eager PyTorch ops per batched decode step.
- Zero-copy direct tail prefill eliminates 28-layer `DynamicCache` allocations/copies on non-128 prompt tails (`m in 2..127`), and dispatches `m == 1` tails directly to `_decode_graphs[1]`.

## 3. Scheduler & Contract Hygiene (`src/chronoinfer/s5_engine.py`, `submission.py`)

- **All active decoders batched together (`B=1..8`)**: Because `B=8` exact decode takes ~42 ms (~5.2 ms/tok/req), decoding all active streams simultaneously eliminates secondary-request starvation completely while draining all 8 Burst slots in parallel.
- **SRPF + aging prefill**: Selects the prompt with smallest `rem_prefill - 0.25 * age_ms`; runs 2 chunks per step only when `self.waiting` is non-empty and `len(decoding) <= 2`, otherwise strictly 1 chunk per step so Streaming Pressure gaps stay ~80–92 ms.
- **Strict contract compliance**: Max 8 active requests, max 8 commits/req/step, immediate emission, lowest-ID greedy tie-breaking, fresh replay-local 128-aligned KV prefix cache only (zero cross-replay state, zero identical-prompt output caching, zero workload-ID heuristics).

## 4. Provenance & Attribution

- The T4 cuBLAS `M=1` interleaved-lane / K-segment reduction-order taxonomy, NVRTC PTX compilation pattern, staged FP32 decode shadow, and `enable_fp_fusion=False` Triton elementwise fusion concepts were informed by studying Reference C (`AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track @ e97d88c622fbbee9ba3cac30dc4398e8beae0df3`). Because Reference C carries no open-source license file, all ChronoInfer Session 5 CUDA kernels, graph runners, schedulers, and validation harnesses were independently authored and validated on T4.
- SRPF+aging scheduling and replay-local prefix caching concepts draw from our Session 1 baseline and studies of References A (`35f7a39`) and B (`7027ce3`).
