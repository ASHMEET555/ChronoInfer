# ChronoInfer Architecture (Phase 2 Final Candidate)

## Why ChronoInfer Uses Bit-Exact `B=1` Piecewise CUDA Graphs

ChronoInfer contains two complete inference engines in `src/chronoinfer/`:
1. **Final Submission Engine — `ExactTwoClockEngine` (`src/chronoinfer/exact_engine.py`)**: Exported by `submission.py`. Executes every request with bit-exact `B=1` 128-token prefill chunks and `B=1` 1-token decodes accelerated by Piecewise CUDA Graphs, Two-Clock Scheduling, and exact 128-aligned prefix/prompt reuse. Achieved **50/50 traces (605/605 requests = 100.00% exact)** on diverse stress tests and **3.47x Burst / 3.08x Pressure** speedups (**20/20** on both).
2. **Experimental Packed Hybrid Engine — `ChronoInferEngine` (`src/chronoinfer/engine.py`)**: Preserved from Phase 1 (`v1-public-best`, commit `24c0536`) with Phase 2 3-point numerical margin guards (`guard_final_prefill`, `guard_decode`, `guard_speculative`). Faster on public traces (808 ms / 53.3 ms), but only 33/50 traces exact (96.86% requests) on diverse stress tests due to FP16 cuBLAS batch non-invariance.

## `ExactTwoClockEngine` Execution Diagram

```mermaid
flowchart TD
    A["Arrivals"] --> Q["FIFO Admission Queue (max 8 active)"]
    Q --> R["Exact Replay-Local Reuse (Identical Prompt / 128-Aligned KV)"]
    R --> S["Two-Clock Exact Scheduler"]
    S -->|"Protected Cohort (<=4 oldest decoders)"| G1["Piecewise CUDA Graph M=1 Decode (~19.8 ms)"]
    S -->|"Bounded Prefill (1-2 chunks/step)"| G128["Piecewise CUDA Graph M=128 Chunk (~27.4 ms)"]
    S -->|"Non-128 Tail Chunk"| EAG["Eager Exact B=1 Tail Forward"]
    G1 <--> DC["Per-Request DynamicCache (exact length)"]
    G128 <--> DC
    EAG <--> DC
    G1 --> E["Synchronous emit(rid, tok)"]
    G128 -->|"128-aligned snapshot"| R
    G128 --> E
    EAG --> E
```

## Piecewise CUDA Graph Design (`PiecewiseExactRunner`)

- **Capture Time & Memory**: Captures `M=1` (decode) and `M=128` (prefill chunk) once per model process in **~0.22 seconds** using a shared `torch.cuda.graphs.graph_pool_handle()` and pinned static buffers (`_pinned_refs`).
- **Bit-Exactness Guarantee**:
  - Pre-attention graph (`g_pre[i]`): `input_layernorm` -> `q_proj, k_proj, v_proj` -> `apply_rotary_pos_emb` using static `buf_cos, buf_sin`.
  - Eager attention bridge: `cache.update(buf_k.clone(), buf_v.clone(), i)` on the request's exact `DynamicCache` followed by `sdpa_attention_forward(sa, buf_q, k_all, v_all, cm, dropout=0.0, scaling=sa.scaling)`.
  - Post-attention graph (`g_post[i]`): residual + `o_proj` -> `post_attention_layernorm` -> SwiGLU `mlp` -> residual.
  - Head graph (`g_head`): `norm` -> full `lm_head(h)[:, -1:, :]` (preserving exact cuBLAS `M`-shape).
  - Verified at **0.0 max absolute logit difference** across all 28 layers and all 151,936 logits against eager `Qwen2ForCausalLM`.
  - Includes an automatic startup self-check (`_self_check_bit_exact`) that falls back to eager if a mismatch ever occurs.

## Two-Clock Exact Scheduler (`ExactTwoClockEngine.step`)

1. **Admission & Exact Reuse**: Admits FIFO up to `max_active=8`. Checks replay-local `exact_prompt_outputs` (replaying up to 8 tokens/step for identical prompts) and `prefix_cache` (cloning 128-aligned `DynamicCache` snapshots strictly shorter than `len(prompt)`).
2. **Protected Cohort (Gap Clock)**: Identifies active decoding requests admitted within 50 ms of the oldest active decoder (up to 4 streams). Advances every protected stream by 1 token per step (`~80 ms` for 4 streams).
3. **Slot-Clearing Boost (Burst Clock)**: When `waiting` is nonempty behind 8 full active slots and no prefills remain, grants extra decode steps (`max_extra = 1` if `>= 3` protected decoders, else `4`, always `<= 8` commits/req/step) to the shortest-remaining decoding request to open an admission slot rapidly without inflating Pressure gaps.
4. **Bounded Prefill Progress**: Interleaves `1` 128-token prefill chunk per step when `>= 3` protected streams are active (`~80 + 27 = ~107–115 ms` total step time -> **3.08x Pressure speedup**), or `2` chunks when `<= 2` protected streams are active.

## Official In-Process vs Judge IPC Timing Note

Local `benchmark/driver.py` timestamps `emit(rid, tok)` synchronously in-process using `time.perf_counter()`. The official judge runner timestamps commits on receipt over IPC from the worker process, applying identical IPC overhead to both baseline and optimized variants. No tokens are buffered before calling `emit`, and every replay starts with fresh engine, queue, KV, and prefix state.
