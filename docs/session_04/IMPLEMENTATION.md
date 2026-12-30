# Session 4 — Implementation Summary (`session-04-packed-recovery`)

- **Base Commit**: `24c0536b5a06575836cf2391b4630849a70228fd` (`v1-public-best`)
- **Preserved Candidates**: `v1-public-best` (`24c0536`), `v2-exact` (`c36e45d`), `session-03-optimization` (`1348b07`), `main` (`8ea3aec`) — all untouched.

---

## 1. Packed Hybrid Recovery Mechanisms Implemented (`src/chronoinfer/`)

All mechanisms are gated behind independent `EngineConfig` feature flags with default values reproducing Session 1 (`24c0536`) verbatim:

1. **`oracle_aligned_prefill_chunks`** (`src/chronoinfer/config.py`, `src/chronoinfer/engine.py`):
   - Enforces exact 128-token chunk boundaries (`[0, 128, 256, ...]`) so prefill GEMM/RoPE shapes match the independent oracle.
2. **`use_native_causal_mask`** (`src/chronoinfer/kv_arena.py`, `src/chronoinfer/engine.py`):
   - Fixes Session 1's 4D boolean mask bug: when a single active request owns every live column in `[0, past_len)` with zero dead columns, returns plain `None` (instead of `{"full_attention": None}` or a 4D bool mask) so Transformers invokes the exact same `create_causal_mask` / native SDPA dispatch as the oracle for all `(past_len, n_new)` shapes.
3. **`isolate_prefill` & `isolate_decode` & `use_persistent_arena_ref_shaped`** (`src/chronoinfer/kv_arena.py`, `src/chronoinfer/engine.py`):
   - Adds `_IsolatedArenaView`, a single-request HF cache adapter backed by `PackedKVArena` that presents contiguous `[1, H_kv, seq_len, D]` KV slices to `Qwen2ForCausalLM` with `attention_mask=None`, enabling controlled testing of:
     - Isolated prefill + packed decode (`M3`)
     - Packed prefill + isolated exact decode (`M4`)
     - Persistent KV arena with full reference-shaped execution (`M7`)
4. **`use_exact_spec_verify`** (`src/chronoinfer/engine.py`):
   - Verifies speculative draft positions via isolated `B=1, M=1` checks with O(1) arena rollback on divergence.

---

## 2. Section 10 Fixes Applied to `ExactTwoClockEngine` Fallback (`src/chronoinfer/exact_engine.py`)

All three known Session 3B issues were fixed and unit-tested (`tests/test_session4_recovery.py`):

1. **FP32 shadow startup verification bypass fixed**:
   - Previously, `_self_check_shadow_bit_exact()` called `run_forward_m(..., use_shadow=True)` while `self.shadow_verified` was still `False`, causing `use_shadow and self.shadow_verified` to evaluate to `False` and silently test regular SDPA instead of `attend_decode_f32`.
   - Fixed by adding `force_shadow: bool = False` to `run_forward_m`, passed as `force_shadow=True` exclusively by `_self_check_shadow_bit_exact()`.
2. **Ineffective `use_fused_ops` configuration flag fixed**:
   - Previously, `PiecewiseExactRunner` ignored `ExactConfig.use_fused_ops` and `_RUNNER_CACHE` keyed only on `id(model)`.
   - Fixed by passing `use_fused_ops` into `PiecewiseExactRunner.__init__` and keying `_RUNNER_CACHE` on `(id(model), str(device), bool(use_fused_ops))`.
3. **Live-gap and measured-cost scheduling wired into `_step_deadline_scheduler`**:
   - Previously, `ewma_decode_ms`, `ewma_chunk_ms`, and `last_emit_ms` were recorded but unused in scheduling decisions.
   - Fixed by computing live elapsed gap (`now_ms - r.last_emit_ms`) to promote urgent decoders exceeding `0.85 * target_step_budget_ms`, and computing remaining step headroom (`target_step_budget_ms - len(primary_decs) * ewma_decode_ms`) divided by `ewma_chunk_ms` / `ewma_decode_ms` to size prefill chunks and slot-clearing decode boosts.

---

## 3. GPU Execution Status (Blocker)

- **Blocker**: During Session 4 execution, the `google-colab` MCP server returned `server name google-colab failed to load: sending "tools/call": Bad Request` on all calls (`list_runtimes`, `list_runtime_specs`, `create_runtime`, `get_subscription`) after `runtimes/chronoinfer-t4-s3b` expired.
- **No GPU measurements were fabricated.** All T4 matrix runs (`benchmark/s4_packed_recovery_matrix.py`) and 3-trial validations are ready to execute immediately once the `google-colab` MCP server is reconnected, or directly in Google Colab via `notebooks/05_session_04_packed_recovery.ipynb`.
