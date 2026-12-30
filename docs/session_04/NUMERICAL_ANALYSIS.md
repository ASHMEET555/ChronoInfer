# Session 4 — Numerical Analysis & Prior Evidence Reuse

## 1. Reused Measured Evidence (Session 2 & Session 3 Audits)

From `session-03-optimization:docs/session_03/NUMERICAL_AUDIT.md` and `results/session_03/numerical_divergences.json` (18/18 divergences across `stress_50` `seed=9001` + `rnd-0` `seed=7777`):

1. **100% of Phase 1 divergences (18/18)** occurred at 0–1 FP16 ULP margins (`<= 0.015625`).
2. **94.1% (16/17)** in `stress_50` diverged during **decode** (`pos >= 3`), while **5.9% (1/17)** + `rnd-0@0` diverged at **final prefill** (`pos == 0`).
3. **Four distinct root causes isolated**:
   - **4D boolean mask SDPA dispatch mismatch** (`kv_arena.py:build_attention_mask`): passing a 4D bool mask or `{"full_attention": None}` instead of plain `None` dispatched a different SDPA kernel on T4, flipping `rnd-0@0` (`margin = 0.007812`). Addressed by `use_native_causal_mask=True` and `_IsolatedArenaView`.
   - **Prefill chunk size mismatch (`512` vs oracle `128`)**: changed GEMM/SDPA reduction order even for isolated single requests (`4/17` divergences). Addressed by `oracle_aligned_prefill_chunks=True`.
   - **Packed multi-request decode (`M > 1`) & speculative verification (`M > 1`)**: cuBLAS FP16 GEMM reduction order varies with total row count `M`. Tested independently via `M1_no_speculative`, `M3_isolated_prefill_packed_decode`, `M4_packed_prefill_exact_decode`, `M7_persistent_arena_ref_shaped`, and `M8_exact_spec_verify` in `benchmark/s4_packed_recovery_matrix.py`.
   - **Drifted KV history under margin guards**: verifying only logits against already-drifted packed KV failed to reach >33/50 exact in Session 2.

## 2. Live T4 Matrix Execution Status

- `benchmark/s4_packed_recovery_matrix.py` implements automated layer-by-layer hidden-state diffing (`diagnose_first_divergence`) and the 11-row controlled matrix (`M0`..`M10`).
- Pending T4 execution due to `google-colab` MCP outage (`server name google-colab failed to load: sending "tools/call": Bad Request`). Execute via `notebooks/05_session_04_packed_recovery.ipynb` or re-run once Colab MCP is restored.
