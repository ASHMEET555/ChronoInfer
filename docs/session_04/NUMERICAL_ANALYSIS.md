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

## 2. Live T4 Layer-Level Divergence Diagnosis (`results/session_04/numerical_divergences.json`)

Executed `diagnose_first_divergence()` on Stage 1 prose burst (`nat-9@9`, `prompt_len=135`, phase=`decode`) across `M0_s1_original_packed`, `M3_isolated_prefill_packed_decode`, and `M5_no_prefix_cache`:

- **Tokens**: Oracle `3766` (`19.84375`) vs Packed Candidate `1196` (`19.82812`) -> **`oracle_margin = 0.015625` (1 FP16 ULP)**.
- **First divergent transformer layer**: **`Layer 1`** (`Layer 0` embedding diff = `0.0`; `Layer 1` hidden diff = `0.000977`).
- **Monotonic error amplification across 28 layers**:
  `L0=0.0 -> L1=0.000977 -> L2=0.001953 -> L4=0.003906 -> L5=0.007812 -> L7=0.015625 -> L11=0.03125 -> L22=0.03125 -> L23=0.0625 -> L26=0.125 -> L28=0.148438`
- **Output logit difference**: `max_logit_diff = 0.027344 > 0.015625`, flipping argmax on 1-ULP near-ties.
- **Root-cause proof**: `M3_isolated_prefill_packed_decode` produced the exact same `nat-9@9` divergence even with 100% isolated oracle-shaped prefill, and `M1_no_speculative` failed `3/10` random-burst traces (`97/100` reqs) even with speculation completely disabled — proving that multi-request packed FP16 GEMM (`M > 1`) is fundamentally incompatible with bit-exact `B=1` oracle agreement on T4.
