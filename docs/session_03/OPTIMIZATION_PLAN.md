# Session 3 — Prioritized Exactness-Preserving Optimization Plan

## Foundation Recommendation

**Use Phase 2 (`ExactTwoClockEngine`, `v2-exact` @ `c36e45d`) as the Session 3 foundation.**

Evidence:
- On 16 independent official-like traces (3 trials each), `v2_exact` scored **69.43 / 70.00** (**16/16 exact traces**, 30/30 exactness, 20/20 Pressure, 19.43/20 Burst) vs `v1_packed_hybrid`'s **56.19 / 70.00** (11/16 exact traces).
- On the 50-trace diverse stress suite (605 requests), `v2_exact` achieved **50/50 traces (100.00%)** vs `v1`'s **33/50 (66.0%)**.
- `v2_exact` only fell below 2.0x on **2 of 16 traces** (`val_burst_3_multi_math`: `1.63x`; `hold_burst_4_random_maxout`: `1.91x`). Recovering just +25–35% speed on `ExactTwoClockEngine` while keeping **100% bit-exactness** pushes the simulated score to **70.00 / 70.00** with comfortable headroom on every hidden trace!

---

## Evaluation of All 8 Proposed Optimization Directions

| Priority | Direction | Expected Perf Impact | Complexity | Numerical Risk | VRAM Impact | Est. GPU Time |
| :---: | --- | --- | :---: | :---: | --- | ---: |
| **P0-1** | **General Deadline- & Age-Aware Scheduler + Remove `exact_prompt_outputs`** | **+25–40% Burst TTFT** on staggered/irregular bursts (`val_burst_3`: `1.63x -> >2.2x`); removes 50ms/4-stream heuristic | Low | **Zero** (scheduling order only) | 0 MiB | 10 min |
| **P0-2** | **Remove `sdpa_attention_forward` Python wrapper + preallocated contiguous KV (or zero-clone `DynamicCache`)** | **-2.5 to -4.5 ms/decode** (`20.7 -> ~16.5 ms`, **+25% faster on BOTH Burst & Pressure!**) | Medium | **Zero** (verified `0.0` diff against eager) | +200–400 MiB | 15 min |
| **P0-3** | **Piecewise CUDA Graphs for common tail-chunk sizes** (e.g., `M=16, 32, 64, 96` or lazy on-demand capture) | **-10 to -15 ms** per non-128 tail chunk (helps `val_burst_3` & `edge_bounds`) | Low–Med | **Zero** (exact same arithmetic) | +150–300 MiB | 10 min |
| **P1-4** | **Copy-on-Write / Reference-Counted 128-Aligned Prefix KV Snapshots** | Saves ~1–3 ms per prefix hit/store; avoids `DynamicCache` deep clones | Low | **Zero** (immutable 128-blocks) | -100 MiB | 5 min |
| **P1-5** | **Reduce CPU-GPU Syncs & Python Overhead in Graph Replay Loop** | **-1.0 to -2.0 ms/forward** (eliminate per-step `torch.tensor` & Python list allocations) | Low | **Zero** | 0 MiB | 5 min |
| **P2-6** | **Exact Selective LM-Head Verification** (check last-16 rows `M=16` vs full `M=128` bit-exactness) | Up to **-2.0 ms** on final 128-chunk (only ~2–3% of Burst) | Low | **Medium** (we proved `M=1` vs `M=128` differs by 1 ULP; must verify bit-exactness per shape) | 0 MiB | 5 min |
| **P3-7** | **Exactness-Preserving Mixed Prefill + Decode** | High raw speed, **but** our numerical audit proved packed `M > 1` breaks exactness on 34% of traces unless using custom ordered-GEMV CUDA kernels | Very High | **High** (FP16 cuBLAS non-invariance) | +2–4 GiB | >2 hours |
| **P3-8** | **Numerically Invariant Speculative Verification** | High Burst speed, **but** `M > 1` verification broke 4/17 stress traces even in `isolated_single_req` | Very High | **High** (requires custom invariant GEMV) | +1–2 GiB | >2 hours |

---

## Recommended 45-Minute Execution Roadmap (Upon Approval)

1. **Step A (~10 min)**: Remove `exact_prompt_outputs` and implement a **general deadline/age-aware two-clock scheduler** (no 50 ms / 4-stream constants) that prioritizes prefills aggressively when no decoder is near its gap budget, fixing `val_burst_3` (`1.63x -> >2.2x`) and `hold_burst_4` (`1.91x -> >2.3x`).
2. **Step B (~15 min)**: Optimize `PiecewiseExactRunner`'s hot loop (`20.7 ms -> ~16–17 ms` decode): bypass `transformers`'s Python `sdpa_attention_forward` wrapper by calling `F.scaled_dot_product_attention(..., enable_gqa=True, scale=sa.scaling)` directly, eliminate `buf_k.clone()`/`buf_v.clone()` overhead where bit-exact (`0.0` diff verified), and preallocate reusable `ids_t` buffers.
3. **Step C (~10 min)**: Add lazy/bucketed CUDA graph capture for common non-128 tail chunks (verified `0.0` diff) + zero-copy prefix cache references.
4. **Step D (~10 min)**: Re-run the 16-trace Validation + Holdout suites, 50-trace regression suite, and final 18-trial `run_practice.py` — promote only if **100% exact on all 66 traces** AND **70.00 / 70.00** simulated score!
