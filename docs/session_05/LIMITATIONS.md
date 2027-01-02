# ChronoInfer Session 5 — Limitations, Failed Experiments & Report Evidence

## 1. Ideal Target vs Achieved Exact Performance

- **Ideal (inexact Session 1) target**: `<= 850 ms` Burst / `<= 60 ms` Pressure.
- **Achieved bit-exact Session 5**: **`1,612.09 ms` Burst (`4.61x`) / `92.45 ms` Pressure (`4.48x`)**, **50/50 (605/605) regression exact**, **80/80 × 3 trials = `70.0000 / 70.0000` holdout score**, **0 guard failures**.
- **Why sub-850 ms Burst / sub-60 ms Pressure is not reachable while staying bit-exact**:
  - Session 1 achieved `782–808 ms` / `53–58 ms` by packing multi-request prefill+decode into cuBLAS FP16 GEMM (`M > 1`) AND using unverified multi-token n-gram speculation (`M > 1`), which caused 1-ULP Layer-1 GEMM divergence and failed 17/50 stress traces.
  - Because `Qwen2.5-1.5B` FP16 decode is strictly memory-bandwidth-bound on Tesla T4 (320 GB/s), reading 3.09 GB of FP16 weights once for `B=8` takes a hardware floor of ~41–42 ms per decode pass, and each oracle-aligned 128-token prefill chunk takes ~27–30 ms.

## 2. Failed / Rejected Experiments in Session 5

1. **Selective `lm_head` (`logits_to_keep=1` / `16`) on non-128 tail prefills**: Probed on T4 (`probe_tail.py`): `eq_1=False` on all `m >= 2` (`7, 16, 33, 64, 97, 127`) and `eq_16=False` at `m=33, 64`. Rejected; kept full `lm_head(h_norm)[0, -1, :]` (`eq_full=True` on all `m >= 2`).
2. **Exact n-gram speculative round (`S5-M4`)**: 100% exact (`4/4` gate4), but slower than `S5-M5` (`1,655.4` vs `1,628.7 ms` Burst, `2,909` vs `2,720 ms` makespan) because dependent consecutive tokens still require sequential target forwards. Disabled by default (`use_speculative=False`).
3. **Limiting mixed-phase decode batch to `primary_cap = 4` (`7e622b3`)**: Regressed Public Burst (`1,612 -> 1,760 ms`) and Public Pressure (`92.45 -> 96.64 ms`, TTFT `3,209 -> 3,460 ms`) because `B=8` exact GEMV costs only ~10 ms more than `B=4` while draining twice as many streams. Reverted to batching all active decoders simultaneously (`de613df`).

## 3. Remaining Limitations

1. **T4-specific cuBLAS `M=1` reduction specs**: `QWEN25_15B_T4_SPECS` targets Tesla T4 (`sm_75`, CUDA 12.6, PyTorch `2.12.0+cu126`). On another GPU/CUDA version where cuBLAS uses a different reduction order, `ExactLinearDispatcher` detects any 1-bit mismatch at startup and automatically falls back to exact `per_row_linear_ref` (slower, still 100% exact).
2. **Non-128 tail prefill graphs not pre-captured**: To keep init time `~10.7 s` (6.4x faster than Ref C's `68.4 s`) and VRAM `4.3–4.7 GiB` (3.3 GiB lower than Ref C's `8.0 GiB`), Session 5 runs non-128 tail chunks via zero-copy direct layer execution (~35 ms) rather than pre-capturing all 127 tail graph shapes (~26 ms). This leaves ~200 ms Burst / ~8 ms Pressure on the table relative to Ref C (`1,387 ms` / `88.9 ms`), well above the 2.0x competition saturation threshold (`4.61x` / `4.48x`).
3. **Empirical vs universal proof**: Passing 56/56 kernel bitwise checks, 18/18 public trials, 50/50 (605/605) stress traces, and 80/80 × 3 (240/240) fresh holdout trials is strong empirical validation on T4, not a mathematical proof across arbitrary unseen hardware.
