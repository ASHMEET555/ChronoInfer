# Report Evidence & Live Walkthrough Guide (Final Candidate)

> **Authorship Note**: Per competition rules, `report.pdf` (3–5 pages) must be personally written and typed by the participant in their own words. Use the verified measurements, counters, root-cause findings, and trade-offs below to write your report.

## 1. Environment & One-Command Reproduction
- **GPU**: Google Colab NVIDIA Tesla T4 (`15,360 MiB`, SM `7.5`)
- **Software**: `torch==2.12.0+cu126`, `torchvision==0.27.0+cu126`, `transformers==5.15.1`
- **Model**: `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323` (FP16 SDPA)
- **Command**:
  ```bash
  python benchmark/setup_t4.py
  python benchmark/run_practice.py --trials 3 --out results/practice.json
  python benchmark/audit_practice.py --practice results/practice.json
  ```

## 2. Final Official 3-Trial Results (`results/practice.json`, Independently Audited)

| Metric | Burst Baseline | Burst Optimized | Burst Ablation | Pressure Baseline | Pressure Optimized | Pressure Ablation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact fraction (3 trials) | 1.00 (12/12) | **1.00 (12/12)** | 1.00 (12/12) | 1.00 (12/12) | **1.00 (12/12)** | 1.00 (12/12) |
| Median p95 TTFT (ms) | 8,315.38 | **2,399.67 (3.47x)** | 3,875.15 (2.15x) | 12,217.80 | **6,339.48 (0.519x)** | 7,241.29 (0.593x) |
| Median p95 worst gap (ms) | — | — | — | 355.85 | **115.44 (3.08x)** | 192.25 (1.85x) |
| Median makespan (ms) | 11,772.30 | **6,097.09 (0.518x)** | 6,069.12 (0.516x) | 13,854.27 | **8,148.28 (0.588x)** | 8,208.38 (0.592x) |
| Median peak VRAM (MiB) | 3,071.02 | **3,163.95** | 3,165.70 | 3,108.17 | **3,469.76** | 3,425.18 |
| Normalized score (/20) | — | **20.00** | 20.00 | — | **20.00** | 18.51 |

## 3. Why We Pivoted From Packed Hybrid (Phase 1) to Bit-Exact Piecewise Graphs (Phase 2)
- **Hypothesis & Stress Discovery**: Phase 1 packed hybrid (`v1-public-best`, `24c0536`) hit `808 ms` Burst / `53.3 ms` Pressure and 216/216 exact on public traces, but failed **17/50 traces (586/605 requests)** on our 50-trace diverse stress suite (`results/stress_50_compare.json`).
- **Root Cause (`results/diagnose_rnd0.json`)**: On `seed=7777` `rnd-0@0`, the oracle margin was `0.007812` (1 FP16 ULP). Packed execution shifted `logit[271]` by 1 ULP into a `0.00000` tie won by lowest ID `220`. Margin-triggered decode verification either inherited drifted packed KV (`fast_b1`, still 33/50 traces) or blew Pressure gap to `1,276 ms` (`full_oracle`).
- **Resolution**: `ExactTwoClockEngine` executes bit-exact `B=1` 128-token chunks and 1-token decodes via `PiecewiseExactRunner` (0.0 max logit diff vs eager; `19.8 ms` decode vs `35.8 ms` eager), achieving **50/50 traces (605/605 requests = 100.00% exact)** while delivering **3.47x Burst / 3.08x Pressure** speedups (well past 2.0x score saturation).

## 4. Real Observed Bugs & Regressions (for Section 4 of Report)
1. **CUDA Graph Buffer Lifetime Bug**: In initial `PiecewiseExactRunner`, local static tensors (`buf_res`, `buf_h`) not referenced by the returned closure were garbage-collected, causing `NaN` at layer 5 when `cache.update()` reallocated freed VRAM. Pinning all graph buffers and `graph_pool` in `self._pinned_refs` (`c5b8048`) restored `0.0` max logit diff.
2. **Slot-Clearing Gap Regression**: Increasing `extra` decode commits from 2 -> 4 unconditionally inflated Pressure worst gap from `126.3 -> 173.1 ms` because 4 extra decodes ran during active steady streaming. Bounding `max_extra = 1 if len(protected) >= 3 else 4` (`7036f1d`) dropped Pressure worst gap to **`115.44 ms` (3.08x)** while improving Burst TTFT to **`2,399.67 ms` (3.47x)**.

## 5. Live Technical Check Walkthrough (5-Minute Script)
- **Live mini-trace verified (`results/live_mini_trace.json`)**: `mini_burst` **4/4 exact (`528.36 ms`)**, `mini_pressure` **6/6 exact (`130.77 ms` gap)**.
- **Code decision to trace**: `ExactTwoClockEngine.step` (`src/chronoinfer/exact_engine.py`) — show protected cohort detection (`admit_ms - min_admit <= 50.0`), `max_extra = 1 if len(protected) >= 3 else 4`, and how disabling the two-clock scheduler (`ablation`) regresses Pressure gap from `115.44 -> 192.25 ms` (below 2x saturation!).
