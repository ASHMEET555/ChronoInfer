<div align="center">

<img src="docs/assets/banner.svg" alt="ChronoInfer Banner" width="100%" />

### Bit-Exact, Low-Latency FP16 LLM Inference Engine for NVIDIA Tesla T4

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ASHMEET555/ChronoInfer/blob/submission-s5-final/notebooks/09_final_submission.ipynb)
[![GPU](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4%20(16%20GB)-76B900?style=flat-square&logo=nvidia&logoColor=white)](results/practice.json)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12.0%2Bcu126-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](benchmark/requirements-t4.txt)
[![Model](https://img.shields.io/badge/Target-Qwen2.5--1.5B%20FP16-0066CC?style=flat-square)](results/practice.json)
[![Exactness](https://img.shields.io/badge/Exactness-100%25%20(605%2F605%20Reg%20%7C%2080%2F80%20Holdout)-10B981?style=flat-square)](docs/SUBMISSION_EVIDENCE.md)
[![Local Score](https://img.shields.io/badge/Local%20Formula%20Score-70.00%2F70.00-6366F1?style=flat-square)](results/session_05/holdout/holdout_80_3trial_full.json)

</div>

---

## 1. Key Performance Highlights

All public measurements below are independently audited from [`results/practice.json`](results/practice.json) (byte-identical to [`results/session_05/final/practice.json`](results/session_05/final/practice.json), SHA-256 `E57FD031...EFDD14`, 5/5 contract checks passed in [`results/audit_practice.json`](results/audit_practice.json)) on a hosted Google Colab **NVIDIA Tesla T4** (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323`, FP16 SDPA, 3 trials per variant and workload).

| Metric | Baseline (FIFO) | **ChronoInfer (Optimized)** | Ablation (No Exact GEMV) | Improvement vs Baseline |
|---|---:|---:|---:|---:|
| **Burst p95 TTFT** *(3-trial median)* | 8,351.91 ms | **1,603.92 ms** | 3,601.56 ms | **5.21x faster** |
| **Burst Makespan** *(3-trial median)* | 11,847.04 ms | **2,828.00 ms** | 6,213.55 ms | **0.239x** *(guard <= 1.25x)* |
| **Pressure p95 Worst Gap** *(3-trial median)* | 401.33 ms | **98.16 ms** | 174.83 ms | **4.09x faster** |
| **Pressure p95 TTFT** *(3-trial median)* | 12,394.42 ms | **3,117.09 ms** | 6,679.06 ms | **0.251x** *(guard <= 1.25x)* |
| **Pressure Makespan** *(3-trial median)* | 13,831.85 ms | **3,826.42 ms** | 7,595.47 ms | **0.277x** *(guard <= 1.25x)* |
| **Peak Allocated VRAM (Burst / Pressure)** | 3,071 / 3,129 MiB | **4,285 / 4,719 MiB** | 4,304 / 4,719 MiB | Within 16 GB T4 budget |
| **Public Exactness** *(18 trials)* | 12/12 × 6 | **12/12 × 6 (100%)** | 12/12 × 6 (100%) | **Zero divergences** |
| **605-Request Regression Suite** | — | **605 / 605 (50/50 traces)** | — | **100.00% exact** |
| **Fresh 80-Trace × 3-Trial Holdout** | — | **80 / 80 (240/240 trials)** | — | **70.00 / 70.00 local score**\* |

> **Important Score Note (\*):** `70.00 / 70.00` (`30.00` correctness + `20.00` Burst + `20.00` Pressure, `0` guard failures) is computed strictly by the official scoring formula `20 * min(1, baseline_ms / (2 * max(0.001, optimized_ms)))` on our frozen 80-trace × 3-trial local holdout (`seed=50505`). It is a **local official-formula evaluation score**, not the organizer's confirmed hidden-suite score.

---

## 2. Problem Overview: Inference on Two Clocks

Serving autoregressive LLMs on a single bandwidth-bound GPU (NVIDIA Tesla T4, 320 GB/s memory bandwidth, Turing SM 7.5) forces an inherent scheduling conflict between two competing latency clocks:

1. **Burst Clock (p95 Time-to-First-Token, TTFT):** When a wave of prompts arrives simultaneously, FIFO scheduling causes severe head-of-line blocking—late requests wait behind long prefills and complete decode cycles of earlier requests.
2. **Streaming Pressure Clock (p95 Worst Inter-Token Gap):** When steady streams are actively decoding while heavy new prefills arrive, long prefill passes stall active decoders and create visible token-generation freezes.
3. **Bit-Exact Greedy Determinism:** Under the competition contract, every generated token sequence must match the independent `B=1` FP16 reference oracle (128-token prefill chunks, 1-token decode, lowest-ID tie-breaking). Standard FP16 batched `torch.nn.functional.linear` (`M > 1`) changes cuBLAS GEMM tiling and floating-point accumulation order relative to `M = 1` GEMV—causing small ULP perturbations that compound across 28 transformer layers and flip greedy argmax decisions on unseen prompts.

<div align="center">
  <img src="docs/assets/two_clock_animation.svg" alt="Two-Clock Scheduling Problem Illustration" width="96%" />
</div>

---

## 3. Design Principles

- **Exactness as a Hard Invariant:** Never rely on brittle logit-margin heuristics or packed FP16 GEMM that drifts on out-of-distribution tokens. Every optimization must preserve `B=1` oracle arithmetic and pass startup numerical self-checks.
- **Amortize Weight Reads Without Changing Reduction Order:** Decode on a T4 is memory-bandwidth-bound. Reading `Qwen2.5-1.5B` FP16 weights once across up to `B=8` active decode streams while reproducing cuBLAS `M=1` lane/segment reduction order eliminates up to 87.5% of redundant weight traffic with zero ULP drift.
- **Request-Isolated Attention & KV State:** Each active request maintains its own preallocated KV buffers and executes reference-shaped attention with exact request-local positions—eliminating cross-request mask/padding contamination.
- **General Cost-Aware Two-Clock Scheduling:** Scheduling decisions use live online EWMA measurements of prefill-chunk vs. batched-decode latency, remaining prompt length, and request age—never workload IDs, prompt contents, or hardcoded arrival patterns.
- **Conservative Fallbacks Everywhere:** If a custom kernel, CUDA graph, fused op, or FP32 shadow fails startup verification on any runtime, the engine cleanly falls back to verified reference-shaped execution.

---

## 4. High-Level Architecture

<div align="center">
  <img src="docs/assets/architecture.svg" alt="ChronoInfer Architecture Diagram" width="100%" />
</div>

### End-to-End Request Pipeline

```text
Incoming Requests
  -> Request Admission (<= 8 active slots, FIFO admission with continuous refill)
  -> Cost-Aware Two-Clock Scheduler (online EWMA, SRPF + aging, starvation protection)
       ├── Prefill Path: 128-aligned replay-local prefix KV reuse + M=128 graphed / tail eager prefill
       └── Decode Path:  Exact multi-request batched decode (B=1..8 in one pass)
                           -> Custom NVRTC bit-exact multi-row FP16 GEMV (all 8 projections)
                           -> Triton bit-exact fused RMSNorm / RoPE / SwiGLU
                           -> Request-isolated attention over per-request preallocated KV + FP32 shadow
                           -> Piecewise CUDA graph replay (B=1..8)
  -> Greedy Token Selection (lowest token ID on ties, EOS & output-budget checks)
  -> Synchronous Streaming Emission (<= 8 commits/request/step, immediate emit)
```

### Core Source Modules

| Component | Source File | Responsibility |
|---|---|---|
| Official Competition Adapter | [`submission.py`](submission.py) | Exports `make_engine(context, variant)` for `"optimized"` and `"ablation"` |
| Session 5 Engine & Scheduler | [`src/chronoinfer/s5_engine.py`](src/chronoinfer/s5_engine.py) | `ChronoInferS5Engine`, `S5Config`, admission, two-clock SRPF+aging scheduler, replay-local prefix cache |
| Bit-Exact Multi-Row CUDA GEMV | [`src/chronoinfer/exact_gemv.py`](src/chronoinfer/exact_gemv.py) | NVRTC PTX kernels matching T4 cuBLAS `M=1` lane/segment reduction order (`B=2..8`) + startup verifier |
| Piecewise CUDA Graphs & Batched Decode | [`src/chronoinfer/exact_batched_decode.py`](src/chronoinfer/exact_batched_decode.py) | `ExactBatchedRunner`: graphed `M=128` prefill, graphed `B=1..8` decode, conservative eager fallback |
| Per-Request KV & FP32 Shadow | [`src/chronoinfer/exact_kv.py`](src/chronoinfer/exact_kv.py) | `RequestExactKV`: preallocated contiguous FP16 KV buffers + bit-exact FP32 decode attention shadow |
| Bit-Exact Fused Elementwise Ops | [`src/chronoinfer/exact_fused.py`](src/chronoinfer/exact_fused.py) | Triton RMSNorm, RoPE, and SwiGLU kernels with startup bit-exactness verification |
| Official FIFO Baseline | [`src/chronoinfer/baseline.py`](src/chronoinfer/baseline.py) | Organizer-compliant FIFO reference engine |

> **Disabled Mechanisms in Final Submission:** Neither speculative decoding (`use_speculative=False`) nor unified mixed prefill+decode packing is enabled in the final engine. Both were experimentally evaluated and disabled because exact batched decode with isolated 128-token prefill already achieves 4.09x–5.21x speedups with 100% bit-exactness and zero rollback overhead.

---

## 5. Novel Engineering Mechanisms

1. **Bit-Exact Multi-Row FP16 CUDA GEMV (`exact_gemv.py`)**
   - On Turing SM 7.5 (`torch==2.12.0+cu126`), `F.linear` with `M=1` dispatches specific cuBLAS GEMV reduction trees depending on `(N, K)`: `(L=16, S=3, seq)` for `q_proj`, `o_proj`, `gate_proj`, `up_proj`; `(L=32, S=1, half)` for `k_proj`, `v_proj`, `down_proj`; and `(L=8, S=1, half)` for `lm_head`.
   - ChronoInfer compiles NVRTC CUDA kernels via `cupy`/`nvrtc` that load each weight row **once** from HBM and accumulate up to `B=8` independent request activations simultaneously in registers using the **exact same lane count `L`, segment count `S`, and FP32/FP16 reduction tree** as `M=1` cuBLAS.
   - Startup verification probes every `(N, K)` shape against `F.linear([1, 1, K])` before enabling dispatch; any mismatch immediately falls back to sequential `B=1` `F.linear`.

2. **Piecewise CUDA Graphs (`exact_batched_decode.py`)**
   - Eliminates Python and CUDA launch overhead across all 28 layers by capturing static CUDA graphs for `M=128` prefill chunks and `B=1..8` multi-request decode passes, while running variable-length prefill tails eagerly so sequence lengths are never padded into numerically different shapes.

3. **Preallocated Per-Request KV & FP32 Decode Shadow (`exact_kv.py`)**
   - Allocates contiguous KV storage per active request (`max_seq = prompt_len + output_tokens`), avoiding `torch.cat` reallocation on every token.
   - Maintains a verified FP32 decode shadow buffer so attention over cached keys/values executes without extra per-step FP16-to-FP32 cast allocations while remaining bit-identical to reference SDPA.

4. **Verified Triton Fused Elementwise Ops (`exact_fused.py`)**
   - Fuses RMSNorm, rotary position embeddings (RoPE), and SwiGLU MLP activations in Triton, gated by startup bit-exactness checks against eager PyTorch ops.

5. **General Cost-Aware, Starvation-Free Two-Clock Scheduler (`s5_engine.py`)**
   - Tracks online EWMA latencies for 128-token prefill chunks (`ewma_chunk_ms`) and batched decode passes.
   - Prioritizes active decode batches whenever any stream approaches the step latency budget (`target_step_budget_ms = 65.0 ms`) or exceeds `secondary_promote_ms = 250.0 ms`, and selects prefill work via Shortest-Remaining-Prefill-First (SRPF) with linear age weighting (`aging_weight_tokens_per_ms = 0.25`) so long prompts never starve.

6. **Replay-Local 128-Aligned Prefix KV Reuse (`s5_engine.py`)**
   - Caches exact 128-token aligned prefix KV blocks (`max_prefix_blocks = 32`) strictly within a single engine instance (fresh per replay, zero cross-replay state leakage).

7. **Controlled Single-Mechanism Official Ablation (`submission.py`)**
   - `make_engine(context, "ablation")` sets `S5Config(use_exact_batched_gemv=False)` while keeping every other component identical (piecewise CUDA graphs, preallocated KV + FP32 shadow, Triton fused ops, two-clock scheduler, prefix cache). This cleanly isolates the exact multi-row CUDA GEMV kernel.

---

## 6. Benchmark Results & Speedup Charts

### Public Practice Benchmark (`results/practice.json`, 18 Trials on Tesla T4)

<div align="center">
  <img src="docs/assets/01_burst_ttft.png" alt="Burst p95 TTFT Comparison" width="48%" />
  <img src="docs/assets/02_pressure_gap.png" alt="Pressure p95 Worst Gap Comparison" width="48%" />
</div>

<details>
<summary><b>Per-Trial Raw Measurements (results/audit_practice.json)</b></summary>

| Family | Variant | Trial 1 | Trial 2 | Trial 3 | **3-Trial Median** | Exact |
|---|---|---:|---:|---:|---:|---|
| Burst p95 TTFT (ms) | Baseline | 8,359.70 | 8,351.91 | 8,201.80 | **8,351.91** | 12/12 × 3 |
| Burst p95 TTFT (ms) | **Optimized** | 1,603.92 | 1,592.88 | 1,688.92 | **1,603.92** | 12/12 × 3 |
| Burst p95 TTFT (ms) | Ablation | 3,547.16 | 3,601.56 | 3,620.90 | **3,601.56** | 12/12 × 3 |
| Pressure p95 Gap (ms) | Baseline | 346.06 | 433.98 | 401.33 | **401.33** | 12/12 × 3 |
| Pressure p95 Gap (ms) | **Optimized** | 98.16 | 105.11 | 84.59 | **98.16** | 12/12 × 3 |
| Pressure p95 Gap (ms) | Ablation | 174.83 | 174.47 | 176.36 | **174.83** | 12/12 × 3 |

</details>

### Custom CUDA GEMV Kernel Speedups (`results/session_05/kernel_validation/gemv_validation.json`)

Across all 8 Qwen2.5-1.5B projection shapes and batch sizes `B=2..8` (**56/56 cases**, `0.0` max abs diff, `0` FP16 ULP diff):

<div align="center">
  <img src="docs/assets/06_kernel_speedups.png" alt="Custom CUDA GEMV Speedups by Projection" width="82%" />
</div>

### Fresh 80-Trace × 3-Trial Holdout & Scheduler Fairness

<div align="center">
  <img src="docs/assets/07_holdout_distribution.png" alt="80-Trace Holdout Speedup Distribution" width="49%" />
  <img src="docs/assets/08_scheduler_fairness.png" alt="Scheduler Fairness Before vs After" width="49%" />
</div>

- **Holdout Suite (`results/session_05/holdout/holdout_80_3trial_full.json`, `seed=50505`):** 40 Burst + 40 Pressure unseen traces × 3 trials each (560 total GPU replays). **80/80 traces exact across all 3 trials (240/240)**, **0 guard failures**, Burst mean speedup **3.352x** (`2.24x–5.52x`), Pressure mean speedup **4.316x** (`3.37x–5.38x`), local official-formula score **70.00 / 70.00**.
- **Scheduler Fairness (`results/session_05/numerical_audit/scheduler_fairness.json`):** Worst-case inter-token gap across 8 active decode slots (`104.6 ms`), continuous prefill starvation (`97.2 ms`), and sustained 24-request queue pressure (`142.2 ms`)—**4.2x–7.1x better** than sequential exact decoding.

---

## 7. Numerical Correctness & Validation

<div align="center">
  <img src="docs/assets/04_numerical_exactness.png" alt="Numerical Exactness Across Sessions" width="76%" />
</div>

| Validation Suite | Artifact | Coverage | Result |
|---|---|---|---|
| Custom GEMV Kernel Harness | [`gemv_validation.json`](results/session_05/kernel_validation/gemv_validation.json) | 8 projections × `B=2..8` (representative + adversarial inputs) | **56 / 56 bitwise exact** (`0.0` diff, `0` ULP) |
| Seed-7777 `rnd-0` Regression | [`seed_7777_rnd0.json`](results/session_05/regression/seed_7777_rnd0.json) | Original Session 1 failure fixture | **8 / 8 exact** |
| 50-Trace Stress Regression | [`stress_50.json`](results/session_05/regression/stress_50.json) | Natural language, code, math, multilingual, random tokens, max queue | **50 / 50 traces (605 / 605 requests = 100%)** |
| Fresh 80-Trace × 3-Trial Holdout | [`holdout_80_3trial_full.json`](results/session_05/holdout/holdout_80_3trial_full.json) | 40 Burst + 40 Pressure unseen traces, `seed=50505` | **80 / 80 traces (240 / 240 trials = 100%)** |
| Official 18-Trial Practice | [`audit_practice.json`](results/audit_practice.json) | Public Burst & Pressure (Baseline, Optimized, Ablation × 3) | **100% exact, 5/5 contract checks PASS** |
| Live Evaluation Mini-Traces | [`live_mini_trace.json`](results/session_05/final/live_mini_trace.json) | `mini_burst` (4 reqs) + `mini_pressure` (6 reqs) | **10 / 10 exact** |
| CPU Unit & Contract Tests | [`tests/`](tests/) | Adapter contract, active slots, commit caps, EOS, tie-breaking, replay isolation | **All passing (`pytest -q tests`)** |

---

## 8. Controlled Ablation Analysis

<div align="center">
  <img src="docs/assets/05_gemv_ablation.png" alt="Controlled GEMV Ablation" width="76%" />
</div>

Disabling only the custom bit-exact multi-row CUDA GEMV kernel (`use_exact_batched_gemv=False`, keeping piecewise `B=1` CUDA graphs, preallocated KV + FP32 shadow, Triton fused ops, two-clock scheduler, and prefix cache identical) degrades:
- **Burst p95 TTFT:** `1,603.92 ms` -> `3,601.56 ms` (**2.25x slower** without exact GEMV)
- **Pressure p95 Worst Gap:** `98.16 ms` -> `174.83 ms` (**1.78x slower** without exact GEMV)
- **Pressure p95 TTFT:** `3,117.09 ms` -> `6,679.06 ms` (**2.14x slower** without exact GEMV)

<details>
<summary><b>Full 7-Candidate Session 5 Mechanism Ablation Matrix (results/session_05/ablations/ablation_matrix.csv)</b></summary>

| Candidate | Description | Burst TTFT (ms) | Pressure Gap (ms) | Gate-4 Failing Traces |
|---|---|---:|---:|---|
| `S5-M0` | Unmodified Session 1 (packed FP16 GEMM) | 940.38 | 58.41 | 0/4 (50/54 reqs — **FAIL**) |
| `S5-M1` | Exact eager (`B=1`, no graphs, no GEMV) | 6,679.36 | 456.71 | **4/4 (54/54)** |
| `S5-M2` | Exact `B=1` CUDA graphs (no batched GEMV) | 3,539.91 | 175.72 | **4/4 (54/54)** |
| `S5-M3` | + Exact multi-row GEMV + `B=1..8` graphs (FIFO) | 2,125.44 | 85.04 | **4/4 (54/54)** |
| `S5-M4` | + Exact verified speculation | 1,655.40 | 104.61 | **4/4 (54/54)** |
| `S5-M5` | **+ SRPF & aging two-clock scheduler (Selected)** | **1,628.73** | **104.70** | **4/4 (54/54)** |
| `S5-M7` | `S5-M5` without prefix cache | 1,864.71 | 82.38 | **4/4 (54/54)** |

*(Single-trial matrix run on a separate Colab T4 session; official 3-trial numbers are in `results/practice.json`.)*

</details>

---

## 9. Development Evolution

<div align="center">
  <img src="docs/assets/03_session_latency_evolution.png" alt="Development Session Latency Evolution" width="84%" />
</div>

| Session | Tag / Branch | Focus | Burst TTFT | Pressure Gap | 50-Trace Stress | Outcome |
|---|---|---|---:|---:|---|---|
| **Session 1** | `v1-public-best` (`24c0536`) | Packed hybrid prototype + n-gram speculation | 808.20 ms | 53.29 ms | 33/50 (586/605) | Exposed FP16 GEMM batch non-invariance on unseen prompts |
| **Session 2** | `v2-exact` (`c36e45d`) | Reference-shaped `B=1` execution + exact KV | 2,399.67 ms | 115.44 ms | 50/50 (605/605) | Restored 100% exactness; exposed sequential decode bottleneck |
| **Session 3** | `session-03-optimization` | Profiling audit, piecewise graphs, FP32 shadow, Triton ops | ~2,400 ms | ~115 ms | 50/50 (605/605) | Isolated repeated weight reads across `B=1` decodes |
| **Session 4** | `session-04-final-validation` | Starvation-free scheduler + 80-trace validation | 2,660.19 ms | 116.90 ms | 50/50 (605/605) | Validated exact fallback (`66.25/70` on 80-trace 1-trial) |
| **Session 5** | **`v5-exact-packed` / `submission-s5-final`** | **Bit-exact NVRTC multi-row CUDA GEMV (`B=1..8`) + `B=1..8` CUDA graphs** | **1,603.92 ms** | **98.16 ms** | **50/50 (605/605)** | **Selected final candidate (`70.00/70.00` on 80×3 holdout)** |

---

## 10. Repository Structure

```text
ChronoInfer/
├── submission.py                     # Official competition adapter (make_engine)
├── requirements.txt                  # Pinned runtime dependencies
├── README.md                         # Project overview & verified benchmarks
├── THIRD_PARTY_NOTICES.md            # Provenance, licenses, and AI-assistance disclosure
├── src/chronoinfer/
│   ├── s5_engine.py                  # Final Session 5 engine & two-clock scheduler
│   ├── exact_gemv.py                 # Custom NVRTC bit-exact multi-row FP16 GEMV
│   ├── exact_batched_decode.py       # Piecewise CUDA graphs (M=128 prefill, B=1..8 decode)
│   ├── exact_kv.py                   # Preallocated per-request KV + FP32 shadow
│   ├── exact_fused.py                # Verified Triton fused RMSNorm / RoPE / SwiGLU
│   ├── baseline.py                   # Official FIFO baseline
│   └── ...                           # Historical/supporting engine modules
├── benchmark/
│   ├── setup_t4.py                   # Official Colab T4 environment setup
│   ├── prepare_inputs.py             # Official workload input generator
│   ├── run_practice.py               # 18-trial official practice benchmark runner
│   ├── audit_practice.py             # Independent contract & metric auditor
│   ├── run_live_mini.py              # Live-demo mini-trace runner
│   ├── run_stress_50.py              # 50-trace (605-request) regression runner
│   └── s5_holdout_80_3trial.py       # Frozen 80-trace × 3-trial holdout runner
├── notebooks/
│   └── 09_final_submission.ipynb     # One-click Colab T4 reproduction notebook
├── tests/                            # CPU unit & contract verification suite
├── results/
│   ├── practice.json                 # Authoritative 18-trial public benchmark artifact
│   ├── audit_practice.json           # Independent audit output (5/5 checks PASS)
│   └── session_05/                   # Complete Session 5 raw measurements & holdouts
└── docs/
    ├── SUBMISSION_EVIDENCE.md        # Complete technical evidence for participant report
    ├── LIVE_DEMO_GUIDE.md            # Live technical demonstration & Q&A guide
    ├── assets/                       # SVGs & generated benchmark charts
    └── session_05/                   # Detailed Session 5 engineering docs
```

---

## 11. Reproduction Instructions

### Option A — One-Click Google Colab (Recommended, NVIDIA Tesla T4)

Open [`notebooks/09_final_submission.ipynb`](notebooks/09_final_submission.ipynb) directly in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ASHMEET555/ChronoInfer/blob/submission-s5-final/notebooks/09_final_submission.ipynb)

### Option B — Command-Line Reproduction on Hosted Colab T4

```bash
git clone https://github.com/ASHMEET555/ChronoInfer.git
cd ChronoInfer
git checkout submission-s5-final

# 1. Install pinned official T4 runtime & prepare public inputs
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py

# 2. Run all 18 official public practice trials (3 trials × 3 variants × 2 workloads)
python benchmark/run_practice.py --trials 3 --out results/practice_repro.json

# 3. Independently audit contract compliance and recompute all metrics
python benchmark/audit_practice.py --practice results/practice_repro.json --out results/audit_repro.json

# 4. Run live-evaluation mini-traces (4 Burst + 6 Pressure requests)
python benchmark/run_live_mini.py

# 5. Run CPU contract & unit tests
python -m pytest -q tests
```

---

## 12. Known Limitations

- **Hardware-Specific GEMV Reduction Taxonomy:** The NVRTC GEMV reduction trees (`L`, `S`, accumulation mode) are calibrated to Turing SM 7.5 (`Tesla T4`) with `torch==2.12.0+cu126` (`cuBLAS 12.6`). On other GPUs or cuBLAS versions, startup verification automatically detects any discrepancy and falls back to exact `B=1` execution.
- **Cold Initialization Overhead:** First-time NVRTC compilation and CUDA graph capture for `B=1..8` takes ~10.7 s during engine initialization (outside timed replays per competition rules, and amortized across replays via the module-level runner cache).
- **Peak VRAM Overhead:** Preallocated per-request KV buffers, FP32 decode shadow storage, and captured CUDA graph pools increase peak allocated VRAM from ~3.1 GB (baseline) to **4.29–4.72 GB**—well within the 16 GB T4 limit, though higher than an unbuffered eager baseline.
- **Empirical vs. Formal Proof:** `56/56` kernel equivalence tests, `605/605` regression requests, and `80/80 × 3` holdout traces provide strong empirical confidence, not a formal mathematical proof over all arbitrary floating-point inputs.
- **Local Holdout vs. Hidden Evaluation:** No additional GPU run was performed during final repository polish; all reported numbers come from the verified Session 5 T4 artifacts.

---

## 13. Contributions, Attribution & License

- **Participant Kit & Model:** Uses the organizer-provided *Drafts on Two Clocks* kit and unmodified `Qwen/Qwen2.5-1.5B` (`8faed761d45a263340a0528343f099c05c9a4323`) FP16 weights.
- **Provenance & Research Acknowledgements:** All code in `submission.py` and `src/chronoinfer/` was authored for ChronoInfer. Research into FP16 cuBLAS `M=1` reduction-order preservation, staged FP32 decode shadows, and packed scheduling drew on published inference-systems techniques and public competition repositories documented transparently in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), including AI-assisted engineering disclosures.
- **Evidence for Participant Report:** Complete verified tables, counters, and references for the participant-authored `report.pdf` are compiled in [`docs/SUBMISSION_EVIDENCE.md`](docs/SUBMISSION_EVIDENCE.md).
