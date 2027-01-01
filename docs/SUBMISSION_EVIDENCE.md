# ChronoInfer — Technical Evidence for Participant-Authored Report (`report.pdf`)

> **Authorship Notice:** This document compiles verified measurements, architecture details, code references, and experimental artifacts so the participant can personally author the required 3–5 page `report.pdf`. It is structured as a technical evidence reference, not a submission report narrative.

---

## 1. Environment & Authoritative Artifact Provenance

- **Selected Inference Commit:** `de613df` (validated on `session-05-exact-packed-recovery` @ `ba0684d517bfab35a1bb3e223d550d32610f621f`, preserved via tag `v5-exact-packed`).
- **Submission Branch:** `submission-s5-final` (zero modifications to `submission.py` or `src/chronoinfer/*` relative to `ba0684d517bfab35a1bb3e223d550d32610f621f`).
- **Hardware & Runtime:** Hosted Google Colab **NVIDIA Tesla T4** (16 GB GDDR6, Turing SM 7.5), `torch==2.12.0+cu126`, `transformers==5.15.1`, `triton==3.7.0`, CUDA 12.6.
- **Target Model:** `Qwen/Qwen2.5-1.5B`, pinned revision `8faed761d45a263340a0528343f099c05c9a4323`, FP16, reference SDPA.
- **Authoritative Root Benchmark Artifact:** `results/practice.json` (byte-identical copy of `results/session_05/final/practice.json`, SHA-256 `E57FD031DC0F1B671CC7CCC384605E39FBEC95B43F92979C70CF403077EFDD14`).
- **Independent Audit Artifact:** `results/audit_practice.json` (`5/5` contract checks passed).

---

## 2. Authoritative 18-Trial Public Practice Benchmark (`results/practice.json`)

| Family | Variant | Exact (3 trials) | Median p95 TTFT (ms) | Median p95 Gap (ms) | Median Makespan (ms) | Peak VRAM (MiB) | Speedup vs Base | Guard Ratio | Score (/20) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| Burst | Baseline (FIFO) | 12/12 × 3 | 8,351.91 | — | 11,847.04 | 3,071.02 | 1.00x | — | — |
| Burst | **Optimized (S5)** | **12/12 × 3** | **1,603.92** | — | **2,828.00** | **4,285.28** | **5.21x** | `0.239x` PASS | **20.00** |
| Burst | Ablation (No GEMV) | 12/12 × 3 | 3,601.56 | — | 6,213.55 | 4,303.65 | 2.32x | `0.524x` PASS | 20.00 |
| Pressure | Baseline (FIFO) | 12/12 × 3 | 12,394.42 | 401.33 | 13,831.85 | 3,128.62 | 1.00x | — | — |
| Pressure | **Optimized (S5)** | **12/12 × 3** | **3,117.09** | **98.16** | **3,826.42** | **4,719.32** | **4.09x** | `0.277x` / `0.251x` PASS | **20.00** |
| Pressure | Ablation (No GEMV) | 12/12 × 3 | 6,679.06 | 174.83 | 7,595.47 | 4,719.49 | 2.30x | `0.549x` / `0.539x` PASS | 20.00 |

### Per-Trial Breakdown (`results/audit_practice.json`)

- **Burst Optimized p95 TTFT:** Trial 1 = `1,603.92 ms`, Trial 2 = `1,592.88 ms`, Trial 3 = `1,688.92 ms` (makespans: `2,828.00`, `2,999.37`, `2,796.48 ms`).
- **Burst Ablation p95 TTFT:** Trial 1 = `3,547.16 ms`, Trial 2 = `3,601.56 ms`, Trial 3 = `3,620.90 ms`.
- **Pressure Optimized p95 Worst Gap:** Trial 1 = `98.16 ms`, Trial 2 = `105.11 ms`, Trial 3 = `84.59 ms` (TTFTs: `3,108.09`, `3,222.30`, `3,117.09 ms`).
- **Pressure Ablation p95 Worst Gap:** Trial 1 = `174.83 ms`, Trial 2 = `174.47 ms`, Trial 3 = `176.36 ms`.
- **Contract Checks Passed (5/5):** `environment_keys_present`, `three_trials_per_variant_per_family`, `exact_output_budgets_and_int_tokens`, `monotonic_commit_timestamps_and_nonnegative_ttft`, `baseline_self_consistency_across_trials`.

---

## 3. Architecture & Code References

- **Visual Diagram:** `docs/assets/architecture.svg`
- **Adapter Contract:** `submission.py` (`make_engine(context, variant)`):
  - `"optimized"` -> `ChronoInferS5Engine(context, config=S5Config(use_exact_batched_gemv=True))`
  - `"ablation"` -> `ChronoInferS5Engine(context, config=S5Config(use_exact_batched_gemv=False))`
- **Engine & Two-Clock Scheduler (`src/chronoinfer/s5_engine.py`):**
  - Enforces `max_active = 8`, `CHUNK_SIZE = 128`, `MAX_COMMITS_PER_STEP = 8`.
  - Online EWMA cost model (`ewma_chunk_ms`, batched decode EWMA) drives decode-vs-prefill arbitration (`target_step_budget_ms = 65.0`, `secondary_promote_ms = 250.0`).
  - SRPF prefill priority with linear aging (`aging_weight_tokens_per_ms = 0.25`).
  - Replay-local 128-aligned prefix KV cache (`max_prefix_blocks = 32`, `OrderedDict` scoped to each engine instance).
  - Speculative decoding (`use_speculative=False`) and mixed prefill+decode packing are **disabled** in the final submission.
- **Bit-Exact Multi-Row FP16 CUDA GEMV (`src/chronoinfer/exact_gemv.py`):**
  - NVRTC PTX kernels reproducing T4 cuBLAS `M=1` reduction trees across `B=2..8` independent decode requests in a single weight read.
  - Startup self-verifier tests every `(N, K)` shape against `F.linear([1, 1, K])` before enabling dispatch.
- **Piecewise CUDA Graphs (`src/chronoinfer/exact_batched_decode.py`):**
  - `ExactBatchedRunner` captures static CUDA graphs for `M=128` prefill chunks and `B=1..8` batched decode passes; variable-length prefill tails run eagerly without padding.
- **Preallocated Per-Request KV & FP32 Shadow (`src/chronoinfer/exact_kv.py`):**
  - `RequestExactKV` allocates contiguous per-request buffers and maintains a verified FP32 decode attention shadow.
- **Triton Fused Elementwise Ops (`src/chronoinfer/exact_fused.py`):**
  - Fused RMSNorm, RoPE, and SwiGLU gated by startup bit-exactness checks.

---

## 4. Custom CUDA GEMV Kernel Equivalence & Microbenchmarks

Source: `results/session_05/kernel_validation/gemv_validation.json` (`Tesla T4`, `torch==2.12.0+cu126`).
- **Equivalence Result:** **56 / 56** `(projection × B=2..8)` test cases bitwise exact (`max_abs_diff = 0.0`, `max_ulp_diff = 0`) on both representative activations and adversarial inputs.

| Projection | Dimensions `(N, K)` | Reduction Spec | `B=8` Ref Seq (`us`) | `B=8` Exact GEMV (`us`) | `B=8` Speedup | Max ULP Diff (`B=2..8`) |
|---|---|---|---:|---:|---:|---:|
| `down_proj` | `(1536, 8960)` | `L=32, S=1, half` | 911.20 | 143.92 | **6.33x** | 0 |
| `up_proj` | `(8960, 1536)` | `L=16, S=3, seq` | 955.45 | 181.45 | **5.27x** | 0 |
| `lm_head` | `(151936, 1536)` | `L=8, S=1, half` | 22,483.77 | 4,906.30 | **4.58x** | 0 |
| `gate_proj` | `(8960, 1536)` | `L=16, S=3, seq` | 1,021.58 | 243.21 | **4.20x** | 0 |
| `o_proj` | `(1536, 1536)` | `L=16, S=3, seq` | 250.61 | 78.85 | **3.18x** | 0 |
| `q_proj` | `(1536, 1536)` | `L=16, S=3, seq` | 252.02 | 82.89 | **3.04x** | 0 |
| `v_proj` | `(256, 1536)` | `L=32, S=1, half` | 176.05 | 75.57 | **2.33x** | 0 |
| `k_proj` | `(256, 1536)` | `L=32, S=1, half` | 199.43 | 88.13 | **2.26x** | 0 |

---

## 5. Numerical Failure Analysis (Why Session 1 Failed & How Session 5 Fixed It)

- **Root Cause (Documented in Sessions 2–5):** Standard FP16 batched linear projections (`F.linear` with `M > 1`) change cuBLAS GEMM tiling and floating-point accumulation order relative to the `M=1` GEMV kernel used by the `B=1` oracle. Even a 1-ULP difference in early transformer layers propagates into KV caches and flips greedy `argmax` when top-two logits are close.
- **Concrete Failure Example (`results/stress_7777.json`):** Workload `random_tokens_burst`, request `rnd-0`, first divergent position `0`: Session 1 packed engine emitted token `220` vs. oracle token `271`. Across the 50-trace regression suite, Session 1 (`v1-public-best`) passed only `33/50` traces (`586/605` requests).
- **Why Margin Heuristics Were Rejected:** Session 2 proved that checking logit margins against already-drifted packed KV caches cannot guarantee exactness because drift accumulates inside KV history before a tight argmax margin appears.
- **Session 5 Resolution:** Replace standard `M > 1` cuBLAS GEMM during decode with NVRTC multi-row GEMV kernels whose thread-level reduction tree matches `M=1` cuBLAS bitwise, while keeping prefill 128-token aligned and attention request-isolated.

---

## 6. Controlled Ablation & Mechanism Isolation

### Official Single-Mechanism Ablation (`results/practice.json`)
- Disabling only `use_exact_batched_gemv` (`ablation` variant) increases Burst p95 TTFT from **`1,603.92 ms`** to **`3,601.56 ms`** (`+124.5%` / `2.25x` slower) and Pressure p95 worst gap from **`98.16 ms`** to **`174.83 ms`** (`+78.1%` / `1.78x` slower), while keeping exactness at `100%`.

### Full 7-Candidate Matrix (`results/session_05/ablations/ablation_matrix.csv`, single-trial T4)
| Candidate | Mechanism State | Burst TTFT (ms) | Pressure Gap (ms) | Batched Passes (Burst) | Gate-4 Failing Traces |
|---|---|---:|---:|---:|---|
| `S5-M0` | Unmodified Session 1 (packed GEMM) | 940.38 | 58.41 | 0 | 0/4 (50/54 — FAIL) |
| `S5-M1` | Exact eager (`B=1`, no graphs/GEMV) | 6,679.36 | 456.71 | 0 | 4/4 (54/54) |
| `S5-M2` | + Piecewise `B=1` CUDA graphs | 3,539.91 | 175.72 | 0 | 4/4 (54/54) |
| `S5-M3` | + Exact multi-row GEMV + `B=1..8` graphs (FIFO) | 2,125.44 | 85.04 | 50 | 4/4 (54/54) |
| `S5-M4` | + Exact verified speculation | 1,655.40 | 104.61 | 57 | 4/4 (54/54) |
| `S5-M5` | **+ SRPF & aging two-clock scheduler (Final)** | **1,628.73** | **104.70** | **47** | **4/4 (54/54)** |
| `S5-M7` | `S5-M5` without prefix cache | 1,864.71 | 82.38 | 49 | 4/4 (54/54) |

---

## 7. Regression, Holdout & Fairness Validation Evidence

- **Seed-7777 Regression (`results/session_05/regression/seed_7777_rnd0.json`):** `8/8` requests exact.
- **50-Trace Stress Regression (`results/session_05/regression/stress_50.json`):** `50/50` traces, **`605/605` requests exact (100.00%)** across natural language, code, math, multilingual, random tokens, chunk boundaries, and 24-request queues.
- **Fresh 80-Trace × 3-Trial Holdout (`results/session_05/holdout/holdout_80_3trial_full.json`, `seed=50505`):**
  - 40 Burst + 40 Pressure unseen traces × 3 trials = 240 timed optimized replays + 240 timed baseline replays + 80 oracle replays.
  - Exactness: **80/80 traces (240/240 trials = 100.00%)** -> `30.00 / 30.00`.
  - Guard failures: **0 / 80**.
  - Burst (40 traces): mean speedup **3.352x** (`2.24x–5.52x`) -> `20.00 / 20.00`.
  - Pressure (40 traces): mean speedup **4.316x** (`3.37x–5.38x`) -> `20.00 / 20.00`.
  - **Local Official-Formula Score:** **`70.00 / 70.00`** *(local frozen suite; not the organizer's hidden evaluation)*.
- **Scheduler Fairness (`results/session_05/numerical_audit/scheduler_fairness.json`):**
  - `eight_active_decode_slots` (8/8 exact): `104.6 ms` worst TBT (vs. `440.7 ms` in Session 4, `4.2x` better).
  - `continuous_prefill_starvation` (16/16 exact): `97.2 ms` worst TBT (vs. `689.4 ms` in Session 4, `7.1x` better).
  - `sustained_24_queue_pressure` (24/24 exact): `142.2 ms` worst TBT (vs. `676.2 ms` in Session 4, `4.8x` better).
- **Live Mini-Traces (`results/session_05/final/live_mini_trace.json`):** `mini_burst` `4/4` (`597.48 ms`), `mini_pressure` `6/6` (`89.18 ms` gap).

---

## 8. Observed Limitations & Reproduction Commands

### Limitations
1. GEMV reduction specs are calibrated to Tesla T4 (SM 7.5, cuBLAS 12.6); other GPUs trigger automatic verified `B=1` fallback.
2. Cold NVRTC compilation + `B=1..8` graph capture requires ~10.7 s at engine startup (outside timed replays).
3. Peak allocated VRAM is `4.29–4.72 GB` (baseline ~`3.1 GB`), well under the 16 GB T4 ceiling.
4. Empirical bit-exactness across `56` kernel shapes, `605` regression requests, and `80×3` holdout traces does not constitute a formal mathematical proof over arbitrary inputs.

### Exact Reproduction Commands
```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py
python benchmark/run_practice.py --trials 3 --out results/practice_repro.json
python benchmark/audit_practice.py --practice results/practice_repro.json --out results/audit_repro.json
python benchmark/run_live_mini.py
python -m pytest -q tests
```

---

## 9. Contribution, Provenance & AI-Assistance Disclosure

- See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for full provenance of the organizer kit, pinned model weights, research references inspected during development, and AI coding-assistant disclosures.
- Generated benchmark charts for optional inclusion in the report are available under `docs/assets/` (`01_burst_ttft.png` through `08_scheduler_fairness.png`, plus `architecture.svg`).
