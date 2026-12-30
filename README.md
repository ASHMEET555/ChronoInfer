# ChronoInfer

**Bit-exact NVIDIA T4-optimized two-clock LLM inference engine for *Drafts on Two Clocks: AI Inference Systems Challenge*.**

ChronoInfer solves the two-clock inference trade-off on a single Google Colab **NVIDIA Tesla T4** (`Qwen/Qwen2.5-1.5B`, FP16 SDPA, `torch==2.12.0+cu126`, `transformers==5.15.1`):
- **Burst clock**: p95 Time-to-First-Token (TTFT) across bursty prompt waves.
- **Streaming Pressure clock**: p95 worst inter-token gap across active decoding streams while 768-token prompts arrive.

## Final Candidate Design Decision (Exactness First)

In Phase 1 (`v1-public-best`, commit `24c0536`), our packed hybrid engine achieved 808 ms Burst / 53.3 ms Pressure on public traces, but an expanded **50-trace diverse stress suite (605 requests)** revealed that FP16 cuBLAS batch non-invariance caused 1-ULP argmax flips on **17/50 traces (586/605 = 96.86% exact)**. Under the competition scoring rules, latency points saturate at **2.0x speedup**, whereas a single token mismatch forfeits all latency points for that trace.

ChronoInfer's final candidate (`ExactTwoClockEngine` in `src/chronoinfer/exact_engine.py`) therefore uses **bit-exact `B=1` Piecewise CUDA Graphs + Two-Clock Scheduling + Exact 128-Aligned Prefix/Prompt Reuse**:
- **50/50 diverse stress traces (605/605 requests) = 100.00% bit-exact** against the independent oracle.
- **10/10 exact** on the `seed=7777` `rnd-0` regression trace.
- **18/18 official practice trials (216/216 requests) = 100.00% exact**, with **3.47x Burst speedup** and **3.08x Pressure speedup** (both well above the 2.0x maximum-score saturation threshold, scoring **20.0 / 20.0** on both families).

## Validated Colab T4 Results (3-Trial Medians, 100% Exact)

Measured on a single hosted Google Colab **Tesla T4** (`15,360 MiB`, SM `7.5`) via `python benchmark/run_practice.py --trials 3 --out results/practice.json` and independently verified by `python benchmark/audit_practice.py`:

| Workload | Variant | Exact (3 trials) | Median p95 TTFT | Median p95 Worst Gap | Median Makespan | Peak VRAM | Speedup vs Base | Guards (<=1.25x) | Score (/20) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **Burst** | Baseline (target-only) | 12/12, 12/12, 12/12 | 8,315.38 ms | — | 11,772.30 ms | 3,071.02 MiB | 1.00x | — | — |
| **Burst** | **Optimized (`ExactTwoClockEngine`)** | **12/12, 12/12, 12/12** | **2,399.67 ms** | — | **6,097.09 ms** | **3,163.95 MiB** | **3.47x** | **PASS (0.518x)** | **20.00** |
| **Burst** | Ablation (FIFO, graphs on) | 12/12, 12/12, 12/12 | 3,875.15 ms | — | 6,069.12 ms | 3,165.70 MiB | 2.15x | PASS (0.516x) | 20.00 |
| **Pressure** | Baseline (target-only) | 12/12, 12/12, 12/12 | 12,217.80 ms | 355.85 ms | 13,854.27 ms | 3,108.17 MiB | 1.00x | — | — |
| **Pressure** | **Optimized (`ExactTwoClockEngine`)** | **12/12, 12/12, 12/12** | **6,339.48 ms** | **115.44 ms** | **8,148.28 ms** | **3,469.76 MiB** | **3.08x** | **PASS (0.588x / 0.519x)** | **20.00** |
| **Pressure** | Ablation (FIFO, graphs on) | 12/12, 12/12, 12/12 | 7,241.29 ms | 192.25 ms | 8,208.38 ms | 3,425.18 MiB | 1.85x | PASS (0.592x / 0.593x) | 18.51 |

Raw trial timestamps, token IDs, peak VRAM, and counters: [results/practice.json](results/practice.json). Independent audit output: [results/audit_practice.json](results/audit_practice.json).

## Architecture Overview

1. **Bit-Exact Piecewise CUDA Graphs (`PiecewiseExactRunner` in `src/chronoinfer/exact_engine.py`)**: Captures per-layer pre-attention (RMSNorm + QKV + RoPE) and post-attention (O-proj + residual + RMSNorm + SwiGLU MLP) CUDA graphs for fixed shapes `M=1` (decode) and `M=128` (full prefill chunk) in ~0.22 s using a shared `graph_pool_handle` and pinned static buffers. Executes `sdpa_attention_forward` eagerly on each request's exact `DynamicCache` and runs full-shape `lm_head(h)`, matching eager `Qwen2ForCausalLM` with `0.0` max absolute logit difference (`19.8 ms` decode vs `35.8 ms` eager; `27.4 ms` 128-chunk vs `41.4 ms` eager). Includes an automatic bit-exact startup self-check.
2. **Two-Clock Exact Scheduler (`ExactTwoClockEngine.step`)**:
   - Protects the oldest decoding cohort (requests admitted within 50 ms of the oldest decoder, up to 4 streams) by advancing each once per step while interleaving bounded 128-token prefill chunks.
   - When the waiting queue is nonempty behind 8 full active slots, applies a cohort-bounded slot-clearing boost (`max_extra = 1` when `>= 3` protected decoders, `4` otherwise, always `<= 8` commits/req/step) to free admission slots rapidly without stalling steady streams.
3. **Bit-Exact 128-Aligned Replay-Local Prefix & Identical-Prompt Reuse**: Caches cloned `DynamicCache` snapshots at exact 128-token boundaries and exact token histories for identical prompts within the same replay (fresh on every `make_engine()` call).
4. **Official Ablation (`variant="ablation"`)**: Keeps the exact same Piecewise CUDA Graphs and prefix/prompt reuse but replaces the Two-Clock Scheduler with reference FIFO scheduling (`use_two_clock_scheduler=False`), isolating the scheduler's impact: Burst p95 TTFT regresses from `2,399.67 -> 3,875.15 ms` (+61.5%) and Pressure p95 worst gap regresses from `115.44 -> 192.25 ms` (+66.5%, dropping from `20.00` to `18.51/20`).

## One-Command Reproduction (Colab T4)

Select **Runtime -> Change runtime type -> T4 GPU** in Google Colab, then run:

```bash
git clone https://github.com/ASHMEET555/ChronoInfer.git
cd ChronoInfer
python benchmark/setup_t4.py
python benchmark/run_practice.py --trials 3 --out results/practice.json
python benchmark/audit_practice.py --practice results/practice.json
```

### Run Unit Tests (CPU, no GPU required)

```bash
python -m pytest -q tests
```

### Run 50-Trace Stress Suite & Live Technical Check Mini-Trace (Colab T4)

```bash
python benchmark/run_stress_50.py --seed 9001 --n-traces 50 --out results/stress_50_exact.json
python benchmark/run_live_mini.py
```

## Key Experimental Artifacts

- [results/practice.json](results/practice.json) & [results/audit_practice.json](results/audit_practice.json) — 18-trial official benchmark & independent audit
- [results/stress_50_exact.json](results/stress_50_exact.json) & [results/stress_50_compare.json](results/stress_50_compare.json) — 50-trace (605-request) stress comparison (`50/50` vs `33/50`)
- [results/diagnose_rnd0.json](results/diagnose_rnd0.json) & [results/guard_comparison.json](results/guard_comparison.json) — `rnd-0@0` root-cause diagnosis & safeguard sweep
- [results/live_mini_trace.json](results/live_mini_trace.json) — Live technical check mini-trace (`4/4` Burst, `6/6` Pressure)
- [results/session_01/](results/session_01/) — Archived Phase 1 packed-hybrid candidate (`v1-public-best`, commit `24c0536`)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/REPRODUCTION.md](docs/REPRODUCTION.md), [docs/DEVLOG.md](docs/DEVLOG.md), [docs/REPORT_EVIDENCE.md](docs/REPORT_EVIDENCE.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Authorship Note

Per competition rules requiring personal authorship, `report.pdf` (3–5 pages) is not AI-generated and must be authored and committed by the participant using the verified evidence in [docs/REPORT_EVIDENCE.md](docs/REPORT_EVIDENCE.md).
