# ChronoInfer

**NVIDIA T4-optimized two-clock LLM inference engine for *Drafts on Two Clocks: AI Inference Systems Challenge*.**

ChronoInfer targets both competing latency clocks on a single Google Colab NVIDIA Tesla T4 (`Qwen/Qwen2.5-1.5B` in FP16, `torch==2.12.0+cu126`, `transformers==5.15.1`):
- **Burst clock**: p95 Time-to-First-Token (TTFT) across bursty prompt waves.
- **Streaming Pressure clock**: p95 worst inter-token gap across active decoding streams while long 768-token prompts arrive.

## Validated Colab T4 Results (3-Trial Medians, 100% Exact)

All measurements below were collected on a single hosted Google Colab **Tesla T4** (`15,360 MiB`, compute capability `7.5`) using `python benchmark/run_practice.py --trials 3 --out results/practice.json`. Every emitted token in all 18 trials (216/216 requests) matches the independent B=1, 128-token-chunk FP16 SDPA greedy oracle (`benchmark/oracle.py`).

| Workload | Variant | Exact (3 trials) | Median p95 TTFT | Median p95 Worst Gap | Median Makespan | Peak VRAM | Speedup vs Baseline | Guards (<=1.25x) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Burst** | Baseline (target-only) | 12/12, 12/12, 12/12 | 8,295.77 ms | — | 11,706.38 ms | 3,071.02 MiB | 1.00x | — |
| **Burst** | **Optimized (ChronoInfer)** | **12/12, 12/12, 12/12** | **808.20 ms** | — | **1,492.63 ms** | 3,280.78 MiB | **10.26x** | PASS (0.128x) |
| **Burst** | Ablation (no hybrid packing) | 12/12, 12/12, 12/12 | 1,404.86 ms | — | 1,888.25 ms | 3,318.88 MiB | 5.91x | PASS (0.161x) |
| **Pressure** | Baseline (target-only) | 12/12, 12/12, 12/12 | 12,227.52 ms | 373.85 ms | 13,876.23 ms | 3,080.75 MiB | 1.00x | — |
| **Pressure** | **Optimized (ChronoInfer)** | **12/12, 12/12, 12/12** | **1,678.70 ms** | **53.29 ms** | **2,088.39 ms** | **3,222.96 MiB** | **7.02x** | PASS (0.151x / 0.137x) |
| **Pressure** | Ablation (no hybrid packing) | 12/12, 12/12, 12/12 | 2,860.05 ms | 94.89 ms | 3,267.64 ms | 3,330.67 MiB | 3.94x | PASS (0.235x / 0.234x) |

Raw trial timestamps, token IDs, peak memory, and counters are stored in [results/practice.json](results/practice.json).

## Architecture Overview

ChronoInfer is a single coherent engine (`src/chronoinfer/engine.py`) exposed through the official adapter `submission.py` (`make_engine(context, variant)`):

1. **Preallocated Contiguous Packed KV Arena (`src/chronoinfer/kv_arena.py`)**: Allocates a single `[2, L, 1, H_kv, capacity, D]` FP16 tensor per replay. Eliminates per-step `DynamicCache` allocations and 28-layer `torch.cat` copies. Tracks token owners on GPU for fast 4D boolean causal+owner attention masks, supports O(1) speculative KV rollback via dead-column marking, and performs lazy compaction (`compact_dead_threshold=1536`).
2. **Unified Packed Hybrid Forward (`src/chronoinfer/engine.py`)**: Packs all active decode tokens, speculative draft tokens, and scheduled prefill chunk tokens into one `B=1` forward pass with exact per-token RoPE `position_ids` and strict cross-request attention isolation.
3. **Selective LM-Head Projection**: Passes `logits_to_keep` containing only decode/draft positions and finishing-prefill positions, skipping the `[seq_len, 151936]` vocab projection on all intermediate prefill tokens.
4. **Cost-Aware Two-Clock Scheduler (`src/chronoinfer/scheduler.py`)**:
   - *Idle clock* (`decode_count == 0`): uses a 512-token prefill budget to clear initial burst arrivals rapidly.
   - *Busy clock* (`decode_count > 0`): caps total forward-pass tokens (`busy_step_token_cap=160`, `busy_min_prefill_budget=96`) by subtracting planned decode+draft tokens from the step cap so active streams never stall beyond ~53 ms.
   - Orders prefills by shortest-remaining-prefill-first with step aging (`32 tokens/step`) to prevent starvation.
5. **Replay-Local Aligned Prefix KV Cache (`src/chronoinfer/prefix_cache.py`)**: 16-token block-aligned LRU cache (`max_tokens=4096`), created fresh per `make_engine()` call. Stores prefixes during idle prefills or once upon prompt completion (`<= 512` tokens) so active decode steps never pay intermediate extraction stalls.
6. **Verified N-gram Speculative Decoding (`src/chronoinfer/speculative.py`)**: Proposes up to 7 continuation tokens from request-local trailing 4-gram matches, verifies them in the same packed forward pass, commits only target-verified tokens (strictly `<= 8` commits/request/step), and rolls back rejected KV columns in O(1).

## Quickstart & One-Command Reproduction (Colab T4)

Select **Runtime -> Change runtime type -> T4 GPU** in Google Colab, then run:

```bash
git clone https://github.com/ASHMEET555/ChronoInfer.git
cd ChronoInfer
python benchmark/setup_t4.py
python benchmark/run_practice.py --trials 3 --out results/practice.json
```

### Run Unit Tests (CPU, no GPU required)

```bash
python -m pytest -q tests
```

### Run Ablation Matrix & Held-Out Stress Suite (Colab T4)

```bash
python benchmark/run_ablations.py --trials 1
python benchmark/run_stress.py --variant optimized --seed 2026 --out results/stress_2026.json
```

## Official Ablation & Key Counter Evidence

The official `"ablation"` variant (`EngineConfig(use_packed_hybrid=False)`) disables **unified packed hybrid batching**, running batched decode and prefill as separate forward passes while keeping every other mechanism (KV arena, scheduler, selective LM head, prefix cache, speculation) identical:

- **Burst**: `forward_count` increases from **34 -> 48** (`mixed_forwards: 18 -> 0`), increasing p95 TTFT from **808.20 ms -> 1,404.86 ms** (+73.8%).
- **Pressure**: `forward_count` increases from **44 -> 82** (`mixed_forwards: 38 -> 0`), increasing p95 worst gap from **53.29 ms -> 94.89 ms** (+78.1%).

Full 11-configuration ablation results are recorded in [experiments/matrix.csv](experiments/matrix.csv) and analyzed in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Stress Testing & Known Limitations

- **Held-out Stress Suite** (`benchmark/run_stress.py`, 5 traces per seed: edge prompt lengths 1..768 & output budgets 1..64, 24-request queue saturation, shared/identical prefixes, 16-request heavy streaming pressure, and uniform random token IDs):
  - Seed `2026`: **72/72 exact (100% PASS)**, including `heavy_pressure_16` at 50.28 ms gap.
  - Seed `7777`: **71/72 exact** — 1 mismatch on `random_tokens_burst` (`rnd-0`, `pos=0`, uniform random token IDs `[100..50000]`).
- **Known Limit (FP16 Batch Non-Invariance)**: On NVIDIA T4 FP16 cuBLAS GEMMs, changing the packed row count `M` can alter accumulation rounding by 1 ULP (`~0.0156`), which can flip greedy argmax on near-zero logit margins (observed on 1/144 held-out stress requests, on pure random token IDs). Full diagnosis and margin-guard trade-offs are documented in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and [docs/REPORT_EVIDENCE.md](docs/REPORT_EVIDENCE.md).

## Repository Layout

```text
ChronoInfer/
├── submission.py                  # Official judge adapter: make_engine(context, variant)
├── requirements.txt               # Empty (official Colab T4 env suffices)
├── THIRD_PARTY_NOTICES.md         # Attribution & clean-room provenance
├── src/chronoinfer/               # Core engine, KV arena, scheduler, prefix cache, speculation, baseline
├── benchmark/                     # Official setup/prep scripts + oracle, driver, metrics, practice/ablation/stress runners
├── tests/                         # CPU unit tests + adapter-canary.json validation
├── notebooks/                     # 00_setup, 01_reproduction, 02_optimization, 03_final_benchmark
├── experiments/                   # registry.jsonl and matrix.csv
├── results/                       # practice.json, stress_2026.json, stress_7777.json, repro_*.json
└── docs/                          # ARCHITECTURE.md, REPRODUCTION.md, EXPERIMENTS.md, DEVLOG.md, REPORT_EVIDENCE.md
```

## Resource Requirements & Authorship Note

- **Hardware**: 1x NVIDIA Tesla T4 (16 GB VRAM); peak allocated VRAM is ~3.28 GiB (~21% of T4 memory).
- **Pinned Software**: PyTorch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, Transformers `5.15.1`, `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323`.
- **Report (`report.pdf`)**: Per competition rules requiring personal authorship, `report.pdf` is to be authored and added by the participant using the verified evidence in [docs/REPORT_EVIDENCE.md](docs/REPORT_EVIDENCE.md).
