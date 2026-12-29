# Report Evidence & Live Walkthrough Guide

> **Authorship Note**: Per competition rules, `report.pdf` (3–5 pages) must be personally written and typed by the participant in their own words. This document compiles all verified Colab T4 measurements, internal counters, code pointers, and failure-mode analyses for your report and live technical check.

## 1. Environment & Reproduction Command
- **GPU**: Google Colab NVIDIA Tesla T4 (`15,360 MiB`, compute capability `7.5`)
- **Software**: PyTorch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, Transformers `5.15.1`
- **Model**: `Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`, FP16 SDPA
- **One-Command Reproduction**:
  ```bash
  python benchmark/setup_t4.py
  python benchmark/run_practice.py --trials 3 --out results/practice.json
  ```

## 2. Official 3-Trial Benchmark Table (`results/practice.json`)

| Metric | Burst Baseline | Burst Optimized | Burst Ablation | Pressure Baseline | Pressure Optimized | Pressure Ablation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact-request fraction (all 3 trials) | 1.00 (12/12) | **1.00 (12/12)** | 1.00 (12/12) | 1.00 (12/12) | **1.00 (12/12)** | 1.00 (12/12) |
| Median p95 TTFT (ms) | 8,295.77 | **808.20 (10.26x)** | 1,404.86 (5.91x) | 12,227.52 | **1,678.70 (0.137x)** | 2,860.05 (0.234x) |
| Median p95 worst gap (ms) | — | — | — | 373.85 | **53.29 (7.02x)** | 94.89 (3.94x) |
| Median makespan (ms) | 11,706.38 | **1,492.63 (0.128x)** | 1,888.25 (0.161x) | 13,876.23 | **2,088.39 (0.151x)** | 3,267.64 (0.235x) |
| Median peak VRAM (MiB) | 3,071.02 | 3,280.78 | 3,318.88 | 3,080.75 | 3,222.96 | 3,330.67 |

Per-trial raw primary metrics:
- Burst Optimized p95 TTFT: `808.20 ms`, `795.88 ms`, `819.11 ms` (median `808.20 ms`)
- Pressure Optimized p95 worst gap: `53.29 ms`, `53.43 ms`, `53.07 ms` (median `53.29 ms`)

## 3. Measurement-to-Mechanism Counter Evidence (Trial 1)

| Internal Counter | Burst Opt | Burst Abl | Pressure Opt | Pressure Abl | Code Location |
| --- | ---: | ---: | ---: | ---: | --- |
| `forward_count` | **34** | 48 | **44** | 82 | `src/chronoinfer/engine.py:_run_packed_forward` |
| `mixed_forwards` | **18** | 0 | **38** | 0 | `src/chronoinfer/engine.py:step` |
| `spec_accepted / spec_drafted` | 167 / 169 (98.8%) | 167 / 169 | 159 / 164 (97.0%) | 159 / 164 | `src/chronoinfer/speculative.py:propose_ngram_draft` |
| `prefix_hits (tokens)` | 3 (736 tok) | 3 (416 tok) | 4 (448 tok) | 3 (336 tok) | `src/chronoinfer/prefix_cache.py:ReplayPrefixCache` |
| `arena_compactions` | 2 | 2 | 3 | 3 | `src/chronoinfer/kv_arena.py:PackedKVArena.compact` |

**Interpretation**: Disabling unified packed hybrid forwarding (`use_packed_hybrid=False`) keeps the exact same KV arena, scheduler, prefix cache, and speculation, yet forces decode and prefill into separate GPU passes. On Pressure, this nearly doubles total model forwards (`44 -> 82`), directly explaining why p95 worst inter-token gap regresses from `53.29 ms` to `94.89 ms`.

## 4. Real Observed Bugs, Regressions & Limits (for Section 4 of Report)
1. **Observed Bug Fixed**: Returning `attention_mask={"full_attention": None}` for a single active request with `past_len > 0` and `n_new > 1` caused PyTorch SDPA `is_causal=True` to mask against `q_idx` rather than `past_len + q_idx`, producing non-tie mismatches (`s3@43`, margin 3.83). Fixed in `src/chronoinfer/kv_arena.py:build_attention_mask` (`b86d8bb`).
2. **Observed Regression Fixed**: Storing prefix blocks on every 128-token prefill chunk and compacting every 256 dead columns added +15 ms directly to Pressure worst gap (68.0 ms -> 53.29 ms after moving prefix extraction out of active decode steps and raising `compact_dead_threshold=1536`).
3. **Observed Hardware Limit (FP16 Batch Non-Invariance)**: Across 144 held-out stress requests (`seed=2026`: 72/72; `seed=7777`: 71/72), 1 uniform-random-token request (`rnd-0@0`) flipped due to 1-ULP FP16 cuBLAS accumulation differences across packed row counts `M`. A margin-triggered B=1 re-verification guard (`use_margin_guard=True`) was prototyped but added +70 ms to Pressure worst gap and was left disabled by default.

## 5. Live Technical Check Walkthrough (5-Minute Script)
- **Key code decision to point to**: `src/chronoinfer/scheduler.py:TwoClockScheduler.plan_prefills` (cost-aware `busy_step_token_cap - planned_decode_tokens`) and `src/chronoinfer/kv_arena.py:PackedKVArena.build_attention_mask` (4D causal+owner isolation).
- **Counter to show**: `mixed_forwards` (38 vs 0 on Pressure) and `forward_count` (44 vs 82), explaining the 53.29 ms vs 94.89 ms gap directly from GPU forward-pass count.
