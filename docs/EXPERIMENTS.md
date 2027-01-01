# Experiments & Ablation Analysis

> Historical Session 1 evidence; not the selected Session 4 engine. See [final measurement evidence](REPORT_EVIDENCE.md) for the current candidate.

All experiments were executed on a hosted Google Colab NVIDIA Tesla T4 (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323`). Full JSONL records live in [experiments/registry.jsonl](../experiments/registry.jsonl) and the latest ablation summary in [experiments/matrix.csv](../experiments/matrix.csv).

## Controlled Ablation Matrix (1-Trial Sweep, Post-Mask-Fix)

| Configuration | Burst Exact | Burst p95 TTFT | Burst Speedup | Pressure Exact | Pressure p95 Gap | Pressure Speedup | Pressure p95 TTFT | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (target-only) | 1.00 | 7,535.1 ms | 1.00x | 1.00 | 292.2 ms | 1.00x | 11,637.5 ms | 3,081 MiB |
| `optimized` (cost-aware cap=160) | 1.00 | 912.7 ms | 8.26x | 1.00 | 54.1 ms | 5.40x | 1,671.0 ms | 3,223 MiB |
| `srpf_with_aging` (final candidate base) | 1.00 | **844.5 ms** | **8.92x** | 1.00 | **52.9 ms** | **5.52x** | **1,659.1 ms** | 3,223 MiB |
| `no_packed_hybrid` (official ablation) | 1.00 | 1,411.9 ms | 5.34x | 1.00 | 89.0 ms | 3.28x | 2,759.5 ms | 3,331 MiB |
| `no_speculative` | 1.00 | 1,372.1 ms | 5.49x | 1.00 | 60.8 ms | 4.81x | 1,955.9 ms | 3,270 MiB |
| `no_prefix_cache` | 1.00 | 912.6 ms | 8.26x | 1.00 | 52.4 ms | 5.58x | 1,720.8 ms | 3,211 MiB |
| `no_selective_lm_head` | 1.00 | 943.5 ms | 7.99x | 1.00 | 57.0 ms | 5.13x | 1,769.0 ms | 3,350 MiB |
| `fixed_chunk_128` | 1.00 | 1,132.7 ms | 6.65x | 0.92 | 59.2 ms | 4.93x | 2,063.7 ms | 3,253 MiB |
| `spec_k4` | 1.00 | 911.5 ms | 8.27x | 1.00 | 60.8 ms | 4.80x | 1,734.9 ms | 3,228 MiB |
| `cap_144` | 1.00 | 966.7 ms | 7.79x | 1.00 | 53.1 ms | 5.50x | 1,775.6 ms | 3,232 MiB |

## Major Engineering Findings

### 1. Root Cause of Early Exactness Mismatches (Causal Mask Fast-Path Bug)
In ChronoInfer v1 (`971b329`), `PackedKVArena.build_attention_mask()` returned `{"full_attention": None}` whenever `len(active) == 1` and `live_count == past_len`. When a single active request ran with `past_len > 0` and `n_new > 1` (e.g., speculative decoding or chunk 2+ of a prompt), PyTorch SDPA `is_causal=True` masked `k <= q` instead of `k <= past_len + q`, corrupting attention. Restricting the `None` fast-path to `past_len == 0 or n_new == 1` (`b86d8bb`) immediately took stress exactness from 69/72 to **72/72 (100%)** and all 12 public configs to **100% exact**.

### 2. Eliminating Hidden Decode-Step Stalls (+15 ms Gap Win)
Comparing `optimized` (68.0 ms Pressure gap) against `no_prefix_cache` (51.2 ms Pressure gap) revealed that calling `_store_prefix_blocks()` on every 128-token chunk of a 768-token prompt copied ~22 MB of 28-layer KV tensors six times per request during active decode steps, and `compact_dead_threshold=256` triggered 8 mid-decode compactions. Restricting prefix storage to idle steps or finished prompts `<= 512` tokens (`prefix_store_on_finish_max_len=512`) and raising `compact_dead_threshold=1536` (`9ab23df`, `7d05f85`) cut Pressure worst gap from **68.0 ms -> 53.29 ms** (3-trial median) while preserving full Burst prefix reuse (**808.20 ms** Burst p95 TTFT).

### 3. Why `margin_guard_on` Was Disabled
We tested an optional low-margin exactness guard (`use_margin_guard=True`, re-running an isolated B=1 forward when `top1 - top2 < threshold`). While principled, it increased Pressure worst gap from ~54 ms to **128.7 ms** (2.4x regression) because rebuilding a 28-layer cache for a single verification forward takes ~32 ms on T4. It remains available as a config flag (`use_margin_guard=False` by default).

### 4. Final 3-Trial Validation (`results/practice.json`)
- **Burst**: `808.20 ms` (10.26x vs baseline `8,295.77 ms`; ablation `1,404.86 ms`), 100% exact across all 9 trials.
- **Pressure**: `53.29 ms` worst gap (7.02x vs baseline `373.85 ms`; ablation `94.89 ms`), `1,678.70 ms` p95 TTFT (0.137x baseline), 100% exact across all 9 trials.
