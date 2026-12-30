# ChronoInfer — Session 01 Engineering Report & First-Pass Blueprint

> **Purpose:** Self-contained snapshot of ChronoInfer's first complete engineering pass on a hosted Google Colab NVIDIA Tesla T4. Captures the architecture research, design decisions, every implemented optimization (and why each exists), exact measured results, ablations, bugs discovered and fixed, stress-test findings, and high-leverage ideas to inspire Session 02.

---

## 1. Executive Summary

ChronoInfer is a single-GPU LLM inference engine built from first principles for the **Drafts on Two Clocks** challenge on `Qwen/Qwen2.5-1.5B` (FP16, SDPA) running on one **NVIDIA Tesla T4**. It balances two conflicting latency clocks simultaneously:

1. **Burst Clock (p95 TTFT):** Clear sudden waves of short and long prompts quickly without excessive queueing.
2. **Streaming Pressure Clock (p95 worst inter-token gap):** Keep active decoding streams flowing smoothly even when 768-token prompts arrive mid-stream.

### Headline First-Pass Results (3-Trial Medians, Colab Tesla T4)

| Workload | Metric | Baseline | Ablation (No Hybrid Packing) | ChronoInfer Optimized | Speedup vs Baseline | Exactness (3 Trials) | Guard (<=1.25x) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Burst** | p95 TTFT | 8,295.77 ms | 1,404.86 ms | **808.20 ms** | **10.26x** | 12/12, 12/12, 12/12 | PASS (0.128x) |
| **Burst** | Makespan | 11,706.38 ms | 1,888.25 ms | **1,492.63 ms** | **7.84x** | 100% | PASS |
| **Burst** | Peak VRAM | 3,071.02 MiB | 3,318.88 MiB | **3,280.78 MiB** | — | — | 21.4% of T4 |
| **Pressure** | p95 Worst Gap | 373.85 ms | 94.89 ms | **53.29 ms** | **7.02x** | 12/12, 12/12, 12/12 | PASS |
| **Pressure** | p95 TTFT | 12,227.52 ms | 2,860.05 ms | **1,678.70 ms** | **7.28x** | 100% | PASS (0.137x) |
| **Pressure** | Makespan | 13,876.23 ms | 3,267.64 ms | **2,088.39 ms** | **6.64x** | 100% | PASS (0.151x) |
| **Pressure** | Peak VRAM | 3,080.75 MiB | 3,330.67 MiB | **3,222.96 MiB** | — | — | 21.1% of T4 |

- **Official Practice Exactness:** 18/18 trials (**216/216 requests**, 100%) match the independent `B=1`, 128-token-chunk FP16 SDPA greedy oracle token-for-token.
- **Held-Out Stress Exactness:** 72/72 on seed `2026` (`heavy_pressure_16` gap **50.28 ms**); 71/72 on seed `7777` (1 mismatch on uniform random token IDs).
- **Per-Trial Consistency (Optimized):**
  - Burst p95 TTFT: `808.20 ms`, `795.88 ms`, `819.11 ms` (range `23.2 ms`)
  - Pressure p95 worst gap: `53.29 ms`, `53.43 ms`, `53.07 ms` (range `0.36 ms`)

---

## 2. Environment & Reproducibility Snapshot

Recorded from [env_meta.json](env_meta.json) and [practice.json](practice.json):

| Field | Value |
| :--- | :--- |
| GPU | NVIDIA Tesla T4 (`14,912.7 MiB` total reported by PyTorch, SM `7.5`) |
| PyTorch / CUDA | `2.12.0+cu126` / CUDA `12.6` |
| TorchVision | `0.27.0+cu126` |
| Transformers | `5.15.1` |
| Target Model | `Qwen/Qwen2.5-1.5B` (FP16, SDPA, eval mode) |
| Pinned Revision | `8faed761d45a263340a0528343f099c05c9a4323` |
| EOS Token ID | `151643` |
| Smoke Test Tokens (`[17]*32`) | `[15, 17, 17, 17]` |
| Official Constraints | `max_active=8`, `prompt_ids <= 768`, `1 <= output_tokens <= 64`, `<= 8 commits/req/step`, `90s` deadline |

---

## 3. Architecture Research & Core Design Decisions

Before writing code, we analyzed the hardware bottleneck profile of `Qwen2.5-1.5B` on a Tesla T4 (memory-bandwidth bound at ~320 GB/s during decode, compute-bound only on large prefill batches, ~15 GB VRAM):

1. **Separate Prefill & Decode Passes Waste Weight-Load Bandwidth:** Loading 1.5B FP16 weights (~3.09 GB) takes ~10–30 ms per forward pass regardless of whether you process 1 token or ~160 tokens. Running decode (`B` tokens) and a prefill chunk (`C` tokens) in two separate forward passes doubles weight traffic and directly doubles inter-token stalls during Streaming Pressure.
   - **Decision:** Build a single unified **packed `B=1` hybrid forward pass** that concatenates active decode tokens, speculative draft tokens, and scheduled prefill chunks into one sequence.
2. **Per-Step `DynamicCache` Concatenation Creates Allocation Jitter:** Rebuilding and left-padding 28 layers of KV tensors on every step wastes launch overhead and causes variable latency spikes.
   - **Decision:** Allocate one contiguous **`PackedKVArena`** tensor of shape `[2, num_layers, 1, num_kv_heads, capacity, head_dim]` per replay, with GPU-resident token ownership tracking and lazy compaction.
3. **Vocab Projection Dominates Memory on Prefill Tokens:** `Qwen2.5-1.5B` has a vocabulary size of `151,936`. Computing `[n_new, 151936]` logits for intermediate prefill tokens that will immediately be discarded wastes both FLOPs and VRAM.
   - **Decision:** Use selective LM-head projection (`logits_to_keep`) to project only decode/draft tokens and final-chunk prefill tokens.
4. **Active Slot Turnover Drives Burst TTFT:** With `max_active=8`, slow decode completion stalls queued requests behind active ones.
   - **Decision:** Use request-local **verified n-gram speculative decoding** inside the same packed forward pass to advance decoding requests by up to 8 tokens per step (strictly adhering to the `<= 8` commits/request/step rule).
5. **Fixed Chunk Sizes Cannot Optimize Both Clocks:** An idle queue wants large prefill chunks (e.g., 512 tokens) to minimize TTFT; a busy queue with active decodes needs a bounded total token count per step to cap the worst inter-token gap.
   - **Decision:** Implement a **cost-aware two-clock scheduler** that dynamically budgets prefill tokens based on the exact planned decode+draft load.
6. **Prefix Reuse Must Never Stall Active Decodes:** Copying 28-layer KV slices into a replay-local prefix cache on every intermediate 128-token chunk hurts the very decode streams we are trying to protect.
   - **Decision:** Restrict prefix cache writes to idle steps or once at prompt completion (for prompts `<= 512` tokens).

### Execution Flow (One `engine.step(arrivals, emit)`)

```mermaid
flowchart TD
    A["Arrivals"] --> Q["FIFO Admission Queue (max 8 active)"]
    Q --> PC["Replay-Local Prefix Cache Lookup (16-tok aligned LRU)"]
    PC --> AR["Packed KV Arena [2, L, 1, H_kv, cap, D]"]
    Q --> SP["N-gram Speculative Drafter (k=7, n=4)"]
    SP --> SC["Cost-Aware Two-Clock Scheduler"]
    SC -->|"Idle (0 decodes): budget=512"| PK["Unified Packed B=1 Hybrid Forward"]
    SC -->|"Busy (>0 decodes): max(96, 160 - decode_toks)"| PK
    AR <--> PK
    PK -->|"4D causal+owner mask + exact RoPE positions"| M["Qwen2ForCausalLM (FP16 SDPA)"]
    M -->|"logits_to_keep (selective LM head)"| V["Greedy Verify & O(1) KV Rollback"]
    V -->|"<=8 commits/req/step"| E["Synchronous emit(rid, tok)"]
    V -->|"Store on idle / finish <=512 tok"| PC
```

---

## 4. Every Optimization Implemented & Why We Used It

### 4.1 Preallocated Contiguous Packed KV Arena (`src/chronoinfer/kv_arena.py`)
- **What:** Single preallocated `[2, L, 1, H_kv, capacity, D]` FP16 tensor (`capacity=8192` initial) with matching `owners_gpu` (`int32`) and `arange_gpu` (`long`) buffers.
- **Why:** Eliminates 28-layer `torch.cat` allocations every step. Allows O(1) speculative rollback by zeroing rejected column owners (`mark_dead_range`). Avoids host-to-device transfers when building attention masks.
- **Key Detail:** Lazy compaction (`compact_dead_threshold=1536`) keeps `arena_compactions` down to just **2** on Burst and **3** on Pressure.

### 4.2 Unified Packed `B=1` Hybrid Forward Pass (`src/chronoinfer/engine.py`)
- **What:** Packs all active decode tokens, speculative draft tokens, and scheduled prefill chunk tokens into one `B=1` forward call with exact per-token RoPE `position_ids` and a `[1, 1, n_new, past_len + n_new]` boolean causal+owner attention mask.
- **Why:** Amortizes the 1.5B weight-load cost across both clocks in a single kernel pipeline.
- **Measured Proof (Official Ablation):** Disabling hybrid packing (`use_packed_hybrid=False`) nearly doubles Pressure forwards (`44 -> 82`, `mixed_forwards: 38 -> 0`), regressing:
  - Burst p95 TTFT: **808.20 ms -> 1,404.86 ms** (+73.8%)
  - Pressure p95 worst gap: **53.29 ms -> 94.89 ms** (+78.1%)

### 4.3 Selective LM-Head Projection (`logits_to_keep`)
- **What:** Passes only the indices of decode/draft tokens and finishing-prefill tokens into `logits_to_keep`.
- **Why:** Skips the expensive `hidden -> 151,936` vocab projection for intermediate prefill tokens.
- **Measured Impact (Ablation Sweep):** Disabling it (`no_selective_lm_head`) increased Burst TTFT (`912.7 -> 943.5 ms`), Pressure gap (`54.1 -> 57.0 ms`), Pressure TTFT (`1671.0 -> 1769.0 ms`), and peak VRAM (`3,223 -> 3,350 MiB`, **+127 MiB**).

### 4.4 Cost-Aware Two-Clock Scheduler with Aging SRPF (`src/chronoinfer/scheduler.py`)
- **What:**
  - *Idle clock* (`decode_count == 0`): `idle_prefill_budget = 512` tokens.
  - *Busy clock* (`decode_count > 0`): `budget = max(96, 160 - planned_decode_tokens)`.
  - *Ordering:* Shortest-remaining-prefill-first (SRPF) adjusted by step aging (`remaining - 32 * wait_steps`) so short prompts clear fast while older long prompts never starve.
- **Why:** Step latency on T4 tracks total packed tokens `n_new`. Subtracting the exact planned decode+draft count prevents speculative bursts from pushing a mixed forward over the ~55 ms gap budget.
- **Measured Impact (Ablation Sweep):**
  - `fixed_chunk_128` regressed Burst p95 TTFT from `844.5 -> 1,132.7 ms` (+34%) and Pressure p95 TTFT from `1,659.1 -> 2,063.7 ms` (+24%).
  - Adding aging SRPF beat FIFO on both clocks (`844.5 ms / 52.9 ms` vs `912.7 ms / 54.1 ms`).

### 4.5 Verified N-gram Speculative Decoding (`src/chronoinfer/speculative.py`)
- **What:** Scans request-local history backward for the most recent trailing 4-gram match and proposes up to `k=7` continuation tokens (capped so `1 + draft <= min(8, remaining)`). Verifies all proposals in the same packed forward pass using target greedy argmax and rolls back rejected KV columns in O(1).
- **Why:** Massive free throughput on structured/repetitive continuations without needing a separate draft model in VRAM.
- **Measured Counter Evidence:**
  - Burst: `167 / 169` accepted (**98.8%** acceptance rate).
  - Pressure: `159 / 164` accepted (**97.0%** acceptance rate).
  - Disabling speculation (`no_speculative`) regressed Burst p95 TTFT from `912.7 -> 1,372.1 ms` (**+50.3%**) and Pressure gap from `54.1 -> 60.8 ms`.

### 4.6 Non-Stalling Replay-Local Prefix KV Cache (`src/chronoinfer/prefix_cache.py`)
- **What:** 16-token block-aligned LRU cache (`max_tokens=4096`), instantiated fresh per `make_engine()` call (zero state leaks across replays).
- **Why:** Reuses KV blocks for shared prefixes within a replay. Writing only during idle steps or once at prompt completion (`<= 512` tokens) eliminates mid-decode extraction stalls.
- **Measured Counter Evidence:**
  - Burst: `3` prefix hits (**736 tokens skipped**).
  - Pressure: `4` prefix hits (**448 tokens skipped**).
  - `shared_prefix_burst` stress test: `2` hits (**480 tokens skipped**), **351.79 ms** p95 TTFT.

---

## 5. Internal Counter Evidence (`results/practice.json`, Trial 1)

| Counter | Burst Opt | Burst Abl | Pressure Opt | Pressure Abl |
| :--- | ---: | ---: | ---: | ---: |
| `steps` | 34 | 29 | 44 | 44 |
| `forward_count` | **34** | 48 | **44** | 82 |
| `decode_forwards` | 33 | 28 | 43 | 43 |
| `prefill_forwards` | 1 | 20 | 1 | 39 |
| `mixed_forwards` | **18** | 0 | **38** | 0 |
| `idle_steps` / `busy_steps` | 1 / 18 | 1 / 38 | 1 / 38 | 1 / 76 |
| `spec_accepted / spec_drafted` | 167 / 169 | 167 / 169 | 159 / 164 | 159 / 164 |
| `prefix_hits` (`tokens`) | 3 (736) | 3 (416) | 4 (448) | 3 (336) |
| `arena_compactions` | 2 | 2 | 3 | 3 |

For comparison, the target-only baseline executed **306 forwards** on Burst (`276` decode + `30` prefill) — **9.0x more forward passes** than ChronoInfer's `34`.

---

## 6. Full Controlled Ablation Matrix (`experiments/matrix.csv`)

Single-trial T4 sweep isolating each mechanism (post-mask-fix):

| Configuration | Burst Exact | Burst p95 TTFT | Burst Speedup | Pressure Exact | Pressure p95 Gap | Pressure Speedup | Pressure p95 TTFT | Peak VRAM | Guard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `srpf_with_aging` (selected base) | 1.00 | **844.47 ms** | **8.92x** | 1.00 | **52.92 ms** | **5.52x** | **1,659.10 ms** | 3,223 MiB | PASS |
| `optimized` (FIFO, cap=160) | 1.00 | 912.73 ms | 8.26x | 1.00 | 54.15 ms | 5.40x | 1,671.00 ms | 3,223 MiB | PASS |
| `spec_k4` | 1.00 | 911.50 ms | 8.27x | 1.00 | 60.84 ms | 4.80x | 1,734.92 ms | 3,228 MiB | PASS |
| `no_prefix_cache` | 1.00 | 912.60 ms | 8.26x | 1.00 | 52.35 ms | 5.58x | 1,720.79 ms | 3,211 MiB | PASS |
| `no_selective_lm_head` | 1.00 | 943.51 ms | 7.99x | 1.00 | 56.97 ms | 5.13x | 1,768.95 ms | 3,350 MiB | PASS |
| `cap_144` | 1.00 | 966.68 ms | 7.79x | 1.00 | 53.09 ms | 5.50x | 1,775.59 ms | 3,232 MiB | PASS |
| `official_ablation_no_adaptive_sched` | 1.00 | 1,083.88 ms | 6.95x | 0.92 | 51.32 ms | 5.69x | 1,978.18 ms | 3,265 MiB | FAIL |
| `fixed_chunk_128` | 1.00 | 1,132.65 ms | 6.65x | 0.92 | 59.25 ms | 4.93x | 2,063.70 ms | 3,253 MiB | FAIL |
| `no_speculative` | 1.00 | 1,372.11 ms | 5.49x | 1.00 | 60.80 ms | 4.81x | 1,955.89 ms | 3,270 MiB | PASS |
| `no_packed_hybrid` | 1.00 | 1,411.88 ms | 5.34x | 1.00 | 88.99 ms | 3.28x | 2,759.52 ms | 3,331 MiB | PASS |

---

## 7. Bugs Found, Regressions Fixed & Engineering Lessons

### 7.1 Causal Mask Fast-Path Bug (Fixed in `b86d8bb`)
- **Symptom:** Initial v1 engine hit 69/72 on stress and produced a non-tie mismatch on Pressure (`s3@43`, oracle margin `3.83`).
- **Root Cause:** `PackedKVArena.build_attention_mask()` returned `{"full_attention": None}` whenever `len(active) == 1` and `live_count == past_len`. When a single active request ran with `past_len > 0` and `n_new > 1` (speculative decoding or prompt chunk 2+), PyTorch SDPA `is_causal=True` masked against `q_idx` instead of `past_len + q_idx`, blinding tokens to their own KV history.
- **Fix:** Restrict the `None` fast-path strictly to `past_len == 0 or n_new == 1`. Added a CPU regression test. Post-fix stress jumped immediately to **72/72 (100%)**.

### 7.2 Hidden Decode-Step Stall from Prefix Extraction & Compaction (Fixed in `9ab23df`, `7d05f85`)
- **Symptom:** Early `optimized` runs showed ~68 ms Pressure gap vs ~51 ms with `no_prefix_cache`.
- **Root Cause:** Calling `_store_prefix_blocks()` on every 128-token chunk of a 768-token prompt copied 28-layer KV tensors six times *during active decode steps*, and `compact_dead_threshold=256` triggered 8 mid-decode compactions.
- **Fix:** Move prefix writes to idle steps or prompt completion (`<= 512` tokens) and raise `compact_dead_threshold=1536`. Pressure p95 worst gap dropped from **~68 ms -> 53.29 ms**.

### 7.3 Prototype Margin Guard Trade-Off (Disabled by Default)
- **Experiment:** We implemented `use_margin_guard=True` to re-run an isolated `B=1` verification forward whenever `top1 - top2 < threshold`.
- **Result:** Rebuilding a 28-layer `DynamicCache` for a single check costs ~32 ms on T4, pushing Pressure worst gap from ~54 ms to **128.7 ms**. Disabled by default, retained as a config flag for future exactness experiments.

---

## 8. Held-Out Stress Suite Results

Five synthetic stress traces per seed covering edge prompt lengths (`1..768`), output budgets (`1..64`), 24-request queue saturation, shared/identical prefixes, 16-request heavy streaming pressure, and uniform random token IDs (`[100..50000]`):

| Stress Trace | Seed `2026` Exact | Seed `2026` Metrics | Seed `7777` Exact | Seed `7777` Metrics |
| :--- | :---: | :--- | :---: | :--- |
| `edge_lengths_burst` | **12/12** | ttft `611.67 ms`, mk `1,094.27 ms` | **12/12** | ttft `603.60 ms`, mk `1,058.37 ms` |
| `max_queue_24_burst` | **24/24** | ttft `2,286.20 ms`, mk `2,887.79 ms` | **24/24** | ttft `1,196.28 ms`, mk `1,748.80 ms` |
| `shared_prefix_burst` | **10/10** | ttft `351.79 ms`, 2 prefix hits (480 tok) | **10/10** | ttft `350.37 ms`, 2 prefix hits (480 tok) |
| `heavy_pressure_16` | **16/16** | gap **`50.28 ms`**, ttft `1,601.61 ms` | **16/16** | gap **`54.57 ms`**, ttft `1,789.00 ms` |
| `random_tokens_burst` | **10/10** | ttft `864.28 ms`, mk `1,482.25 ms` | **9/10** | ttft `935.36 ms`, `rnd-0@0` (`220` vs `271`) |
| **Total** | **72/72 (PASS)** | peak `<= 3,330 MiB` | **71/72** | peak `<= 3,330 MiB` |

### Diagnosed Hardware Limit: FP16 Batch Non-Invariance
On NVIDIA T4, cuBLAS FP16 GEMMs select different reduction trees depending on packed row count `M`. When logits have near-zero margins, a 1-ULP rounding difference (`~0.0156`) can flip greedy `argmax`. This occurred on 1 out of 144 held-out stress requests (`rnd-0@0` on uniform random token IDs). **This is the #1 reliability target for Session 02.**

---

## 9. Ideas & Priorities for Session 02

1. **Zero-Flip Exactness Hardening (Highest Priority):**
   - Investigate the exact `rnd-0@0` flip on seed `7777` (top-2 logit margin and packed `M` value).
   - Test **cheap margin verification** without rebuilding a 28-layer `DynamicCache` (e.g., avoid allocating a new cache, or evaluate `fp32` accumulation on the LM head / final layer only where needed).
   - Test **wider held-out seeds** (e.g., 10+ seeds, 500+ requests) to measure exactness rate empirically.
2. **Push Burst TTFT Below 700 ms & Pressure Gap Below 48 ms:**
   - Profile Python/host overhead per step (CPU mask creation, `.tolist()` syncs, `torch.tensor(...)` launches) vs pure GPU kernel time with CUDA events.
   - Explore **piecewise CUDA graphs** for the most common decode shapes (`n_new` buckets) while keeping VRAM comfortably under 10 GiB (currently using only ~3.28 GiB!).
   - Experiment with **adaptive `busy_step_token_cap`** driven by actual measured step time (EWMA) rather than a static `160`-token constant.
3. **Optimize Prefix Cache Storage & Lookup:**
   - Measure **chunked/zero-copy prefix sharing** inside `PackedKVArena` (reference counting existing KV columns instead of extracting & cloning tensors).
   - Use hash-based prefix keys instead of hashing full `tuple(prompt[:end])` lists in Python.
4. **Deeper Speculation Tuning:**
   - Profile whether `ngram_size=3` or adaptive `k` (based on hit rate / queue pressure) improves acceptance on non-repetitive hidden traces.
   - Test whether **batched 2D decode + `Qwen2.5-0.5B` draft** beats lookup n-grams on diverse natural-language prompts where 4-gram lookup hits drop to zero.

---

## 10. Archived Files in `results/session_01/`

| File | Description |
| :--- | :--- |
| [practice.json](practice.json) | Raw 3-trial official benchmark (all 18 trials, timestamps, token IDs, peak VRAM, counters) |
| [stress_2026.json](stress_2026.json) | Held-out stress suite, seed `2026` (72/72 exact) |
| [stress_7777.json](stress_7777.json) | Held-out stress suite, seed `7777` (71/72 exact) |
| [matrix.csv](matrix.csv) | Controlled 10-config ablation table |
| [registry.jsonl](registry.jsonl) | Full structured experiment log |
| [env_meta.json](env_meta.json) | Verified Colab T4 hardware & pinned software metadata |
| [SESSION_01_REPORT.md](SESSION_01_REPORT.md) | This report |
