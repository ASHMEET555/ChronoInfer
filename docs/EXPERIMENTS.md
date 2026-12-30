# Phase 1 & Phase 2 Experiments, Numerical Analysis & Stress Results

All GPU measurements were collected on hosted Google Colab **NVIDIA Tesla T4** runtimes (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323`, FP16 SDPA).

## 1. Root-Cause Diagnosis of `stress_7777` `rnd-0@0` (`results/diagnose_rnd0.json`)

Reproducing `seed=7777` `random_tokens_burst` `rnd-0` (`prompt_len=128`, `got=220` vs oracle `want=271`) across 8 execution paths revealed:
- **Oracle (`chunk=128`, isolated `attention_mask=None`)**: `logit[271] = 11.61719`, `logit[220] = 11.60938`, **margin = `0.007812` (literally 1 FP16 ULP)**.
- **Isolated `PackedKVArena` (`M=128`, `attention_mask=None`)**: **EXACT (`271`)**.
- **Packed `M=128` with explicit 4D mask OR `M > 128` (`129, 132, 144, 160, 192, 256`)**: `logit[271]` rounded down by 1 ULP to `11.60938`, creating a `0.00000` tie with `220` (`11.60938`), which lowest-ID tie-breaking resolved to `220`.
- **Conclusion**: Two distinct FP16 non-invariance effects caused the flip: (1) SDPA kernel dispatch changing between native causal (`attention_mask=None`) and masked 4D SDPA, and (2) cuBLAS GEMM reduction order changing with packed row count `M`.

## 2. Phase 3 Safeguard Comparison on Packed Hybrid (`results/guard_comparison.json`)

| Configuration | Burst Exact & p95 TTFT | Pressure Exact & p95 Gap | `rnd7777` Exact | Guard Triggers / Flips / Overhead |
| --- | --- | --- | ---: | --- |
| `aggressive_v1` | 12/12 (`724.5 ms`) | 12/12 (`52.6 ms`) | 9/10 FAIL | `0 / 0 / 0 ms` |
| `prefill_guard_005` | 12/12 (`729.2 ms`) | 12/12 (`63.0 ms`) | **10/10 PASS** | `pf=1/1` on rnd7777 |
| `prefill_guard_008` | 12/12 (`732.1 ms`) | 12/12 (`54.2 ms`) | **10/10 PASS** | `1 / 0 / 41 ms` (Press) |
| `decode_guard_fast_004` | 12/12 (`829.5 ms`) | 12/12 (`124.8 ms`) | 9/10 FAIL | `8 / 0 / 365 ms` (Press) |
| `prefill_decode_spec_fast_004` | 12/12 (`843.8 ms`) | 12/12 (`110.9 ms`) | **10/10 PASS** | `8 / 0 / 289 ms` (Press) |
| `prefill_decode_spec_fast_006` | 12/12 (`890.8 ms`) | 11/12 (`157.7 ms`) | **10/10 PASS** | `9 / 1 / 436 ms` (Press) |
| `prefill_decode_full_oracle_003` | 12/12 (`2,322.6 ms`) | 12/12 (`1,276.2 ms`) | **10/10 PASS** | `7 / 0 / 3,671 ms` (Press) |

## 3. Expanded 50-Trace Diverse Stress Suite (`seed=9001`, 605 Requests)

Across 10 workload categories (prose, source code, math, multilingual, uniform random tokens, shared/near-matching prefixes, edge bounds `1..768` & `1..64`, 24-request queues, EOS-in-prompt, standard & varied-steady Pressure):

| Engine / Configuration | Exact Traces | Exact Requests | Worst Burst TTFT | Worst Pressure Gap | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `aggressive_v1` (Packed Hybrid) | 33 / 50 (66.0%) | 586 / 605 (96.86%) | 1,859.6 ms | 59.9 ms | High hidden-trace risk |
| `prefill_guard_008` | 31 / 50 (62.0%) | 585 / 605 (96.69%) | 2,174.0 ms | 266.6 ms | Prefill-only insufficient |
| `prefill_decode_spec_fast_0035` | 33 / 50 (66.0%) | 585 / 605 (96.69%) | 2,762.9 ms | 264.4 ms | Fast B=1 uses drifted packed KV |
| **`ExactTwoClockEngine` (Final)** | **50 / 50 (100.0%)** | **605 / 605 (100.0%)** | **—** | **—** | **Selected final candidate** |

Why margin guards failed to reach 100% on packed hybrid: (1) packed prefill introduces 1-ULP KV drift that `fast_b1` inherits during decode verification (`t00_natural_burst-r5@13`, oracle margin `0.01562`), and (2) `full_oracle` decode replay costs ~500 ms/trigger, blowing Pressure gap to `1,276 ms`.

## 4. Final Candidate vs Phase 1 Candidate (`results/practice.json` vs `results/session_01/practice.json`)

| Metric | Phase 1 (`24c0536`, Packed Hybrid) | Phase 2 (`ExactTwoClockEngine`, Final) | Official Saturation Threshold |
| --- | ---: | ---: | ---: |
| Public Burst p95 TTFT | 808.20 ms (10.26x) | **2,399.67 ms (3.47x)** | <= 4,157.69 ms (2.0x -> 20/20) |
| Public Pressure p95 Worst Gap | 53.29 ms (7.02x) | **115.44 ms (3.08x)** | <= 177.93 ms (2.0x -> 20/20) |
| Public Exactness (18 trials) | 216/216 (100%) | **216/216 (100%)** | 100% required |
| 50-Trace Diverse Stress Exactness | 33/50 traces (586/605) | **50/50 traces (605/605 = 100%)** | Crucial for 8 hidden traces |
| Peak VRAM (Burst / Pressure) | 3,281 / 3,223 MiB | **3,164 / 3,470 MiB** | <= 15,360 MiB |
| Live Mini-Trace (`results/live_mini_trace.json`) | — | **4/4 Burst (528 ms), 6/6 Press (131 ms gap)** | 5/5 live check |
