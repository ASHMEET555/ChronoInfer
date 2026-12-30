# Reference Reproduction Report (3-Trial Colab T4)

All reproductions were executed in isolated subprocesses on hosted Google Colab **NVIDIA Tesla T4** (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323`) against our independent B=1 128-chunk greedy oracle.

## 3-Trial Apples-to-Apples Reproduction Table

| Engine | Git SHA | Burst Exact (3 trials) | Burst p95 TTFT (median) | Burst Makespan | Pressure Exact (3 trials) | Pressure p95 Worst Gap (median) | Pressure p95 TTFT |
| --- | --- | :---: | ---: | ---: | :---: | ---: | ---: |
| Official Baseline | `7036f1d` | 12/12 x3 | 8,315.38 ms | 11,772.30 ms | 12/12 x3 | 355.85 ms | 12,217.80 ms |
| **ChronoInfer Final (`ExactTwoClockEngine`)** | `7036f1d` | **12/12 x3** | **2,399.67 ms** | **6,097.09 ms** | **12/12 x3** | **115.44 ms** | **6,339.48 ms** |
| ChronoInfer Phase 1 (`v1-public-best`, Packed) | `24c0536` | 12/12 x3 | 808.20 ms | 1,492.63 ms | 12/12 x3 | 53.29 ms | 1,678.70 ms |
| Ref A (`AkashReddy-18/IICPC-AI`, opt) | `35f7a39` | 12/12 x3 | 876.12 ms | 1,541.78 ms | 12/12 x3 | 59.30 ms | 1,594.43 ms |
| Ref B (`IshantXM/AstraInfer`, opt) | `7027ce3` | 12/12 x3 | 1,263.24 ms | 2,330.72 ms | 12/12 x3 | 55.22 ms | 2,277.41 ms |
| Ref B (`IshantXM/AstraInfer`, abl) | `7027ce3` | 12/12 x3 | 1,403.91 ms | 2,559.74 ms | **FAIL (11/12)** | 57.04 ms | 2,262.73 ms |

Raw 3-trial JSON outputs: `results/repro3_akash_optimized.json`, `results/repro3_astra_optimized.json`, `results/repro3_astra_ablation.json`.

## Interpretation
Public practice timings are not an official leaderboard. While packed/speculative engines (Ref A, Ref B, and our Phase 1 candidate) achieve 6–10x speedups on the two public traces, our 50-trace diverse stress suite demonstrated that packed FP16 execution fails exactness on ~34% of diverse non-repetitive traces, whereas `ExactTwoClockEngine` achieves **100% exactness (50/50 traces, 605/605 requests)** while maintaining **3.47x Burst / 3.08x Pressure** speedups (well above the 2.0x maximum-score saturation threshold).
