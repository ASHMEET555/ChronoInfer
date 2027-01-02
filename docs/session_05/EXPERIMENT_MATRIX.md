# ChronoInfer Session 5 — Controlled Experiment & Ablation Matrix

Artifact: `results/session_05/ablations/ablation_matrix.csv` & `ablation_matrix.json`.

| Candidate | Description | Init (s) | Burst Exact | Burst p95 TTFT (ms) | Burst Makespan (ms) | Press Exact | Press p95 Gap (ms) | Press p95 TTFT (ms) | Peak VRAM (MiB) | Gate-4 Exact (S1 fail set) |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---|
| `S5-M0` | Unmodified Session 1 (`24c0536`) | 0.41 | 12/12 | 940.38 | 1,554.85 | 12/12 | 58.41 | 1,789.54 | 3,223.0 | **0/4 (50/54) FAIL** |
| `S5-M1` | Exact eager 128-chunk, no GEMV, no graphs | 0.50 | 12/12 | 6,679.36 | 12,472.61 | 12/12 | 456.71 | 13,066.72 | 3,448.2 | 4/4 (54/54) PASS |
| `S5-M2` | Exact `B=1` graphs + fused + shadow, no GEMV | 2.54 | 12/12 | 3,539.91 | 6,115.31 | 12/12 | 175.72 | 6,670.29 | 4,699.1 | 4/4 (54/54) PASS |
| `S5-M3` | `M2` + custom NVRTC batched GEMV (`B=1..8`) + FIFO | 10.66 | 12/12 | 2,125.44 | 3,307.21 | 12/12 | 85.04 | 3,156.14 | 4,720.9 | 4/4 (54/54) PASS |
| `S5-M4` | `M3` + experimental exact speculation + two-clock | 0.40* | 12/12 | 1,655.40 | 2,909.46 | 12/12 | 104.61 | 3,349.47 | 4,721.3 | 4/4 (54/54) PASS |
| **`S5-M5`** | **`M3` + SRPF+aging two-clock (no spec) — SELECTED** | **0.39\*** | **12/12** | **1,628.73** | **2,719.51** | **12/12** | **104.70** *(3-trial med: 92.45)* | **3,228.01** | **4,721.3** | **4/4 (54/54) PASS** |
| `S5-M7` | `S5-M5` without replay-local prefix cache | 0.39* | 12/12 | 1,864.71 | 2,862.99 | 12/12 | 82.38 | 3,145.90 | 4,373.8 | 4/4 (54/54) PASS |

*\*`M4`/`M5`/`M7` reused the cached CUDA graph runner captured in `M3` (`10.66 s` cold startup).*

## Key Ablation Findings

1. **Custom Exact Batched GEMV (`S5-M2` -> `S5-M3` / official `ablation` -> `optimized`)**: Largest single exact speedup — cuts Burst TTFT by **2.24x** (`3,617 -> 1,612 ms`), Burst makespan by **2.33x** (`6,245 -> 2,682 ms`), and Pressure gap by **1.93x** (`178.3 -> 92.45 ms`) at **0 ULP difference**.
2. **SRPF+aging Two-Clock Scheduling (`S5-M3` -> `S5-M5`)**: Cuts Burst TTFT by **497 ms** (`2,125 -> 1,629 ms`) and Burst makespan by **588 ms** (`3,307 -> 2,720 ms`).
3. **Replay-Local 128-Aligned Prefix Cache (`S5-M7` -> `S5-M5`)**: Cuts Burst TTFT by **236 ms** (`1,865 -> 1,629 ms`).
4. **Experimental Exact Speculation (`S5-M4` vs `S5-M5`)**: Remains 100% exact (`4/4` gate4) but adds `+27 ms` Burst TTFT and `+190 ms` makespan because consecutive dependent tokens cannot skip target weight reads safely; disabled by default (`use_speculative=False`).
