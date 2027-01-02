# ChronoInfer Session 5 — Final Comparison Across All Sessions & References

## 1. Authoritative 18-Trial Public Benchmark (`results/practice.json`)

Artifact: `results/practice.json` (byte-identical to `results/session_05/final/practice.json`, SHA-256 `E57FD031...EFDD14`) and `results/audit_practice.json` (`5/5` contract checks PASSED).

| Family | Variant | Exact (3 trials) | Median p95 TTFT (ms) | Median p95 Gap (ms) | Median Makespan (ms) | Peak VRAM (MiB) | Speedup | Score (/20) | Guard |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Burst | Baseline | 12/12 × 3 | 8,351.91 | — | 11,847.04 | 3,071.02 | 1.00x | — | — |
| Burst | **Session 5 Optimized** | **12/12 × 3** | **1,603.92** | — | **2,828.00** (`0.239x`) | **4,285.28** | **5.21x** | **20.00** | **PASS** |
| Burst | Session 5 Ablation (no exact GEMV) | 12/12 × 3 | 3,601.56 | — | 6,213.55 (`0.524x`) | 4,303.65 | 2.32x | 20.00 | PASS |
| Pressure | Baseline | 12/12 × 3 | 12,394.42 | 401.33 | 13,831.85 | 3,128.62 | 1.00x | — | — |
| Pressure | **Session 5 Optimized** | **12/12 × 3** | **3,117.09** (`0.251x`) | **98.16** *(t3: 84.59)* | **3,826.42** (`0.277x`) | **4,719.32** | **4.09x** | **20.00** | **PASS** |
| Pressure | Session 5 Ablation (no exact GEMV) | 12/12 × 3 | 6,679.06 | 174.83 | 7,595.47 (`0.549x`) | 4,719.49 | 2.30x | 20.00 | PASS |

---

## 2. Head-to-Head Comparison Across Development Sessions

*(Note: Different sessions were recorded on separate hosted Colab T4 runtimes; compare relative trends and exactness rather than treating cross-session latencies as a single-runtime controlled A/B test.)*

| System | Public Burst TTFT (ms) | Public Press Gap (ms) | Public Press TTFT (ms) | Init Time (s) | Peak VRAM (MiB) | `stress_50` (605 reqs) | 80-Trace Holdout Score (/70) | Fairness Worst TBT (ms) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **Session 1** (`v1-public-best`, `24c0536`) | 808.20 *(repro: 782.35)* | 53.29 *(repro: 58.10)* | 1,821.89 | ~0.4 s | 3,281 | **33/50 (586/605) FAIL** | Fails unseen traces | — |
| **Session 2** (`v2-exact`, `c36e45d`) | 2,399.67 | 115.44 | ~6,500 | ~2.5 s | ~4,950 | 50/50 (605/605) | 69.43/70 *(16-trace S3)* | — |
| **Session 4 Final** (`session-04-final-validation`, `53e9ce5`) | 2,660.19 | 116.90 | 6,563.21 | ~2.5 s | 5,287 | 50/50 (605/605) | 66.25/70 *(80-trace 1-trial)* | 689.4 ms |
| **Session 5 Final (`v5-exact-packed` / `submission-s5-final`)** | **1,603.92 (5.21x)** | **98.16 (4.09x)** | **3,117.09 (3.98x)** | **~10.7 s** | **4,719** | **50/50 (605/605)** | **70.00 / 70.00 (80/80 × 3 trials)** | **142.2 ms** |

---

## 3. Fresh 80-Trace × 3-Trial Official-Envelope Holdout (`seed=50505`)

Artifact: `results/session_05/holdout/holdout_80_3trial_full.json` (240 timed optimized replays + 240 timed baseline replays + 80 oracle replays = 560 replays on Tesla T4).

- **Exact Traces (all 3 trials):** **80 / 80 (100.00%)** -> **30.0000 / 30.00**
- **Guard Failures:** **0 / 80**
- **Burst (40 traces × 3 trials):** mean speedup **3.352x** (`2.24x–5.52x`) -> **20.0000 / 20.00**
- **Pressure (40 traces × 3 trials):** mean speedup **4.316x** (`3.37x–5.38x`) -> **20.0000 / 20.00**
- **Local Official-Formula Score (`20 * min(1, base / (2 * opt))`):** **70.0000 / 70.0000** *(local holdout, not hidden judge)*

---

## 4. Scheduler Fairness Comparison (Session 4 vs Session 5)

Artifact: `results/session_05/numerical_audit/scheduler_fairness.json`.

| Adversarial Scenario | Session 4 Worst TBT (After Fix) | Session 5 Worst TBT | Improvement |
|---|---:|---:|---:|
| `eight_active_decode_slots` (8/8 exact) | 440.7 ms | **104.6 ms** | **4.2x better** |
| `continuous_prefill_starvation` (16/16 exact) | 689.4 ms | **97.2 ms** | **7.1x better** |
| `sustained_24_queue_pressure` (24/24 exact) | 676.2 ms | **142.2 ms** | **4.8x better** |
