# ChronoInfer Session 5 — Technical Evidence Summary

All numbers below are genuine measured T4 results (`Tesla T4`, `torch==2.12.0+cu126`, `transformers==5.15.1`, `triton==3.7.0`, `Qwen/Qwen2.5-1.5B` @ `8faed761d45a263340a0528343f099c05c9a4323`, FP16 SDPA) archived in `results/practice.json` and `results/session_05/`. For the full participant-report evidence pack, see [`docs/SUBMISSION_EVIDENCE.md`](../SUBMISSION_EVIDENCE.md).

1. **Phase A — Session 1 (`24c0536`) Reproduction:**
   - Public Burst: `782.35 ms` (`9.62x`, makespan `1,448.73 ms`, peak `3,280.8 MiB`) vs original `808.20 ms`.
   - Public Pressure: `58.10 ms` gap (`6.24x`, TTFT `1,821.89 ms`, peak `3,223.0 MiB`) vs original `53.29 ms`.
   - Stress exactness failure reproduced: `6/10` on first 10 `stress_50` traces (`0/4` on gate-4 failing traces: `t00_natural_burst 5/6`, `t02_math_burst 12/13`, `t06_edge_bounds_burst 10/11`, `t07_max_queue_24_burst 23/24`).
2. **Phase C — Custom NVRTC CUDA Multi-Row FP16 GEMV (`src/chronoinfer/exact_gemv.py`, `results/session_05/kernel_validation/gemv_validation.json`):**
   - `56/56` `(projection × B=2..8)` bitwise identical (`0.0` max abs diff, `0` FP16 ULP diff) against `F.linear([1, 1, K])`.
   - `B=8` kernel speedups: `down_proj` **6.33x**, `up_proj` **5.27x**, `lm_head` **4.58x**, `gate_proj` **4.20x**, `o_proj` **3.18x**, `q_proj` **3.04x**, `v_proj` **2.33x**, `k_proj` **2.26x**.
3. **Phase G — Controlled Ablation (`results/session_05/ablations/ablation_matrix.csv`):**
   - Isolates exact eager (`S5-M1`), `B=1` graphs (`S5-M2`), custom batched GEMV (`S5-M3`), exact speculation (`S5-M4`), SRPF+aging two-clock (`S5-M5`), and prefix cache (`S5-M7`).
4. **Phase H — Full Validation:**
   - **18-trial Official Public (`results/practice.json`, `results/audit_practice.json`):** 5/5 contract checks PASS; Burst **`1,603.92 ms` (`5.21x`, `20.00/20`)**, Pressure **`98.16 ms` (`4.09x`, `20.00/20`)**, Burst makespan `2,828.00 ms` (`0.239x`), Pressure TTFT `3,117.09 ms` (`0.251x`), Pressure makespan `3,826.42 ms` (`0.277x`), peak `4,285.28–4,719.32 MiB`.
   - **Official Ablation (`use_exact_batched_gemv=False`):** Burst `3,601.56 ms` (`2.32x`), Pressure `174.83 ms` (`2.30x`).
   - **605-request Regression (`results/session_05/regression/stress_50.json`, `seed_7777_rnd0.json`):** **50/50 traces (605/605 requests)** + **8/8 `seed=7777`** = **100.00% exact**.
   - **Fresh 80-Trace × 3-Trial Holdout (`results/session_05/holdout/holdout_80_3trial_full.json`, `seed=50505`):** **80/80 traces (240/240 trials exact)**, **0 guard failures**, Burst **`3.352x` (`20.00/20`)**, Pressure **`4.316x` (`20.00/20`)**, **Local Official-Formula Score: `70.0000 / 70.0000`**.
   - **Scheduler Fairness (`results/session_05/numerical_audit/scheduler_fairness.json`):** Worst-case TBT `97.2–142.2 ms` across 8-slot, continuous-prefill starvation, and 24-queue scenarios (`4.2x–7.1x` better than Session 4).
   - **Live Mini-Traces (`results/session_05/final/live_mini_trace.json`):** `mini_burst` `4/4` (`597.48 ms`), `mini_pressure` `6/6` (`89.18 ms` gap).
