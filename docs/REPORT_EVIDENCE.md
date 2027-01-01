# Session 4 final validation — measurement evidence

This is a factual evidence index, not the participant-authored report. Use the organizer's outline in [problem-statement.md](../problem-statement.md). The participant must write the technical narrative and interpretation personally.

## Public practice (Colab Tesla T4, three trials per variant per family)

| Workload | Variant | Exact | p95 TTFT (ms) | p95 worst gap (ms) | Makespan (ms) | Peak allocated MiB | Primary speedup | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| burst | baseline | 12/12 x 3 | 8122.11 | — | 11661.50 | 3071.02 | 1.00x | — |
| burst | optimized | 12/12 x 3 | 2660.19 | — | 6049.73 | 4148.72 | 3.05x | PASS |
| burst | ablation | 12/12 x 3 | 4012.60 | — | 6136.77 | 4148.53 | 2.02x | PASS |
| pressure | baseline | 12/12 x 3 | 12366.80 | 382.27 | 13919.99 | 3108.17 | 1.00x | — |
| pressure | optimized | 12/12 x 3 | 6563.21 | 116.90 | 7778.71 | 5286.49 | 3.27x | PASS |
| pressure | ablation | 12/12 x 3 | 6851.19 | 177.29 | 7735.19 | 4700.24 | 2.16x | PASS |

Raw: [practice.json](../results/practice.json). Independent raw timestamp/baseline-consistency audit: [audit_practice.json](../results/session_04_validation/audit_practice.json). The benchmark runner also checked output against its B=1, 128-chunk independent oracle. Exactness in the table is 12/12 in each of three runs for every variant.

## Controlled scheduler ablation (same engine and environment)

| Measurement | Burst optimized | Burst FIFO ablation | Pressure optimized | Pressure FIFO ablation |
|---|---:|---:|---:|---:|
| p95 TTFT (ms, median) | 2660.19 | 4012.60 | 6563.21 | 6851.19 |
| p95 worst gap (ms, median) | — | — | 116.90 | 177.29 |
| Decode forwards (trial 1) | 276 | 276 | 308 | 308 |
| Prefill forwards (trial 1) | 26 | 26 | 52 | 52 |
| Prefix-hit tokens (trial 1) | 512 | 512 | 0 | 0 |
| Steps (trial 1) | 70 | 57 | 81 | 67 |

Code: [submission.py](../submission.py), `ExactTwoClockEngine._step_deadline_scheduler` in [exact_engine.py](../src/chronoinfer/exact_engine.py). Same forward counts for optimized and ablation support a scheduling-order explanation rather than a claim of increased arithmetic throughput. Relative p95 reductions: Burst ~33.7%, Pressure ~34.1%. The Pressure optimized makespan is slightly higher than the ablation (7778.71 vs 7735.19 ms), while remaining well below the reference guard.

## Numerical and fairness evidence

- [50-trace regression](../results/session_04_validation/stress_50.json): 605/605 requests exact.
- [rnd-0 fixture](../results/session_04_validation/seed_7777_rnd0.json): 8/8 exact.
- [Numerical audit](../results/session_04_validation/numerical_audit.json): ten tested prompt lengths, zero maximum K/V differences and zero final decode-step logit difference; prefix and fallback checks passed. Finite evidence, not a universal proof.
- [Fairness before](../results/session_04_validation/scheduler_fairness_before.json) and [after](../results/session_04_validation/scheduler_fairness_after.json): worst max-gap reductions 3121.7 to 440.7 ms (8 active decode slots), 4398.8 to 689.4 ms (continuous prefills), 2161.4 to 676.2 ms (24-request queue).
- [Live mini-traces](../results/session_04_validation/live_mini_trace.json): 4/4 Burst and 6/6 Pressure exact; measured local 665.27 ms TTFT and 132.91 ms Pressure gap.
- [80-trace holdout](../results/session_04_validation/holdout_80_session4_full.json): 780/780 exact, zero guard failures, exploratory rescored 68.12/70. This is a one-trial suite; some Pressure traces use three steady streams instead of four. See [correction](session_04_validation/SCORING_CORRECTION.md).
- Earlier Session 1 at `24c0536`: 808.20 ms Burst / 53.29 ms gap, but 33/50 diverse traces exact (586/605), so not the selected implementation. The observed FP16 rounding issue is documented in [Session 4 numerical analysis](session_04/NUMERICAL_ANALYSIS.md).

Do not report a guaranteed hidden score. The numerical score is calculated by organizers on eight unseen traces; practice and exploratory validation are only evidence.
