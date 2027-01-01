# Holdout scoring audit (2027-01-01)

The historical 80-trace artifact is preserved without modification. The runner used `20*clip(speedup-1, 0, 1)`, but organizer [evaluation.md](../../evaluation.md) uses `20*min(1, B/(2*max(0.001,T)))` for eligible traces. Correctness is the mean of each trace's worst optimized-run exact-request fraction, not the percentage of completely exact traces.

| Metric | Historical calculation | Recalculation from saved timing records |
|---|---:|---:|
| Exactness /30 | 30.0000 | 30.0000 |
| Burst /20 | 16.3689 | 18.1844 |
| Pressure /20 | 19.8775 | 19.9388 |
| Total /70 | 66.2464 | 68.12 (rounded at the end) |

No fresh benchmark was performed for this audit; all 80 records have one trial and the original generator permits three or four designated steady streams. The corrected number is an **exploratory estimate**, not an official-equivalent result. The original manifest omits per-request release offsets and steady labels. The recorded flags are accepted for this offline recomputation; the artifact lacks full per-trial timestamps and independent oracle outputs needed for a full retrospective audit. The earlier 8-trace holdout belongs to the pre-final scheduler and must not be counted as new final-engine trials.

Recompute:
```bash
python benchmark/holdout_scoring.py results/session_04_validation/holdout_80_session4_full.json --out results/session_04_validation/holdout_80_rescored.json
```

The scoring helper has three CPU-only tests covering the saturation formula, guard failures, partial correctness and family averaging. The historical generator itself has not been changed; its runner now uses the corrected formula, defaults to three trials, and writes fresh outputs to a separate directory. It still requires a new official-envelope suite for a closer comparison. No inference code was modified.
