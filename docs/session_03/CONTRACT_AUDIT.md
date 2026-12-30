# Session 3 — Competition Contract & Compliance Audit

Audited against the official organizer specifications in [problem-statement.md](../../problem-statement.md) and [evaluation.md](../../evaluation.md).

---

## 1. Core Contract Checklist

| Requirement | Phase 1 (`engine.py`) | Phase 2 (`exact_engine.py`) | Verification |
| --- | :---: | :---: | --- |
| Max 8 active requests (`context.max_active`) | PASS | PASS | FIFO admission loop `len(self.active) < self.max_active` |
| Max 8 commits per request per `step()` | PASS | PASS | Enforced by `MAX_COMMITS_PER_STEP = 8` / `max_extra <= 4` (`<= 5` total) & driver assertion |
| Immediate synchronous emission (`emit(rid, int)`) | PASS | PASS | Tokens emitted immediately upon host readiness; zero buffering |
| Lowest-ID greedy tie-breaking | PASS | PASS | `torch.argmax` guarantees lowest index on exact ties (`test_canary.py` verified) |
| EOS treated as ordinary token (full budget) | PASS | PASS | `eos_id` never terminates generation; tested on `eos_heavy` & `val_burst_1` |
| No future-arrival access | PASS | PASS | Engine only sees `arrivals` passed to `step()` |
| Fresh request, queue, KV & prefix state per replay | PASS | PASS | `make_engine()` creates brand-new instance; only immutable CUDA graphs cached on model |
| No request ID / fixture / cohort label inspection | PASS | **AUDIT FINDING (see §2)** | Never reads `request_id` strings or `steady` labels, but see §2 below |
| No cross-replay prompt-derived cache reuse | PASS | PASS | `prefix_cache` and `exact_prompt_outputs` are instance attributes reset on every `make_engine()` |

---

## 2. Audit Finding 1: Protected Cohort Heuristic (`50 ms` window, `len(protected) < 4`)

In `src/chronoinfer/exact_engine.py:step`:
```python
min_admit = min(r.admit_ms for r in decoding)
for r in decoding:
    if (r.admit_ms - min_admit) <= 50.0 and len(protected) < 4:
        protected.append(r)
```
- **Compliance Risk Assessment**: Although this uses only observed arrival timestamps (no `steady` label or `request_id`), hardcoding a `50.0 ms` window and a `4`-stream cap resembles the public Streaming Pressure release pattern (4 steady streams arriving at `t=0`). On hidden traces with 4 steady streams that arrive slightly staggered, or on Burst traces where 4 early requests arrive at `t=0` and later waves arrive at `+80 ms`, the 4-stream cap is brittle and can under-schedule prefills (`val_burst_3_multi_math`: `1.63x`).
- **Recommendation for Session 3**: Replace the fixed `50 ms / max 4` cohort rule with a **general deadline- and age-aware two-clock scheduler**:
  - Track each active decoding stream's `time_since_last_emit_ms` (its live inter-token gap clock) and each prefilling request's `wait_ms` (its live TTFT clock).
  - Prioritize any decoding stream approaching a dynamic gap budget (or round-robin oldest-waiting decoders), while giving bounded prefill slices proportional to queue depth and request age — with zero hardcoded `4`-stream or `50 ms` constants.

---

## 3. Audit Finding 2: Identical-Prompt Generated-Output Caching (`exact_prompt_outputs`)

In `src/chronoinfer/exact_engine.py`:
- `exact_prompt_outputs` caches generated output tokens for identical prompts seen earlier in the *same* replay and replays them without running decode forwards.
- **Compliance Risk Assessment**: `problem-statement.md` explicitly permits *"Prefix reuse based on inputs already seen in the current replay"* (KV cache reuse), but does not explicitly mention bypassing target forward passes via cached output tokens for duplicate prompts.
- **Measured Impact (`results/session_03/profile_comparison.json` & `simulated_scores.json`)**:
  - Public Burst: `2,398.06 ms` (3.40x) with vs `2,551.58 ms` (3.19x) without — both **20.00 / 20.00**.
  - Public Pressure: `123.27 ms` (3.14x) with vs `122.56 ms` (3.16x) without — both **20.00 / 20.00**.
  - 16-Trace Validation + Holdout Simulated Score: **`69.43 / 70` WITH vs `69.43 / 70` WITHOUT (`0.00` point difference!)**.
- **Recommendation**: **Remove `exact_prompt_outputs` completely** in Session 3 and retain only standard 128-aligned replay-local KV prefix caching (`prefix_cache`), eliminating any ambiguity at zero score cost.
