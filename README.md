# ChronoInfer — Drafts on Two Clocks

Exact-output inference on one Google Colab NVIDIA Tesla T4. This submission candidate uses the Session 4 final validation engine (`86e0aca`), not the earlier packed-hybrid engine. The engine and its recorded public runs are unchanged from validation commit `53e9ce5a62839f4240ff175c6d339c1ad28dfcc6`.

## Reproduce the public practice measurements

In a hosted Colab **T4** runtime, clone this repository, checkout the submitted full commit SHA, and change into the repository. Run:

```bash
python benchmark/setup_t4.py && python benchmark/run_practice.py --trials 3 --out results/practice.json
```

The organizer-pinned environment is PyTorch 2.12.0+cu126, Transformers 5.15.1 and Qwen/Qwen2.5-1.5B at revision `8faed761d45a263340a0528343f099c05c9a4323` (FP16 SDPA). Weights download from Hugging Face. Model loading and warmup are outside the timed replay. No additional dependencies are needed beyond the pinned environment.

[Colab reproduction notebook](https://colab.research.google.com/github/ASHMEET555/ChronoInfer/blob/submission-ready/notebooks/07_submission_reproduction.ipynb). Set the desired commit SHA in the checkout cell.

```bash
python benchmark/audit_practice.py --practice results/practice.json --out results/audit_practice_rerun.json
python -m pytest -q tests
```

## Public practice results

Three fresh measured runs per variant per family (18 runs total), as saved by Session 4. The root [results/practice.json](results/practice.json) is byte-identical to the [archived validated result](results/session_04_validation/practice.json). All timings are measured practice medians, not official hidden scores.

| Workload | Variant | Exact | p95 TTFT (ms) | p95 worst gap (ms) | Makespan (ms) | Peak allocated MiB | Primary speedup | Guard |
|---|---|---:|---:|---:|---:|---:|---:|---|
| burst | baseline | 12/12 x 3 | 8122.11 | — | 11661.50 | 3071.02 | 1.00x | — |
| burst | optimized | 12/12 x 3 | 2660.19 | — | 6049.73 | 4148.72 | 3.05x | PASS |
| burst | ablation | 12/12 x 3 | 4012.60 | — | 6136.77 | 4148.53 | 2.02x | PASS |
| pressure | baseline | 12/12 x 3 | 12366.80 | 382.27 | 13919.99 | 3108.17 | 1.00x | — |
| pressure | optimized | 12/12 x 3 | 6563.21 | 116.90 | 7778.71 | 5286.49 | 3.27x | PASS |
| pressure | ablation | 12/12 x 3 | 6851.19 | 177.29 | 7735.19 | 4700.24 | 2.16x | PASS |

The optimized variant and FIFO scheduler ablation use the same exact execution path. Both public optimized traces exceed the 2x saturation threshold and pass makespan/Pressure TTFT guards. Public latency scores are illustrative only; official numerical points use eight hidden traces and independent oracle comparisons across three trials.

## Engine entry points

- [submission.py](submission.py): fresh optimized or ablation engine.
- [exact_engine.py](src/chronoinfer/exact_engine.py): single-request 128-token prefill, single-token decode, piecewise CUDA graphs, age/cost-aware scheduling, replay-local prefix cache and conservative fallbacks.
- [exact_kv.py](src/chronoinfer/exact_kv.py): per-request preallocated cache and FP32 attention shadow.
- [exact_fused.py](src/chronoinfer/exact_fused.py): fused arithmetic guarded by startup checks.
- [Architecture](docs/ARCHITECTURE.md) and [measurement evidence](docs/REPORT_EVIDENCE.md).

## Additional validation

- Original 50-trace regression (seed 9001): 605/605 exact requests.
- Seed-7777 targeted fixture: 8/8 exact.
- Fresh live mini-traces: 4/4 Burst, 6/6 Pressure exact.
- Exploratory frozen 80-trace holdout (seed 80808): 780/780 requests exact, 0 guard failures. Corrected score estimate **68.12/70** using the organizer formula. This was one measured trial per trace, sometimes three steady streams, so it is not an official-equivalent score.
- Numerical checks measured zero K/V differences and zero final-step logit difference across the tested shapes; these are empirical checks, not a proof over every possible input.

See [Session 4 validation evidence](docs/session_04_validation/VALIDATION_REPORT.md), [scoring correction](docs/session_04_validation/SCORING_CORRECTION.md), [raw regression data](results/session_04_validation/stress_50.json), [raw holdout data](results/session_04_validation/holdout_80_session4_full.json), and [corrected holdout estimate](results/session_04_validation/holdout_80_rescored.json).

Earlier packed-engine experiments remain preserved on tag `v1-public-best`. That engine had lower practice latency but failed exactness on 17 of 50 diverse traces; it is not the submitted adapter.

## Submission checklist

The organizer requires a hand-typed 3–5 page `report.pdf` in the repository root, authored by the participant, with honest contributions and AI-use disclosure. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Submit the public repository URL and full SHA **after adding the participant-authored report**.
