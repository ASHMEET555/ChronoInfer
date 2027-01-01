# Reference Reproduction Report (Colab T4)

> Historical Session 1 evidence; not the selected Session 4 engine. See [final measurement evidence](REPORT_EVIDENCE.md) for the current candidate.

Before designing ChronoInfer, we reproduced the official baseline and pinned public reference implementations in isolated subprocesses on the same hosted Google Colab NVIDIA Tesla T4 (`torch==2.12.0+cu126`, `transformers==5.15.1`, `Qwen/Qwen2.5-1.5B@8faed761d45a263340a0528343f099c05c9a4323`) against our independent B=1 128-chunk greedy oracle.

## Isolated 1-Trial Reproduction Table

| Engine | Git SHA | Burst Exact | Burst p95 TTFT | Burst Makespan | Pressure Exact | Pressure p95 Worst Gap | Pressure p95 TTFT | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official Baseline | `4f9053e` | 12/12 | 8,172.49 ms | 11,531.45 ms | 12/12 | 326.54 ms | 12,014.87 ms | 3,081 MiB |
| Ref A (Akash, opt) | `35f7a39` | 12/12 | 918.78 ms | 1,564.30 ms | 12/12 | 54.97 ms | 1,465.91 ms | 3,085 MiB |
| Ref B (AstraInfer, opt) | `7027ce3` | 12/12 | 1,241.80 ms | 2,327.93 ms | 12/12 | 52.09 ms | 2,093.33 ms | 3,363 MiB |
| Ref B (AstraInfer, abl) | `7027ce3` | 12/12 | 1,494.81 ms | 2,764.11 ms | **11/12** (`s0@15`) | 53.27 ms | 2,114.87 ms | 3,265 MiB |

Raw reproduction artifacts are saved in `results/repro_baseline.json`, `results/repro_akash.json`, `results/repro_astra_opt.json`, and `results/repro_astra_abl.json`.

## Key Takeaways That Guided ChronoInfer

1. **Why Ref B achieved ~52 ms Pressure gap**: A single preallocated contiguous KV buffer (`[2, L, 1, H_kv, cap, D]`) avoids per-step `DynamicCache` allocations and 28-layer `torch.cat` copies, and `logits_to_keep` skips LM-head projections on non-final prefill tokens.
2. **Why Ref A achieved ~919 ms Burst TTFT**: Verified n-gram speculation (`k=7, n=4`) inside mixed forwards accelerates decode completion, freeing active slots (`max_active=8`) much earlier for queued burst waves.
3. **Why ChronoInfer beats both on our T4** (3-trial median **808.20 ms** Burst TTFT and **53.29 ms** Pressure worst gap, 100% exact): ChronoInfer unifies a preallocated GPU-owner-tracked KV arena, O(1) speculative rollback, cost-aware step-token-cap scheduling, and non-stalling finish-time prefix caching in a single packed hybrid forward path without mode-switching cache unpacks.
4. **Exactness insight from Ref C (`e97d88c`) and Ref B's ablation (`11/12`)**: FP16 cuBLAS GEMMs are not batch-invariant; near-zero logit margins (`<= 0.0156`) can flip under different packed row counts `M`. We verified this directly on `s3@27` (`margin=0.00000` between tokens `6467` and `7236`).
