# Third-Party Notices, Provenance & AI-Assisted Disclosure

## Official Participant Kit & Dependencies
- **Drafts on Two Clocks Participant Kit**: `benchmark/setup_t4.py`, `benchmark/prepare_inputs.py`, `benchmark/requirements.txt`, `benchmark/requirements-t4.txt`, `public-workloads.json`, `adapter-canary.json`, `problem-statement.md`, and `evaluation.md` are organizer-provided files used verbatim.
- **Model Weights**: `Qwen/Qwen2.5-1.5B` (revision `8faed761d45a263340a0528343f099c05c9a4323`) loaded via Hugging Face Transformers in FP16 without weight modification.
- **Runtime Libraries**: PyTorch (`2.12.0+cu126`), TorchVision (`0.27.0+cu126`), Transformers (`5.15.1`).

## Implementation Provenance & Research References
All source files in `src/chronoinfer/`, `benchmark/{oracle,driver,metrics,audit_practice,run_practice,run_ablations,run_stress,run_stress_50,run_guard_comparison,diagnose_rnd0,run_live_mini}.py`, `tests/`, and `submission.py` were authored specifically for ChronoInfer.

During research and benchmarking, three public repositories were inspected in an isolated, uncommitted `references/` checkout (excluded via `.gitignore`) to establish independent T4 reproduction baselines and study architectural trade-offs:
1. `AkashReddy-18/IICPC-AI` (commit `35f7a39d51c5cf8898950fc747f1fc15839e54b5`) — studied for mixed prefill/decode batching and request-local n-gram speculative decoding concepts; reproduced independently in 3-trial T4 runs (`results/repro3_akash_optimized.json`).
2. `IshantXM/AstraInfer` (commit `7027ce3213b14fac296e76b05f0405bef134b1bb`) — studied for preallocated packed KV buffers and 4D boolean attention masking concepts; reproduced independently in 3-trial T4 runs (`results/repro3_astra_optimized.json`, `results/repro3_astra_ablation.json`).
3. `AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track` (commit `e97d88c622fbbee9ba3cac30dc4398e8beae0df3`) — studied for FP16 cuBLAS batch non-invariance findings, exact-arithmetic B=1 execution with piecewise CUDA graphs, and two-clock protected-cohort scheduling principles.

No source code files were copied or transplanted from these repositories; all ChronoInfer modules were written independently, and all ChronoInfer metrics were measured directly on hosted Google Colab NVIDIA Tesla T4 runtimes.

## AI-Assisted Engineering Disclosure
An AI coding assistant (Google Antigravity) was used during development to write code, design and execute automated Colab T4 benchmarks, diagnose numerical and CUDA-graph bugs, and organize technical documentation under the participant's direction. The participant reviews all code and personally authors the submitted `report.pdf`.
