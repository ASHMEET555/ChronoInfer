# Third-Party Notices, Provenance & AI-Assistance Disclosure

## 1. Official Participant Kit & Pinned Dependencies
- **Drafts on Two Clocks Participant Kit:** `benchmark/setup_t4.py`, `benchmark/prepare_inputs.py`, `benchmark/requirements.txt`, `benchmark/requirements-t4.txt`, `public-workloads.json`, `adapter-canary.json`, `problem-statement.md`, and `evaluation.md` are organizer-provided files used verbatim.
- **Target Model Weights:** `Qwen/Qwen2.5-1.5B` (pinned revision `8faed761d45a263340a0528343f099c05c9a4323`, Apache-2.0 license) loaded via Hugging Face Transformers in FP16 without weight modification or fine-tuning.
- **Runtime Libraries:** PyTorch (`2.12.0+cu126`, BSD-3-Clause), TorchVision (`0.27.0+cu126`, BSD-3-Clause), Transformers (`5.15.1`, Apache-2.0), Triton (`3.7.0`, MIT).

## 2. Implementation Provenance & Research References
All code under `submission.py`, `src/chronoinfer/`, `benchmark/{oracle,driver,metrics,run_practice,audit_practice,run_live_mini,run_stress_50,s5_holdout_80_3trial}.py`, `tests/`, and `notebooks/` was authored for ChronoInfer.

During research and development across Sessions 1–5, three public competition repositories were inspected in an isolated, uncommitted `references/` directory (excluded via `.gitignore`) to establish baseline reproduction points and study published algorithmic techniques:
- `AkashReddy-18/IICPC-AI` (commit `35f7a39d51c5cf8898950fc747f1fc15839e54b5`) — studied for mixed batching and n-gram speculative decoding concepts (evaluated in Session 1, disabled in final Session 5 submission).
- `IshantXM/AstraInfer` (commit `7027ce3213b14fac296e76b05f0405bef134b1bb`) — studied for preallocated contiguous KV buffers and shortest-remaining-prefill scheduling concepts.
- `AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track` (commit `e97d88c622fbbee9ba3cac30dc4398e8beae0df3`) — studied for FP16 cuBLAS `M=1` lane/segment reduction-order taxonomy on Turing SM 7.5, NVRTC multi-row GEMV design, piecewise CUDA graph capture, staged FP32 decode attention shadow, and Triton elementwise fusion concepts. ChronoInfer's Session 5 modules (`src/chronoinfer/{s5_engine,exact_gemv,exact_batched_decode,exact_kv,exact_fused}.py`) were written specifically for ChronoInfer's architecture and validated independently via our own 56-case kernel harness, 605-request regression suite, and 80-trace × 3-trial holdout.

No third-party competitor source files are redistributed in this repository. All reported ChronoInfer benchmarks in `results/practice.json` and `results/session_05/` were measured directly from ChronoInfer's own execution on a hosted Google Colab NVIDIA Tesla T4.

## 3. AI-Assisted Engineering Disclosure
AI coding assistants were used during software engineering, kernel prototyping, test-harness authoring, profiling analysis, chart generation, and documentation preparation under the participant's direction and review. The final competition report (`report.pdf`) is personally authored and typed by the participant using the verified evidence in `docs/SUBMISSION_EVIDENCE.md`.
