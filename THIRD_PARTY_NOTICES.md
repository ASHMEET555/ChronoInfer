# Third-Party Notices & Provenance

## Official Participant Kit & Dependencies
- **Drafts on Two Clocks Participant Kit**: `benchmark/setup_t4.py`, `benchmark/prepare_inputs.py`, `benchmark/requirements.txt`, `benchmark/requirements-t4.txt`, `public-workloads.json`, `adapter-canary.json`, `problem-statement.md`, `evaluation.md` are organizer-provided files used verbatim.
- **Model Weights**: `Qwen/Qwen2.5-1.5B` (revision `8faed761d45a263340a0528343f099c05c9a4323`) loaded via Hugging Face Transformers in FP16 without modification.
- **Runtime Libraries**: PyTorch (`2.12.0+cu126`), TorchVision (`0.27.0+cu126`), Transformers (`5.15.1`).

## Clean-Room Implementation & Public Research References
All code under `src/chronoinfer/`, `benchmark/{oracle,driver,metrics,run_practice,run_ablations,run_stress}.py`, `tests/`, and `submission.py` was written independently for ChronoInfer.

During initial research, three public competition repositories were inspected in an isolated, uncommitted `references/` directory (excluded via `.gitignore`) to establish baseline reproduction benchmarks and understand published algorithmic patterns:
- `AkashReddy-18/IICPC-AI` (commit `35f7a39d51c5cf8898950fc747f1fc15839e54b5`) — studied for mixed batching and n-gram speculative decoding concepts.
- `IshantXM/AstraInfer` (commit `7027ce3213b14fac296e76b05f0405bef134b1bb`) — studied for preallocated contiguous packed KV buffers and 4D boolean attention masking concepts.
- `AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track` (commit `e97d88c622fbbee9ba3cac30dc4398e8beae0df3`) — studied for FP16 cuBLAS batch non-invariance analysis and exactness probing methodology.

No third-party competitor source files were copied, transplanted, or redistributed into ChronoInfer. All reported ChronoInfer benchmarks in `results/practice.json` were measured directly from ChronoInfer's own execution on a hosted Google Colab Tesla T4.

## AI assistance and final evidence packaging
Coding agents were used during iterative engine development, validation scripts, documentation and benchmark orchestration. The final packaging/scoring audit was AI-assisted; the measured engine and result artifacts were preserved from the final validation commit. The participant must personally review the provenance and document actual human and AI contributions in the required hand-typed report. No public competitor source was imported during this packaging change.
