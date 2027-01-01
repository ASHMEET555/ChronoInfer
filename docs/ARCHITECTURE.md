# ChronoInfer — Session 4 exact engine architecture

Selected adapter: [submission.py](../submission.py). Implementation matches validation commit `53e9ce5a62839f4240ff175c6d339c1ad28dfcc6`; engine commit `86e0aca`. Earlier packed-hybrid design is preserved at tag `v1-public-best` and is not the submitted execution path.

```mermaid
flowchart TD
    A[Released requests] --> B[FIFO admission up to max_active]
    B --> C[Replay-local exact prefix lookup]
    C --> D[Age and measured-cost scheduler]
    D --> E[One request: 128-token prefill or exact tail]
    D --> F[One request: single-token decode]
    E --> G[Piecewise exact runner]
    F --> G
    G --> H[Per-request KV cache and SDPA]
    H --> I[FP16 target greedy argmax]
    I --> J[Synchronous emit]
    J --> K[Completion and slot release]
    K --> B
```

- The scheduler in `ExactTwoClockEngine._step_deadline_scheduler` uses current admission age, remaining work, recent decode/chunk costs and observed inter-token gaps. A secondary decoder eligible for starvation promotion can advance.
- `PiecewiseExactRunner` preserves the reference's one-request forward shapes and 128-token prefill boundaries; common graph replays reduce dispatch overhead. Noncaptured paths and failed startup checks use conservative alternatives.
- `RequestExactKV` separates request state. Prefix reuse is restricted to matching 128-aligned blocks from the same replay. The optional prompt-output cache is disabled; no prompt-derived state is shared across replays.
- `exact_fused.py` and `exact_kv.py` implement verified fused operations and preallocated KV / FP32 decode shadow. The final argmax emits integer token IDs without EOS stopping the requested budget.
- The ablation disables only the two-clock scheduler in the factory, preserving exact execution and prefix-cache configuration.
- Neither multi-request packed GEMM nor multi-token speculative verification is enabled in this selected engine: the earlier experiments found near-tie rounding divergences.

The measured advantages and limitations are recorded in [REPORT_EVIDENCE.md](REPORT_EVIDENCE.md). The finite numerical audit does not guarantee bitwise equality on all future runtime versions or every possible input.
