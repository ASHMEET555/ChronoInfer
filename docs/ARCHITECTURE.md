# ChronoInfer Architecture

## System Diagram

```mermaid
flowchart TD
    A["Arrivals (step input)"] --> Q["Admission Queue (FIFO, max 8 active)"]
    Q --> PC["Replay-Local Prefix Cache Lookup (16-tok aligned LRU)"]
    PC --> AR["Preallocated Packed KV Arena [2, L, 1, H_kv, cap, D]"]
    Q --> SC["Cost-Aware Two-Clock Scheduler"]
    SC -->|"Idle (0 decodes): 512 tok budget"| PK["Unified Packed B=1 Hybrid Batch"]
    SC -->|"Busy (>0 decodes): cap=160 - decode_toks"| PK
    SP["N-gram Speculative Drafter (k=7, n=4)"] --> PK
    AR <--> PK
    PK -->|"4D causal+owner mask + RoPE pos_ids"| M["Qwen2ForCausalLM (FP16 SDPA)"]
    M -->|"logits_to_keep (selective LM head)"| V["Greedy Verification & Rollback"]
    V -->|"O(1) dead-column mark on rejected drafts"| AR
    V -->|"<=8 emits/req/step"| E["Synchronous emit(rid, tok)"]
    V -->|"Store finished prefix <=512 tok"| PC
```

## One Full Step Walkthrough (`src/chronoinfer/engine.py`)

1. **Arrival Ingestion & Admission**: New requests are validated (`len(prompt_ids) >= 1`, `1 <= output_tokens <= 64`) and appended to `self.waiting`. Requests are admitted FIFO into `self.active` up to `context.max_active` (8). On admission, `ReplayPrefixCache.lookup()` checks for the longest 16-token-aligned prefix strictly shorter than `len(prompt)` seen earlier in the *same* replay; on a hit, the cached KV slice is copied into `PackedKVArena` and `state.cursor`/`state.seq_pos` advance immediately.
2. **Speculative Draft Planning**: For each decoding request (`state.next_input is not None`), `propose_ngram_draft()` scans request-local `state.history` backward for the most recent trailing 4-gram match and proposes up to `min(7, remaining - 1)` continuation tokens. The total planned decode+draft token count (`planned_decode_tokens`) is passed to the scheduler.
3. **Two-Clock Prefill Planning (`src/chronoinfer/scheduler.py`)**:
   - When `decode_count == 0` (idle clock), prefill budget is `512` tokens.
   - When `decode_count > 0` (busy clock), prefill budget is `max(96, 160 - planned_decode_tokens)`. Because T4 forward-pass latency scales with total packed tokens `n_new`, subtracting decode+draft tokens keeps mixed step latency tightly bounded (~53 ms).
   - Pending prefill requests are prioritized by shortest-remaining-prefill-first with bounded step aging (`remaining - 32 * wait_steps`) so short prompts finish fast without starving older long prompts.
4. **Packed Hybrid Execution**: All decode tokens, draft tokens, and scheduled prefill chunks are concatenated into a single `B=1` sequence `[1, n_new]` with per-token RoPE `position_ids`. `PackedKVArena.build_attention_mask()` constructs a `[1, 1, n_new, past_len + n_new]` boolean mask enforcing both strict request isolation (`q_owner == k_owner`) and causal ordering (`k_idx <= past_len + q_idx`). Only when a single clean request runs with `past_len == 0` or `n_new == 1` is the native `None` fast-path used.
5. **Selective LM Head & Synchronous Emission**: `logits_to_keep` restricts the `151,936`-vocab projection to decode/draft tokens and finishing-prefill tokens. For each decoding request, target greedy argmax verifies the draft tokens sequentially, commits `accepted + 1` tokens synchronously via `emit(rid, int(tok))`, and marks any rejected draft columns dead (`owner = 0`) in O(1).
6. **Prefix Storage & Lazy Compaction**: Completed prompts (`<= 512` tokens) or idle-step prefills store their aligned prefix KV blocks into `ReplayPrefixCache`. Completed requests release their arena columns; physical compaction runs lazily only when dead columns reach `1536` or capacity is exceeded.

## Cache Ownership & Replay Isolation

- Every `make_engine(context, variant)` call constructs a brand-new `ChronoInferEngine`, `PackedKVArena`, and `ReplayPrefixCache`.
- Zero prompt-derived state survives across warmup or timed replays.
- Every token column in `PackedKVArena` has an explicit integer owner (`uid >= 1`, or `0` for dead/unowned). Cross-request attention is mathematically impossible under `q_owners[:, None] == all_owners[None, :]`.
- Synthetic mock models without Qwen2 config attributes (such as `adapter-canary.json`) cleanly fall back to `_SimpleFallbackEngine`.
