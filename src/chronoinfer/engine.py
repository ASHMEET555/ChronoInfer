from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .config import EngineConfig
from .kv_arena import PackedKVArena
from .prefix_cache import ReplayPrefixCache
from .scheduler import TwoClockScheduler
from .speculative import propose_ngram_draft


@dataclass
class RequestState:
    uid: int
    request_id: str
    prompt: list[int]
    budget: int
    admit_step: int = 0
    cursor: int = 0
    seq_pos: int = 0
    next_input: int | None = None
    emitted: int = 0
    cached_blocks: int = 0
    history: list[int] = field(default_factory=list)
    past: Any = None


def supports_packed_arena(model: Any) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    return (
        hasattr(cfg, "num_hidden_layers")
        and hasattr(cfg, "num_key_value_heads")
        and (
            hasattr(cfg, "head_dim")
            or (hasattr(cfg, "hidden_size") and hasattr(cfg, "num_attention_heads"))
        )
        and (hasattr(model, "layers") or hasattr(model, "model"))
    )


class _SimpleFallbackEngine:
    """Compatibility engine for synthetic mock models (e.g. adapter-canary.json)."""

    def __init__(self, context: Any, config: EngineConfig) -> None:
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.cfg = config
        self.waiting: list[RequestState] = []
        self.active: list[RequestState] = []
        self._next_uid = 1
        self.step_count = 0

    @torch.inference_mode()
    def _forward(self, state: RequestState, token_ids: list[int]) -> int:
        x = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        res = self.model(
            input_ids=x,
            past_key_values=state.past,
            use_cache=True,
            return_dict=True,
        )
        state.past = res.past_key_values
        return int(torch.argmax(res.logits[0, -1, :]).item())

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            st = self.waiting.pop(0)
            st.admit_step = self.step_count
            self.active.append(st)

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        self.step_count += 1
        for req in arrivals:
            prompt = [int(x) for x in req["prompt_ids"]]
            if not prompt:
                raise ValueError("prompt_ids must be nonempty")
            budget = int(req["output_tokens"])
            if not 1 <= budget <= 64:
                raise ValueError("output_tokens must be in [1, 64]")
            self.waiting.append(
                RequestState(
                    uid=self._next_uid,
                    request_id=str(req["request_id"]),
                    prompt=prompt,
                    budget=budget,
                    history=list(prompt),
                )
            )
            self._next_uid += 1

        self._admit()
        survivors: list[RequestState] = []
        for state in self.active:
            if state.next_input is None:
                survivors.append(state)
                continue
            tok = self._forward(state, [state.next_input])
            emit(state.request_id, tok)
            state.emitted += 1
            if state.emitted < state.budget:
                state.next_input = tok
                survivors.append(state)
        self.active = survivors
        self._admit()

        prefill = next((s for s in self.active if s.cursor < len(s.prompt)), None)
        if prefill is not None:
            end = min(prefill.cursor + 128, len(prefill.prompt))
            tok = self._forward(prefill, prefill.prompt[prefill.cursor : end])
            prefill.cursor = end
            if prefill.cursor == len(prefill.prompt):
                emit(prefill.request_id, tok)
                prefill.emitted = 1
                if prefill.emitted < prefill.budget:
                    prefill.next_input = tok
                else:
                    self.active = [s for s in self.active if s is not prefill]
        self._admit()


class ChronoInferEngine:
    """Unified T4-optimized packed hybrid inference engine.

    Combines:
    - Preallocated contiguous PackedKVArena (zero per-step cache allocations)
    - Single packed B=1 mixed prefill+decode forward pass with 4D causal+owner masks
    - Selective LM-head projection (logits_to_keep)
    - Adaptive two-clock scheduler with SRPF + step aging
    - Strictly replay-local aligned prefix KV reuse
    - Verified n-gram speculative decoding with O(1) arena rollback
    - Optional low-margin exactness guard
    """

    MAX_COMMITS_PER_STEP = 8

    def __init__(self, context: Any, config: EngineConfig | None = None) -> None:
        self.cfg = config or EngineConfig()
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)

        if not supports_packed_arena(self.model):
            self._fallback: _SimpleFallbackEngine | None = _SimpleFallbackEngine(context, self.cfg)
            return
        self._fallback = None

        cfg = self.model.config
        num_layers = int(cfg.num_hidden_layers)
        num_kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        try:
            dtype = next(self.model.parameters()).dtype
        except StopIteration:
            dtype = torch.float16

        cap = max(self.max_active * 1024, self.cfg.arena_initial_capacity)
        self.arena = PackedKVArena(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            capacity=cap,
            dtype=dtype,
            device=self.device,
            compact_dead_threshold=self.cfg.compact_dead_threshold,
        )
        self.prefix_cache = (
            ReplayPrefixCache(
                block_size=self.cfg.prefix_block_size,
                max_tokens=self.cfg.prefix_max_tokens,
            )
            if self.cfg.use_prefix_cache
            else None
        )
        self.scheduler = TwoClockScheduler(self.cfg)

        self.waiting: list[RequestState] = []
        self.active: list[RequestState] = []
        self._next_uid: int = 1
        self.step_count: int = 0

        # Telemetry counters
        self.forward_count: int = 0
        self.decode_forwards: int = 0
        self.prefill_forwards: int = 0
        self.mixed_forwards: int = 0
        self.spec_drafted: int = 0
        self.spec_accepted: int = 0
        self.margin_guard_triggers: int = 0
        self.margin_guard_flips: int = 0
        self.prefill_guard_triggers: int = 0
        self.prefill_guard_flips: int = 0
        self.decode_guard_triggers: int = 0
        self.decode_guard_flips: int = 0
        self.spec_guard_triggers: int = 0
        self.spec_guard_flips: int = 0
        self.guard_overhead_ms: float = 0.0

    def _live_uids(self) -> set[int]:
        return {s.uid for s in self.active}

    def _apply_prefix_cache(self, state: RequestState) -> None:
        if self.prefix_cache is None:
            return
        hit_len, kv = self.prefix_cache.lookup(state.prompt)
        if hit_len > 0 and kv is not None:
            self.arena.append_prefix(state.uid, kv, self._live_uids())
            state.cursor = hit_len
            state.seq_pos = hit_len
            state.cached_blocks = hit_len // self.cfg.prefix_block_size

    def _store_prefix_blocks(self, state: RequestState) -> None:
        if self.prefix_cache is None:
            return
        max_prefix = min(state.cursor, len(state.prompt) - 1)
        bs = self.cfg.prefix_block_size
        aligned = (max_prefix // bs) * bs
        if aligned <= state.cached_blocks * bs or aligned <= 0:
            return
        kv = self.arena.extract_uid_kv(state.uid, max_tokens=aligned)
        self.prefix_cache.insert(state.prompt, aligned, kv)
        state.cached_blocks = aligned // bs

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            state = self.waiting.pop(0)
            state.admit_step = self.step_count
            self.active.append(state)
            self._apply_prefix_cache(state)

    @staticmethod
    def _extract_cache_tensor(cache: Any, num_layers: int) -> torch.Tensor:
        ks, vs = [], []
        for l_idx in range(num_layers):
            if hasattr(cache, "layers"):
                ks.append(cache.layers[l_idx].keys)
                vs.append(cache.layers[l_idx].values)
            else:
                ks.append(cache.key_cache[l_idx])
                vs.append(cache.value_cache[l_idx])
        return torch.stack([torch.stack(ks, dim=0), torch.stack(vs, dim=0)], dim=0)

    @torch.inference_mode()
    def _reconstruct_oracle_prefill(self, state: RequestState) -> tuple[int, torch.Tensor]:
        """Re-run state.prompt in exact B=1, 128-token-chunk oracle mode and return (tok, kv)."""
        t0 = time.perf_counter()
        past = None
        pos = 0
        n = len(state.prompt)
        last_tok = 0
        while pos < n:
            end = min(pos + 128, n)
            x = torch.tensor([state.prompt[pos:end]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            if end == n:
                last_tok = int(torch.argmax(out.logits[0, -1, :]).item())
            pos = end
        kv = self._extract_cache_tensor(past, self.arena.num_layers)
        self.guard_overhead_ms += (time.perf_counter() - t0) * 1000.0
        return last_tok, kv

    @torch.inference_mode()
    def _reconstruct_oracle_full_history(self, state: RequestState, up_to_history_len: int) -> tuple[int, torch.Tensor]:
        """Reconstruct oracle-exact KV from prompt (128-chunks) + committed tokens (tokenwise).

        `up_to_history_len` is the number of tokens in `state.history` (prompt + committed tokens)
        whose last token is being fed as the current decode step input.
        """
        t0 = time.perf_counter()
        past = None
        pos = 0
        n = len(state.prompt)
        while pos < n:
            end = min(pos + 128, n)
            x = torch.tensor([state.prompt[pos:end]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            pos = end
        # Replay committed tokens one by one up to up_to_history_len
        last_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        for h_idx in range(n, up_to_history_len):
            tok_in = state.history[h_idx]
            x = torch.tensor([[tok_in]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            last_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        kv = self._extract_cache_tensor(past, self.arena.num_layers)
        self.guard_overhead_ms += (time.perf_counter() - t0) * 1000.0
        return last_tok, kv

    @torch.inference_mode()
    def _verify_exact_single_token(
        self, state: RequestState, token_id: int, pos: int
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Isolated B=1, M=1 verification forward returning (exact_tok, new_k, new_v)."""
        from transformers import DynamicCache

        t0 = time.perf_counter()
        kv = self.arena.extract_uid_kv(state.uid, max_tokens=pos)
        dc = DynamicCache()
        for l_idx in range(self.arena.num_layers):
            dc.update(kv[0, l_idx].contiguous(), kv[1, l_idx].contiguous(), l_idx)
        x = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        p = torch.tensor([[pos]], dtype=torch.long, device=self.device)
        out = self.model(
            input_ids=x,
            position_ids=p,
            past_key_values=dc,
            use_cache=True,
            return_dict=True,
        )
        exact_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        ks, vs = [], []
        for l_idx in range(self.arena.num_layers):
            k_l = out.past_key_values.layers[l_idx].keys if hasattr(out.past_key_values, "layers") else out.past_key_values.key_cache[l_idx]
            v_l = out.past_key_values.layers[l_idx].values if hasattr(out.past_key_values, "layers") else out.past_key_values.value_cache[l_idx]
            ks.append(k_l[:, :, -1:, :])
            vs.append(v_l[:, :, -1:, :])
        self.guard_overhead_ms += (time.perf_counter() - t0) * 1000.0
        return exact_tok, torch.stack(ks, dim=0), torch.stack(vs, dim=0)

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        if self._fallback is not None:
            self._fallback.step(arrivals, emit)
            return

        self.step_count += 1
        for req in arrivals:
            prompt = [int(x) for x in req["prompt_ids"]]
            if not prompt:
                raise ValueError("prompt_ids must be nonempty")
            budget = int(req["output_tokens"])
            if not 1 <= budget <= 64:
                raise ValueError("output_tokens must be in [1, 64]")
            self.waiting.append(
                RequestState(
                    uid=self._next_uid,
                    request_id=str(req["request_id"]),
                    prompt=prompt,
                    budget=budget,
                    history=list(prompt),
                )
            )
            self._next_uid += 1

        self._admit()
        if not self.active:
            return

        decode_states = [s for s in self.active if s.next_input is not None]
        prefill_states = [s for s in self.active if s.cursor < len(s.prompt)]

        # Precompute speculative drafts so the cost-aware scheduler knows exact decode token load
        allow_spec = self.cfg.use_speculative and not (
            self.cfg.spec_only_when_no_prefill and len(prefill_states) > 0
        )
        drafts_by_uid: dict[int, list[int]] = {}
        planned_decode_tokens = 0
        for s in decode_states:
            rem = s.budget - s.emitted
            max_d = min(self.cfg.spec_max_draft, self.MAX_COMMITS_PER_STEP - 1, rem - 1)
            draft = (
                propose_ngram_draft(s.history, max_d, self.cfg.spec_ngram_size)
                if allow_spec and max_d > 0
                else []
            )
            drafts_by_uid[s.uid] = draft
            planned_decode_tokens += 1 + len(draft)

        prefill_plan = self.scheduler.plan_prefills(
            len(decode_states), prefill_states, self.step_count, planned_decode_tokens=planned_decode_tokens
        )

        # If packed hybrid is disabled (for ablation), run decode and prefill separately
        if not self.cfg.use_packed_hybrid and decode_states and prefill_plan:
            self._run_packed_forward(decode_states, [], emit, drafts_by_uid=drafts_by_uid)
            self._admit()
            rem_prefills = [s for s in self.active if s.cursor < len(s.prompt)]
            if rem_prefills:
                plan2 = self.scheduler.plan_prefills(
                    sum(1 for s in self.active if s.next_input is not None),
                    rem_prefills,
                    self.step_count,
                )
                if plan2:
                    self._run_packed_forward([], plan2, emit)
                    self._admit()
            return

        self._run_packed_forward(decode_states, prefill_plan, emit, drafts_by_uid=drafts_by_uid)
        self._admit()

    @torch.inference_mode()
    def _run_packed_forward(
        self,
        decode_states: list[RequestState],
        prefill_plan: list[tuple[RequestState, int]],
        emit: Callable[[str, int], None],
        drafts_by_uid: dict[int, list[int]] | None = None,
    ) -> None:
        input_tokens: list[int] = []
        pos_ids: list[int] = []
        new_uids: list[int] = []
        keep_indices: list[int] = []

        # Decode entries: (state, draft_tokens, q_start, q_len, logit_slice_start)
        decode_entries: list[tuple[RequestState, list[int], int, int, int]] = []
        allow_spec = self.cfg.use_speculative and not (
            self.cfg.spec_only_when_no_prefill and len(prefill_plan) > 0
        )

        for s in decode_states:
            q_start = len(input_tokens)
            logit_start = len(keep_indices)
            if drafts_by_uid is not None and s.uid in drafts_by_uid:
                draft = drafts_by_uid[s.uid]
            else:
                rem = s.budget - s.emitted
                max_d = min(self.cfg.spec_max_draft, self.MAX_COMMITS_PER_STEP - 1, rem - 1)
                draft = (
                    propose_ngram_draft(s.history, max_d, self.cfg.spec_ngram_size)
                    if allow_spec and max_d > 0
                    else []
                )
            tokens = [s.next_input] + draft  # type: ignore[list-item]
            base_pos = s.seq_pos
            for offset, tok_id in enumerate(tokens):
                keep_indices.append(len(input_tokens))
                input_tokens.append(tok_id)
                pos_ids.append(base_pos + offset)
                new_uids.append(s.uid)
            decode_entries.append((s, draft, q_start, len(tokens), logit_start))

        # Prefill entries: (state, take, will_finish, logit_pos_in_keep)
        prefill_entries: list[tuple[RequestState, int, bool, int]] = []
        for s, take in prefill_plan:
            chunk = s.prompt[s.cursor : s.cursor + take]
            base_pos = s.seq_pos
            for offset, tok_id in enumerate(chunk):
                input_tokens.append(tok_id)
                pos_ids.append(base_pos + offset)
                new_uids.append(s.uid)
            will_finish = (s.cursor + take) == len(s.prompt)
            logit_pos = -1
            if will_finish:
                logit_pos = len(keep_indices)
                keep_indices.append(len(input_tokens) - 1)
            prefill_entries.append((s, take, will_finish, logit_pos))

        if not input_tokens:
            return

        n_new = len(input_tokens)
        live = self._live_uids()
        self.arena.prepare_step(new_uids, live)
        past_len = self.arena.used

        if past_len == 0 and all(u == new_uids[0] for u in new_uids):
            single_uid: int | None = new_uids[0]
        else:
            single_uid = self.active[0].uid if len(self.active) == 1 else None
        attn_arg = self.arena.build_attention_mask(past_len, n_new, single_uid)

        x = torch.tensor([input_tokens], dtype=torch.long, device=self.device)
        p = torch.tensor([pos_ids], dtype=torch.long, device=self.device)

        if self.cfg.use_selective_lm_head:
            keep_t = (
                torch.tensor(keep_indices, dtype=torch.long, device=self.device)
                if keep_indices
                else 1
            )
            res = self.model(
                input_ids=x,
                attention_mask=attn_arg,
                position_ids=p,
                past_key_values=self.arena,
                use_cache=True,
                return_dict=True,
                logits_to_keep=keep_t,
            )
            selected_logits = res.logits[0] if keep_indices else None
        else:
            res = self.model(
                input_ids=x,
                attention_mask=attn_arg,
                position_ids=p,
                past_key_values=self.arena,
                use_cache=True,
                return_dict=True,
            )
            if keep_indices:
                idx_t = torch.tensor(keep_indices, dtype=torch.long, device=self.device)
                selected_logits = res.logits[0, idx_t, :]
            else:
                selected_logits = None

        self.arena.commit_step()

        self.forward_count += 1
        if decode_entries and prefill_entries:
            self.mixed_forwards += 1
            self.decode_forwards += 1
        elif decode_entries:
            self.decode_forwards += 1
        else:
            self.prefill_forwards += 1

        any_guard = (
            self.cfg.use_margin_guard
            or self.cfg.guard_final_prefill
            or self.cfg.guard_decode
            or self.cfg.guard_speculative
        )
        do_dec_guard = self.cfg.use_margin_guard or self.cfg.guard_decode
        do_spec_guard = self.cfg.guard_speculative
        do_prefill_guard = self.cfg.use_margin_guard or self.cfg.guard_final_prefill

        preds: list[int] = []
        margins: list[float] | None = None
        if selected_logits is not None:
            if any_guard:
                top2 = torch.topk(selected_logits, 2, dim=-1)
                preds = top2.indices[:, 0].tolist()
                margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
                # Tie-breaking check when margin == 0 (topk may not guarantee lowest id on ties)
                for idx_m, m in enumerate(margins):
                    if m == 0.0:
                        preds[idx_m] = int(torch.argmax(selected_logits[idx_m]).item())
            else:
                preds = torch.argmax(selected_logits, dim=-1).tolist()

        # Process decode outputs & rollback rejected speculative KV columns
        completed_uids: list[int] = []
        for s, draft, q_start, q_len, logit_start in decode_entries:
            self.spec_drafted += len(draft)
            pred_slice = list(preds[logit_start : logit_start + q_len])
            kv_replaced = False

            # 1. Decode base-token guard (j = 0)
            if (
                do_dec_guard
                and margins is not None
                and n_new > 1
                and margins[logit_start] < self.cfg.margin_guard_threshold
            ):
                self.decode_guard_triggers += 1
                self.margin_guard_triggers += 1
                if self.cfg.guard_mode == "full_oracle":
                    exact_tok, exact_kv = self._reconstruct_oracle_full_history(s, len(s.history))
                    self.arena.replace_uid_kv(s.uid, exact_kv, live)
                    kv_replaced = True
                    if exact_tok != int(pred_slice[0]):
                        self.decode_guard_flips += 1
                        self.margin_guard_flips += 1
                    pred_slice = [exact_tok]
                else:
                    exact_tok, exact_k, exact_v = self._verify_exact_single_token(
                        s, s.next_input, s.seq_pos  # type: ignore[arg-type]
                    )
                    self.arena.overwrite_column(past_len + q_start, exact_k, exact_v)
                    if exact_tok != int(pred_slice[0]):
                        self.decode_guard_flips += 1
                        self.margin_guard_flips += 1
                        pred_slice[0] = exact_tok

            accepted = 0
            if not kv_replaced:
                for j in range(len(draft)):
                    if int(pred_slice[j]) == draft[j]:
                        accepted += 1
                        # Verify next speculative prediction (j + 1) if guarded and near-tie
                        if (
                            do_spec_guard
                            and margins is not None
                            and margins[logit_start + j + 1] < self.cfg.margin_guard_threshold
                        ):
                            self.spec_guard_triggers += 1
                            self.margin_guard_triggers += 1
                            if self.cfg.guard_mode == "full_oracle":
                                # Temporarily append accepted draft tokens to reconstruct exact history
                                orig_len = len(s.history)
                                s.history.extend(draft[:accepted])
                                exact_tok, exact_kv = self._reconstruct_oracle_full_history(s, len(s.history))
                                del s.history[orig_len:]
                                self.arena.replace_uid_kv(s.uid, exact_kv, live)
                                kv_replaced = True
                                if exact_tok != int(pred_slice[j + 1]):
                                    self.spec_guard_flips += 1
                                    self.margin_guard_flips += 1
                                pred_slice[j + 1] = exact_tok
                                break
                            else:
                                exact_tok, exact_k, exact_v = self._verify_exact_single_token(
                                    s, draft[j], s.seq_pos + j + 1
                                )
                                self.arena.overwrite_column(past_len + q_start + j + 1, exact_k, exact_v)
                                if exact_tok != int(pred_slice[j + 1]):
                                    self.spec_guard_flips += 1
                                    self.margin_guard_flips += 1
                                    pred_slice[j + 1] = exact_tok
                    else:
                        break
            self.spec_accepted += accepted

            new_tokens = draft[:accepted] + [int(pred_slice[accepted])]
            rem = s.budget - s.emitted
            new_tokens = new_tokens[:rem]

            for tok in new_tokens:
                tok_int = int(tok)
                emit(s.request_id, tok_int)
                s.history.append(tok_int)
                s.emitted += 1

            keep_cols = accepted + 1
            s.seq_pos += keep_cols

            # Roll back rejected draft columns in O(1) (unless replace_uid_kv already replaced entire KV)
            if not kv_replaced and keep_cols < q_len:
                self.arena.mark_dead_range(past_len + q_start + keep_cols, past_len + q_start + q_len)

            if s.emitted < s.budget:
                s.next_input = int(new_tokens[-1])
            else:
                s.next_input = None
                completed_uids.append(s.uid)

        # Process prefill outputs & update prefix cache
        no_decode = len(decode_entries) == 0
        for s, take, will_finish, logit_pos in prefill_entries:
            s.cursor += take
            s.seq_pos += take
            if will_finish:
                tok_int = int(preds[logit_pos])
                # Final-prefill numerical guard: reconstruct oracle-exact 128-chunk KV & token on near-tie
                if (
                    do_prefill_guard
                    and margins is not None
                    and margins[logit_pos] < self.cfg.prefill_margin_threshold
                    and (attn_arg["full_attention"] is not None or len(s.prompt) > 128 or take != len(s.prompt))
                ):
                    self.prefill_guard_triggers += 1
                    self.margin_guard_triggers += 1
                    exact_tok, exact_kv = self._reconstruct_oracle_prefill(s)
                    self.arena.replace_uid_kv(s.uid, exact_kv, live)
                    if exact_tok != tok_int:
                        self.prefill_guard_flips += 1
                        self.margin_guard_flips += 1
                        tok_int = exact_tok
                if (
                    self.cfg.prefix_store_when_decoding
                    or no_decode
                    or len(s.prompt) <= self.cfg.prefix_store_on_finish_max_len
                ):
                    self._store_prefix_blocks(s)
                emit(s.request_id, tok_int)
                s.history.append(tok_int)
                s.emitted = 1
                if s.emitted < s.budget:
                    s.next_input = tok_int
                else:
                    s.next_input = None
                    completed_uids.append(s.uid)
            elif self.cfg.prefix_store_when_decoding or no_decode:
                self._store_prefix_blocks(s)

        if completed_uids:
            done_set = set(completed_uids)
            for uid in done_set:
                self.arena.release_uid(uid)
            self.active = [s for s in self.active if s.uid not in done_set]

    def stats(self) -> dict[str, int]:
        if self._fallback is not None:
            return {"steps": self._fallback.step_count}
        return {
            "steps": self.step_count,
            "forward_count": self.forward_count,
            "decode_forwards": self.decode_forwards,
            "prefill_forwards": self.prefill_forwards,
            "mixed_forwards": self.mixed_forwards,
            "idle_steps": self.scheduler.idle_steps,
            "busy_steps": self.scheduler.busy_steps,
            "spec_drafted": self.spec_drafted,
            "spec_accepted": self.spec_accepted,
            "prefix_hits": self.prefix_cache.hits if self.prefix_cache else 0,
            "prefix_hit_tokens": self.prefix_cache.hit_tokens if self.prefix_cache else 0,
            "arena_compactions": self.arena.compactions,
            "margin_guard_triggers": self.margin_guard_triggers,
            "margin_guard_flips": self.margin_guard_flips,
            "prefill_guard_triggers": self.prefill_guard_triggers,
            "prefill_guard_flips": self.prefill_guard_flips,
            "decode_guard_triggers": self.decode_guard_triggers,
            "decode_guard_flips": self.decode_guard_flips,
            "spec_guard_triggers": self.spec_guard_triggers,
            "spec_guard_flips": self.spec_guard_flips,
            "guard_overhead_ms": round(self.guard_overhead_ms, 2),
        }
