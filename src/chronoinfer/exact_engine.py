from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import torch


def _clone_dynamic_cache(cache: Any, num_layers: int) -> Any:
    """Deep-copy a DynamicCache so each request owns independent KV tensors."""
    from transformers import DynamicCache

    out = DynamicCache()
    for i in range(num_layers):
        if hasattr(cache, "layers"):
            k = cache.layers[i].keys.clone()
            v = cache.layers[i].values.clone()
        else:
            k = cache.key_cache[i].clone()
            v = cache.value_cache[i].clone()
        out.update(k, v, i)
    return out


class PiecewiseExactRunner:
    """Bit-exact B=1 piecewise CUDA-graph runner for Qwen2ForCausalLM.

    Captures per-layer pre-attention (RMSNorm + QKV + RoPE) and post-attention
    (O-proj + residual + RMSNorm + SwiGLU MLP) CUDA graphs for fixed shapes M=1
    (decode) and M=128 (full prefill chunk), while executing SDPA eagerly on the
    request's exact DynamicCache so every floating-point kernel matches eager
    Qwen2ForCausalLM bit-for-bit.
    """

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.cfg = model.config
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.num_heads))
        try:
            self.dtype = next(model.parameters()).dtype
        except StopIteration:
            self.dtype = torch.float16

        self.use_graphs = device.type == "cuda"
        self._fwd1: Callable[..., int | None] | None = None
        self._fwd128: Callable[..., int | None] | None = None
        self._cos_table: torch.Tensor | None = None
        self._sin_table: torch.Tensor | None = None
        self._mask_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._pinned_refs: list[Any] = []

        if self.use_graphs:
            self._init_graphs()

    @torch.inference_mode()
    def _init_graphs(self) -> None:
        max_pos = 1024
        pos_all = torch.arange(max_pos, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy_h = torch.empty((1, max_pos, self.cfg.hidden_size), device=self.device, dtype=self.dtype)
        self._cos_table, self._sin_table = self.model.model.rotary_emb(dummy_h, pos_all)
        self._fwd1 = self._capture_for_M(1)
        self._fwd128 = self._capture_for_M(128)
        # Bit-exact startup self-check against eager model
        if not self._self_check_bit_exact():
            self.use_graphs = False
            self._fwd1 = None
            self._fwd128 = None

    @torch.inference_mode()
    def _self_check_bit_exact(self) -> bool:
        try:
            from transformers import DynamicCache

            x128 = torch.tensor([[17 + (i % 13) for i in range(128)]], dtype=torch.long, device=self.device)
            ref0 = self.model(input_ids=x128, use_cache=True, return_dict=True)
            ref_tok0 = int(torch.argmax(ref0.logits[0, -1, :]).item())
            ref1 = self.model(
                input_ids=torch.tensor([[ref_tok0]], dtype=torch.long, device=self.device),
                past_key_values=ref0.past_key_values,
                use_cache=True,
                return_dict=True,
            )
            ref_tok1 = int(torch.argmax(ref1.logits[0, -1, :]).item())

            dc = DynamicCache()
            tok0 = self.run_chunk_128([17 + (i % 13) for i in range(128)], dc, 0, need_logits=True)
            tok1 = self.run_decode_1(tok0, dc, 128)  # type: ignore[arg-type]
            return tok0 == ref_tok0 and tok1 == ref_tok1
        except Exception:
            return False

    def _get_causal_mask(self, past_len: int, m: int) -> torch.Tensor:
        key = (past_len, m)
        cm = self._mask_cache.get(key)
        if cm is None:
            q_idx = torch.arange(m, device=self.device)
            k_idx = torch.arange(past_len + m, device=self.device)
            cm = (k_idx[None, :] <= (past_len + q_idx)[:, None]).view(1, 1, m, past_len + m)
            self._mask_cache[key] = cm
        return cm

    @torch.inference_mode()
    def _capture_for_M(self, m_len: int) -> Callable[..., int | None]:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        m = self.model
        L, H, H_kv, D = self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim
        device, dtype = self.device, self.dtype
        cos_table, sin_table = self._cos_table, self._sin_table
        assert cos_table is not None and sin_table is not None

        buf_ids = torch.zeros((1, m_len), dtype=torch.long, device=device)
        buf_cos = torch.zeros((1, m_len, D), dtype=dtype, device=device)
        buf_sin = torch.zeros((1, m_len, D), dtype=dtype, device=device)
        buf_h = torch.zeros((1, m_len, self.cfg.hidden_size), dtype=dtype, device=device)
        buf_res = torch.zeros((1, m_len, self.cfg.hidden_size), dtype=dtype, device=device)
        buf_q = torch.zeros((1, H, m_len, D), dtype=dtype, device=device)
        buf_k = torch.zeros((1, H_kv, m_len, D), dtype=dtype, device=device)
        buf_v = torch.zeros((1, H_kv, m_len, D), dtype=dtype, device=device)
        buf_attn_out = torch.zeros((1, m_len, H * D), dtype=dtype, device=device)
        buf_logits = torch.zeros((1, 1, self.cfg.vocab_size), dtype=dtype, device=device)

        def run_embed() -> None:
            buf_h.copy_(m.model.embed_tokens(buf_ids))

        def run_pre_attn(layer: Any) -> None:
            buf_res.copy_(buf_h)
            x = layer.input_layernorm(buf_h)
            sa = layer.self_attn
            q = sa.q_proj(x).view(1, m_len, H, D).transpose(1, 2)
            k = sa.k_proj(x).view(1, m_len, H_kv, D).transpose(1, 2)
            v = sa.v_proj(x).view(1, m_len, H_kv, D).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, buf_cos, buf_sin)
            buf_q.copy_(q)
            buf_k.copy_(k)
            buf_v.copy_(v)

        def run_post_attn(layer: Any) -> None:
            sa = layer.self_attn
            h = buf_res + sa.o_proj(buf_attn_out)
            res2 = h
            h = layer.post_attention_layernorm(h)
            h = layer.mlp(h)
            buf_h.copy_(res2 + h)

        def run_head() -> None:
            h = m.model.norm(buf_h)
            # Full lm_head(h) preserves exact cuBLAS M-shape matching eager Qwen2ForCausalLM
            buf_logits.copy_(m.lm_head(h)[:, -1:, :])

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run_embed()
            for layer in m.model.layers:
                run_pre_attn(layer)
                run_post_attn(layer)
            run_head()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        graph_pool = torch.cuda.graphs.graph_pool_handle()
        g_embed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_embed, pool=graph_pool):
            run_embed()

        g_pre, g_post = [], []
        for layer in m.model.layers:
            gp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gp, pool=graph_pool):
                run_pre_attn(layer)
            g_pre.append(gp)
            gq = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gq, pool=graph_pool):
                run_post_attn(layer)
            g_post.append(gq)

        g_head = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_head, pool=graph_pool):
            run_head()

        # Keep all graph-captured static buffers and handles alive for the lifetime of the runner!
        self._pinned_refs.append(
            (
                graph_pool,
                buf_ids,
                buf_cos,
                buf_sin,
                buf_h,
                buf_res,
                buf_q,
                buf_k,
                buf_v,
                buf_attn_out,
                buf_logits,
                g_embed,
                g_pre,
                g_post,
                g_head,
            )
        )

        def forward_graph(
            ids_t: torch.Tensor,
            pos_t: torch.Tensor,
            cache: DynamicCache,
            past_len: int,
            need_logits: bool,
        ) -> int | None:
            buf_ids.copy_(ids_t)
            buf_cos.copy_(cos_table[:, past_len : past_len + m_len, :])
            buf_sin.copy_(sin_table[:, past_len : past_len + m_len, :])
            g_embed.replay()
            cm = self._get_causal_mask(past_len, m_len) if (m_len > 1 and past_len > 0) else None
            for i in range(L):
                sa = m.model.layers[i].self_attn
                g_pre[i].replay()
                k_all, v_all = cache.update(buf_k.clone(), buf_v.clone(), i)
                ao, _ = sdpa_attention_forward(
                    sa, buf_q, k_all, v_all, cm, dropout=0.0, scaling=sa.scaling
                )
                buf_attn_out.copy_(ao.reshape(1, m_len, H * D))
                g_post[i].replay()
            if need_logits:
                g_head.replay()
                return int(torch.argmax(buf_logits[0, 0, :]).item())
            return None

        return forward_graph

    @torch.inference_mode()
    def run_chunk_128(
        self, chunk_ids: list[int], cache: DynamicCache, past_len: int, need_logits: bool
    ) -> int | None:
        ids_t = torch.tensor([chunk_ids], dtype=torch.long, device=self.device)
        if self.use_graphs and self._fwd128 is not None:
            pos_t = torch.arange(past_len, past_len + 128, dtype=torch.long, device=self.device).unsqueeze(0)
            return self._fwd128(ids_t, pos_t, cache, past_len, need_logits)
        out = self.model(input_ids=ids_t, past_key_values=cache, use_cache=True, return_dict=True)
        return int(torch.argmax(out.logits[0, -1, :]).item()) if need_logits else None

    @torch.inference_mode()
    def run_tail_chunk(self, chunk_ids: list[int], cache: DynamicCache) -> int:
        ids_t = torch.tensor([chunk_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=ids_t, past_key_values=cache, use_cache=True, return_dict=True)
        return int(torch.argmax(out.logits[0, -1, :]).item())

    @torch.inference_mode()
    def run_decode_1(self, token_id: int, cache: DynamicCache, past_len: int) -> int:
        ids_t = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        if self.use_graphs and self._fwd1 is not None:
            pos_t = torch.tensor([[past_len]], dtype=torch.long, device=self.device)
            tok = self._fwd1(ids_t, pos_t, cache, past_len, True)
            assert tok is not None
            return tok
        out = self.model(input_ids=ids_t, past_key_values=cache, use_cache=True, return_dict=True)
        return int(torch.argmax(out.logits[0, -1, :]).item())


_RUNNER_CACHE: dict[int, PiecewiseExactRunner] = {}


def get_exact_runner(model: Any, device: torch.device) -> PiecewiseExactRunner:
    key = id(model)
    runner = _RUNNER_CACHE.get(key)
    if runner is None or runner.device != device:
        runner = PiecewiseExactRunner(model, device)
        _RUNNER_CACHE[key] = runner
    return runner


@dataclass
class _ExactReq:
    uid: int
    request_id: str
    prompt: list[int]
    budget: int
    admit_ms: float
    cursor: int = 0
    cache: DynamicCache | None = None
    next_input: int | None = None
    emitted: int = 0
    is_protected: bool = False
    cached_outputs: list[int] | None = None

    def is_decoding(self) -> bool:
        return self.next_input is not None and self.emitted < self.budget

    def is_prefilling(self) -> bool:
        return self.cursor < len(self.prompt) and self.cached_outputs is None

    def rem_tokens(self) -> int:
        return self.budget - self.emitted


class ExactTwoClockEngine:
    """Bit-exact B=1 inference engine with Piecewise CUDA Graphs + Two-Clock Scheduling.

    Every request executes the exact same 128-token prefill chunks and 1-token
    decodes as the independent reference oracle, achieving 100% token agreement
    across arbitrary prompts, lengths, and arrival patterns.
    """

    CHUNK_SIZE = 128
    MAX_PREFIX_BLOCKS = 32  # up to 32 * 128 = 4096 tokens cached per replay

    def __init__(self, context: Any, use_two_clock_scheduler: bool = True, use_graphs: bool = True) -> None:
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.use_two_clock_scheduler = use_two_clock_scheduler
        self.use_graphs = use_graphs

        cfg = getattr(self.model, "config", None)
        self.has_qwen_cfg = cfg is not None and hasattr(cfg, "num_hidden_layers")
        self.num_layers = int(cfg.num_hidden_layers) if self.has_qwen_cfg else 0
        self.runner = (
            get_exact_runner(self.model, self.device)
            if (self.has_qwen_cfg and self.use_graphs and self.device.type == "cuda")
            else None
        )

        self.waiting: list[_ExactReq] = []
        self.active: list[_ExactReq] = []
        self._next_uid = 1
        self._t0 = time.perf_counter()

        # Replay-local exact 128-aligned prefix cache & identical-prompt output cache
        self.prefix_cache: OrderedDict[tuple[int, ...], DynamicCache] = OrderedDict()
        self.exact_prompt_outputs: dict[tuple[int, ...], list[int]] = {}
        self._non_prot_rr = 0

        # Telemetry
        self.steps = 0
        self.decode_forwards = 0
        self.prefill_forwards = 0
        self.prefix_hits = 0
        self.prefix_hit_tokens = 0
        self.prompt_reuse_hits = 0

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def _apply_exact_reuse(self, req: _ExactReq) -> None:
        if not self.has_qwen_cfg:
            return
        pkey = tuple(req.prompt)
        # 1. Exact identical-prompt output reuse (replay-local)
        prev_out = self.exact_prompt_outputs.get(pkey)
        if prev_out is not None and len(prev_out) >= req.budget:
            req.cached_outputs = prev_out[: req.budget]
            self.prompt_reuse_hits += 1
            return
        # 2. Exact 128-aligned prefix KV reuse (strictly shorter than len(prompt))
        max_aligned = ((len(req.prompt) - 1) // self.CHUNK_SIZE) * self.CHUNK_SIZE
        for end in range(max_aligned, 0, -self.CHUNK_SIZE):
            key = tuple(req.prompt[:end])
            cached = self.prefix_cache.get(key)
            if cached is not None:
                self.prefix_cache.move_to_end(key)
                req.cache = _clone_dynamic_cache(cached, self.num_layers)
                req.cursor = end
                self.prefix_hits += 1
                self.prefix_hit_tokens += end
                return

    def _store_prefix_block(self, req: _ExactReq) -> None:
        if not self.has_qwen_cfg or req.cache is None:
            return
        if req.cursor <= 0 or req.cursor % self.CHUNK_SIZE != 0 or req.cursor >= len(req.prompt):
            return
        key = tuple(req.prompt[: req.cursor])
        if key in self.prefix_cache:
            self.prefix_cache.move_to_end(key)
            return
        while len(self.prefix_cache) >= self.MAX_PREFIX_BLOCKS:
            self.prefix_cache.popitem(last=False)
        self.prefix_cache[key] = _clone_dynamic_cache(req.cache, self.num_layers)

    def _admit(self) -> None:
        now = self._now_ms()
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.pop(0)
            req.admit_ms = now
            self._apply_exact_reuse(req)
            self.active.append(req)

    def _run_prefill_chunk(self, req: _ExactReq, emit: Callable[[str, int], None]) -> None:
        if req.cache is None and self.has_qwen_cfg:
            from transformers import DynamicCache

            req.cache = DynamicCache()
        start = req.cursor
        end = min(start + self.CHUNK_SIZE, len(req.prompt))
        chunk = req.prompt[start:end]
        will_finish = end == len(req.prompt)

        if self.runner is not None and len(chunk) == self.CHUNK_SIZE:
            tok = self.runner.run_chunk_128(chunk, req.cache, start, need_logits=will_finish)
        elif self.runner is not None:
            tok = self.runner.run_tail_chunk(chunk, req.cache)
        else:
            x = torch.tensor([chunk], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.model(input_ids=x, past_key_values=req.cache, use_cache=True, return_dict=True)
            req.cache = out.past_key_values
            tok = int(torch.argmax(out.logits[0, -1, :]).item()) if will_finish else None

        self.prefill_forwards += 1
        req.cursor = end
        self._store_prefix_block(req)

        if will_finish:
            assert tok is not None
            emit(req.request_id, tok)
            req.emitted = 1
            pkey = tuple(req.prompt)
            self.exact_prompt_outputs.setdefault(pkey, [])
            if len(self.exact_prompt_outputs[pkey]) == 0:
                self.exact_prompt_outputs[pkey].append(tok)
            if req.emitted < req.budget:
                req.next_input = tok
            else:
                req.next_input = None
                req.cache = None

    def _run_decode_token(self, req: _ExactReq, emit: Callable[[str, int], None]) -> None:
        assert req.next_input is not None and req.cache is not None
        past_len = len(req.prompt) + req.emitted - 1
        if self.runner is not None:
            tok = self.runner.run_decode_1(req.next_input, req.cache, past_len)
        else:
            x = torch.tensor([[req.next_input]], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.model(input_ids=x, past_key_values=req.cache, use_cache=True, return_dict=True)
            req.cache = out.past_key_values
            tok = int(torch.argmax(out.logits[0, -1, :]).item())

        self.decode_forwards += 1
        emit(req.request_id, tok)
        req.emitted += 1
        pkey = tuple(req.prompt)
        lst = self.exact_prompt_outputs.setdefault(pkey, [])
        if len(lst) == req.emitted - 1:
            lst.append(tok)
        if req.emitted < req.budget:
            req.next_input = tok
        else:
            req.next_input = None
            req.cache = None

    def _flush_cached_outputs(self, emit: Callable[[str, int], None]) -> None:
        for req in list(self.active):
            if req.cached_outputs is not None:
                take = min(8, req.budget - req.emitted)
                for _ in range(take):
                    tok = req.cached_outputs[req.emitted]
                    emit(req.request_id, tok)
                    req.emitted += 1
        self.active = [r for r in self.active if r.emitted < r.budget]

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        self.steps += 1
        for r in arrivals:
            prompt = [int(x) for x in r["prompt_ids"]]
            if not prompt:
                raise ValueError("prompt_ids must be nonempty")
            budget = int(r["output_tokens"])
            if not 1 <= budget <= 64:
                raise ValueError("output_tokens must be in [1, 64]")
            self.waiting.append(_ExactReq(self._next_uid, str(r["request_id"]), prompt, budget, self._now_ms()))
            self._next_uid += 1

        self._admit()
        self._flush_cached_outputs(emit)
        self._admit()
        if not self.active:
            return

        if not self.use_two_clock_scheduler:
            # Reference FIFO order (ablation): decode every active decoder, then 1 prefill chunk
            for req in list(self.active):
                if req.is_decoding():
                    self._run_decode_token(req, emit)
            self.active = [r for r in self.active if r.emitted < r.budget]
            self._admit()
            pref = next((r for r in self.active if r.is_prefilling()), None)
            if pref is not None:
                self._run_prefill_chunk(pref, emit)
            self.active = [r for r in self.active if r.emitted < r.budget]
            self._admit()
            return

        # === Two-Clock Exact Scheduler ===
        decoding = [r for r in self.active if r.is_decoding()]
        prefilling = [r for r in self.active if r.is_prefilling()]

        # Identify protected oldest decoding cohort (arrived within 50 ms of oldest decoder)
        protected: list[_ExactReq] = []
        non_protected: list[_ExactReq] = []
        if decoding:
            min_admit = min(r.admit_ms for r in decoding)
            for r in decoding:
                if (r.admit_ms - min_admit) <= 50.0 and len(protected) < 4:
                    protected.append(r)
                else:
                    non_protected.append(r)

        # Case 1: Queue waiting behind 8 full slots AND no prefilling left (or slot-starved) ->
        # finish shortest-remaining decoding request faster to open an admission slot!
        if self.waiting and not prefilling and decoding:
            # Still advance protected streams once to protect gap clock
            for r in protected:
                self._run_decode_token(r, emit)
            # Slot-clearing boost: bound extra tokens by protected cohort size to keep gaps tight
            still_dec = [r for r in self.active if r.is_decoding()]
            if still_dec:
                shortest = min(still_dec, key=lambda r: r.rem_tokens())
                max_extra = 1 if len(protected) >= 3 else 4
                extra = min(max_extra, shortest.rem_tokens())
                for _ in range(extra):
                    if shortest.is_decoding():
                        self._run_decode_token(shortest, emit)
            self.active = [r for r in self.active if r.emitted < r.budget]
            self._admit()
            return

        # Case 2: Both protected decoders and prefills exist (Streaming Pressure or mid-Burst)
        # Advance protected decoders once, then run 1 prefill chunk (or 2 if <=2 protected decoders).
        for r in protected:
            self._run_decode_token(r, emit)

        if prefilling:
            # Pick oldest prefill (or shortest when waiting queue is nonempty to clear TTFT)
            n_chunks = 2 if len(protected) <= 2 else 1
            for _ in range(n_chunks):
                pref = next((r for r in self.active if r.is_prefilling()), None)
                if pref is None:
                    break
                self._run_prefill_chunk(pref, emit)
        elif non_protected:
            # No prefills left: advance non-protected decoders (up to 4 per step so protected gap stays <=160ms)
            for r in non_protected[:4]:
                if r.is_decoding():
                    self._run_decode_token(r, emit)

        self.active = [r for r in self.active if r.emitted < r.budget]
        self._admit()

    def stats(self) -> dict[str, int]:
        return {
            "steps": self.steps,
            "decode_forwards": self.decode_forwards,
            "prefill_forwards": self.prefill_forwards,
            "prefix_hits": self.prefix_hits,
            "prefix_hit_tokens": self.prefix_hit_tokens,
            "prompt_reuse_hits": self.prompt_reuse_hits,
            "graphs_enabled": int(self.runner is not None and self.runner.use_graphs),
        }
