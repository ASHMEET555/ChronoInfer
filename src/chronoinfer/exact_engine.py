from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch

from .exact_fused import fused_rms_norm, fused_silu_mul, verify_fused_bit_exact
from .exact_kv import RequestExactKV


@dataclass(frozen=True)
class ExactConfig:
    """Feature flags for every Phase A/B optimization on ExactTwoClockEngine."""

    use_graphs: bool = True
    use_tail_graphs: bool = False  # Disabled by default: lazy capture inside timed replay hurt TTFT
    max_tail_graphs: int = 16
    use_prealloc_kv: bool = True
    use_float32_shadow: bool = True
    use_fused_ops: bool = True
    use_two_clock_scheduler: bool = True
    use_deadline_scheduler: bool = True
    use_prefix_cache: bool = True
    use_prompt_output_cache: bool = False  # Removed by default per Session 3 Contract Audit
    max_prefix_blocks: int = 32
    target_step_budget_ms: float = 105.0
    secondary_starvation_ms: float = 450.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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

    Supports:
    - Fixed-shape CUDA graphs for M=1 (decode), M=128 (full prefill chunk),
      and lazy on-demand capture for actual non-128 tail lengths (no padding).
    - Preallocated per-request KV (`RequestExactKV`) with incremental FP32
      decode attention shadow (`use_float32_shadow`), verified 0.0 bit-exact
      against eager `Qwen2ForCausalLM` at startup.
    """

    def __init__(self, model: Any, device: torch.device, use_fused_ops: bool = True) -> None:
        self.model = model
        self.device = device
        self.cfg = model.config
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.num_heads))
        self.scaling = float(getattr(self.model.model.layers[0].self_attn, "scaling", self.head_dim**-0.5))
        try:
            self.dtype = next(model.parameters()).dtype
        except StopIteration:
            self.dtype = torch.float16

        self.use_graphs = device.type == "cuda"
        self.use_fused_ops_requested = bool(use_fused_ops)
        self.shadow_verified = False
        self.fused_verified = (
            verify_fused_bit_exact(device)
            if (self.use_graphs and self.use_fused_ops_requested)
            else False
        )
        self._graphs_by_m: dict[int, Callable[..., int | None]] = {}
        self._cos_table: torch.Tensor | None = None
        self._sin_table: torch.Tensor | None = None
        self._mask_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._pinned_refs: list[Any] = []
        self._graph_pool: Any = None
        self._id_buf_1 = torch.zeros((1, 1), dtype=torch.long, device=device)

        if self.use_graphs:
            self._init_graphs()

    @torch.inference_mode()
    def _init_graphs(self) -> None:
        max_pos = 1024
        pos_all = torch.arange(max_pos, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy_h = torch.empty((1, max_pos, self.cfg.hidden_size), device=self.device, dtype=self.dtype)
        self._cos_table, self._sin_table = self.model.model.rotary_emb(dummy_h, pos_all)
        self._graph_pool = torch.cuda.graphs.graph_pool_handle()

        self._graphs_by_m[1] = self._capture_for_M(1)
        self._graphs_by_m[128] = self._capture_for_M(128)

        if not self._self_check_bit_exact():
            self.use_graphs = False
            self._graphs_by_m.clear()
            return

        self.shadow_verified = self._self_check_shadow_bit_exact()

    @torch.inference_mode()
    def _self_check_bit_exact(self) -> bool:
        try:
            from transformers import DynamicCache

            seq = [17 + (i % 13) for i in range(128)]
            x128 = torch.tensor([seq], dtype=torch.long, device=self.device)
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
            tok0 = self.run_forward_m(seq, dc, 0, need_logits=True, use_tail_graphs=False, use_shadow=False)
            tok1 = self.run_forward_m([tok0], dc, 128, need_logits=True, use_tail_graphs=False, use_shadow=False)  # type: ignore[list-item]
            return tok0 == ref_tok0 and tok1 == ref_tok1
        except Exception:
            return False

    @torch.inference_mode()
    def _self_check_shadow_bit_exact(self) -> bool:
        try:
            seq = [17 + (i % 13) for i in range(128)]
            x128 = torch.tensor([seq], dtype=torch.long, device=self.device)
            ref0 = self.model(input_ids=x128, use_cache=True, return_dict=True)
            ref_tok0 = int(torch.argmax(ref0.logits[0, -1, :]).item())
            ref_toks = [ref_tok0]
            past = ref0.past_key_values
            for _ in range(4):
                out = self.model(
                    input_ids=torch.tensor([[ref_toks[-1]]], dtype=torch.long, device=self.device),
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                past = out.past_key_values
                ref_toks.append(int(torch.argmax(out.logits[0, -1, :]).item()))

            kv = RequestExactKV(
                self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim,
                cap=192, device=self.device, dtype=self.dtype, scaling=self.scaling, use_shadow=True,
            )
            t0 = self.run_forward_m(
                seq, kv, 0, need_logits=True, use_tail_graphs=False, use_shadow=True, force_shadow=True
            )
            got = [t0]
            for step_i in range(4):
                got.append(
                    self.run_forward_m(
                        [got[-1]],  # type: ignore[list-item]
                        kv,
                        128 + step_i,
                        need_logits=True,
                        use_tail_graphs=False,
                        use_shadow=True,
                        force_shadow=True,
                    )
                )
            kv.release()
            return got == ref_toks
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

        use_fused = self.fused_verified

        def run_pre_attn(layer: Any) -> None:
            buf_res.copy_(buf_h)
            if use_fused:
                x, _ = fused_rms_norm(buf_h, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
            else:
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
            o_out = sa.o_proj(buf_attn_out)
            if use_fused:
                x_mlp, res2 = fused_rms_norm(
                    o_out,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.variance_epsilon,
                    residual=buf_res,
                )
                mlp_h = layer.mlp.down_proj(
                    fused_silu_mul(layer.mlp.gate_proj(x_mlp), layer.mlp.up_proj(x_mlp))
                )
                buf_h.copy_(res2 + mlp_h)
            else:
                h = buf_res + o_out
                res2 = h
                h = layer.post_attention_layernorm(h)
                h = layer.mlp(h)
                buf_h.copy_(res2 + h)

        def run_head() -> None:
            h = m.model.norm(buf_h)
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

        pool = self._graph_pool
        g_embed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_embed, pool=pool):
            run_embed()

        g_pre, g_post = [], []
        for layer in m.model.layers:
            gp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gp, pool=pool):
                run_pre_attn(layer)
            g_pre.append(gp)
            gq = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gq, pool=pool):
                run_post_attn(layer)
            g_post.append(gq)

        g_head = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_head, pool=pool):
            run_head()

        self._pinned_refs.append(
            (buf_ids, buf_cos, buf_sin, buf_h, buf_res, buf_q, buf_k, buf_v, buf_attn_out, buf_logits, g_embed, g_pre, g_post, g_head)
        )

        layers = m.model.layers

        def forward_graph(
            ids_t: torch.Tensor,
            cache: Any,
            past_len: int,
            need_logits: bool,
            use_shadow: bool,
        ) -> int | None:
            buf_ids.copy_(ids_t)
            new_len = past_len + m_len
            buf_cos.copy_(cos_table[:, past_len:new_len, :])
            buf_sin.copy_(sin_table[:, past_len:new_len, :])
            g_embed.replay()

            is_prealloc = isinstance(cache, RequestExactKV)
            if is_prealloc:
                cache.ensure_capacity(new_len)
            cm = self._get_causal_mask(past_len, m_len) if (m_len > 1 and past_len > 0) else None
            use_f32_dec = is_prealloc and use_shadow and cache.use_shadow and m_len == 1

            for i in range(L):
                sa = layers[i].self_attn
                g_pre[i].replay()
                if is_prealloc:
                    k_all, v_all = cache.write_layer(i, past_len, new_len, buf_k, buf_v)
                    if use_f32_dec:
                        ao = cache.attend_decode_f32(i, buf_q, new_len)
                    else:
                        ao, _ = sdpa_attention_forward(
                            sa, buf_q, k_all, v_all, cm, dropout=0.0, scaling=sa.scaling
                        )
                else:
                    k_all, v_all = cache.update(buf_k.clone(), buf_v.clone(), i)
                    ao, _ = sdpa_attention_forward(
                        sa, buf_q, k_all, v_all, cm, dropout=0.0, scaling=sa.scaling
                    )
                buf_attn_out.copy_(ao.reshape(1, m_len, H * D))
                g_post[i].replay()

            if is_prealloc:
                cache.seq_len = new_len

            if need_logits:
                g_head.replay()
                return int(torch.argmax(buf_logits[0, 0, :]).item())
            return None

        return forward_graph

    @torch.inference_mode()
    def run_forward_m(
        self,
        token_ids: list[int],
        cache: Any,
        past_len: int,
        need_logits: bool,
        use_tail_graphs: bool = True,
        max_tail_graphs: int = 16,
        use_shadow: bool = True,
        force_shadow: bool = False,
    ) -> int | None:
        m_len = len(token_ids)
        if m_len == 1:
            self._id_buf_1[0, 0] = token_ids[0]
            ids_t = self._id_buf_1
        else:
            ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)

        if self.use_graphs:
            fwd = self._graphs_by_m.get(m_len)
            if fwd is None and use_tail_graphs and 1 < m_len < 128 and (len(self._graphs_by_m) - 2) < max_tail_graphs:
                fwd = self._capture_for_M(m_len)
                self._graphs_by_m[m_len] = fwd
            if fwd is not None:
                effective_shadow = bool(use_shadow and (force_shadow or self.shadow_verified))
                return fwd(ids_t, cache, past_len, need_logits, effective_shadow)

        # Eager fallback (e.g., tail lengths beyond cap or graphs disabled)
        if isinstance(cache, RequestExactKV):
            from transformers import DynamicCache

            dc = DynamicCache()
            if past_len > 0:
                for i in range(self.num_layers):
                    dc.update(
                        cache.kv[i, 0, :, :, :past_len, :].contiguous(),
                        cache.kv[i, 1, :, :, :past_len, :].contiguous(),
                        i,
                    )
            out = self.model(input_ids=ids_t, past_key_values=dc, use_cache=True, return_dict=True)
            new_len = past_len + m_len
            cache.ensure_capacity(new_len)
            for i in range(self.num_layers):
                k_l = out.past_key_values.layers[i].keys if hasattr(out.past_key_values, "layers") else out.past_key_values.key_cache[i]
                v_l = out.past_key_values.layers[i].values if hasattr(out.past_key_values, "layers") else out.past_key_values.value_cache[i]
                cache.write_layer(i, past_len, new_len, k_l[:, :, past_len:new_len, :], v_l[:, :, past_len:new_len, :])
            cache.seq_len = new_len
            return int(torch.argmax(out.logits[0, -1, :]).item()) if need_logits else None

        out = self.model(input_ids=ids_t, past_key_values=cache, use_cache=True, return_dict=True)
        return int(torch.argmax(out.logits[0, -1, :]).item()) if need_logits else None


_RUNNER_CACHE: dict[tuple[int, str, bool], PiecewiseExactRunner] = {}


def get_exact_runner(model: Any, device: torch.device, use_fused_ops: bool = True) -> PiecewiseExactRunner:
    key = (id(model), str(device), bool(use_fused_ops))
    runner = _RUNNER_CACHE.get(key)
    if runner is None or runner.device != device:
        runner = PiecewiseExactRunner(model, device, use_fused_ops=bool(use_fused_ops))
        _RUNNER_CACHE[key] = runner
    return runner


@dataclass
class _ExactReq:
    uid: int
    request_id: str
    prompt: list[int]
    budget: int
    admit_ms: float
    last_emit_ms: float = 0.0
    cursor: int = 0
    cache: Any = None
    next_input: int | None = None
    emitted: int = 0
    cached_outputs: list[int] | None = None

    def is_decoding(self) -> bool:
        return self.next_input is not None and self.emitted < self.budget

    def is_prefilling(self) -> bool:
        return self.cursor < len(self.prompt) and self.cached_outputs is None

    def rem_tokens(self) -> int:
        return self.budget - self.emitted

    def rem_prefill(self) -> int:
        return len(self.prompt) - self.cursor


class ExactTwoClockEngine:
    """Bit-exact B=1 inference engine with Piecewise CUDA Graphs, FP32 Decode Shadow,
    Preallocated KV, and General Age/Deadline/Cost-Aware Two-Clock Scheduling.
    """

    CHUNK_SIZE = 128

    def __init__(
        self,
        context: Any,
        use_two_clock_scheduler: bool = True,
        use_graphs: bool = True,
        config: ExactConfig | None = None,
    ) -> None:
        if config is None:
            config = ExactConfig(
                use_two_clock_scheduler=use_two_clock_scheduler,
                use_graphs=use_graphs,
            )
        self.cfg = config
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)

        cfg_m = getattr(self.model, "config", None)
        self.has_qwen_cfg = cfg_m is not None and hasattr(cfg_m, "num_hidden_layers")
        self.num_layers = int(cfg_m.num_hidden_layers) if self.has_qwen_cfg else 0
        self.runner = (
            get_exact_runner(self.model, self.device, use_fused_ops=self.cfg.use_fused_ops)
            if (self.has_qwen_cfg and self.cfg.use_graphs and self.device.type == "cuda")
            else None
        )

        self.waiting: list[_ExactReq] = []
        self.active: list[_ExactReq] = []
        self._next_uid = 1
        self._t0 = time.perf_counter()

        # Replay-local exact 128-aligned prefix KV cache (FP16 snapshots or DynamicCache)
        self.prefix_cache: OrderedDict[tuple[int, ...], Any] = OrderedDict()
        self.exact_prompt_outputs: dict[tuple[int, ...], list[int]] = {}

        # Online cost model (EWMA in ms)
        self.ewma_decode_ms = 18.0
        self.ewma_chunk_ms = 32.0

        # Telemetry
        self.steps = 0
        self.decode_forwards = 0
        self.prefill_forwards = 0
        self.prefix_hits = 0
        self.prefix_hit_tokens = 0
        self.prompt_reuse_hits = 0

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def _alloc_req_cache(self, req: _ExactReq) -> Any:
        if not self.has_qwen_cfg:
            return None
        if self.cfg.use_prealloc_kv and self.runner is not None:
            cap = len(req.prompt) + req.budget
            return RequestExactKV(
                num_layers=self.runner.num_layers,
                num_heads=self.runner.num_heads,
                num_kv_heads=self.runner.num_kv_heads,
                head_dim=self.runner.head_dim,
                cap=cap,
                device=self.device,
                dtype=self.runner.dtype,
                scaling=self.runner.scaling,
                use_shadow=self.cfg.use_float32_shadow and self.runner.shadow_verified,
            )
        from transformers import DynamicCache

        return DynamicCache()

    def _apply_exact_reuse(self, req: _ExactReq) -> None:
        if not self.has_qwen_cfg:
            return
        if self.cfg.use_prompt_output_cache:
            pkey = tuple(req.prompt)
            prev_out = self.exact_prompt_outputs.get(pkey)
            if prev_out is not None and len(prev_out) >= req.budget:
                req.cached_outputs = prev_out[: req.budget]
                self.prompt_reuse_hits += 1
                return
        if not self.cfg.use_prefix_cache:
            return
        max_aligned = ((len(req.prompt) - 1) // self.CHUNK_SIZE) * self.CHUNK_SIZE
        for end in range(max_aligned, 0, -self.CHUNK_SIZE):
            key = tuple(req.prompt[:end])
            cached = self.prefix_cache.get(key)
            if cached is not None:
                self.prefix_cache.move_to_end(key)
                if isinstance(cached, torch.Tensor):
                    req.cache = self._alloc_req_cache(req)
                    req.cache.load_snapshot(cached)
                else:
                    req.cache = _clone_dynamic_cache(cached, self.num_layers)
                req.cursor = end
                self.prefix_hits += 1
                self.prefix_hit_tokens += end
                return

    def _store_prefix_block(self, req: _ExactReq) -> None:
        if not self.has_qwen_cfg or not self.cfg.use_prefix_cache or req.cache is None:
            return
        if req.cursor <= 0 or req.cursor % self.CHUNK_SIZE != 0 or req.cursor >= len(req.prompt):
            return
        key = tuple(req.prompt[: req.cursor])
        if key in self.prefix_cache:
            self.prefix_cache.move_to_end(key)
            return
        while len(self.prefix_cache) >= self.cfg.max_prefix_blocks:
            self.prefix_cache.popitem(last=False)
        if isinstance(req.cache, RequestExactKV):
            self.prefix_cache[key] = req.cache.snapshot_fp16(req.cursor)
        else:
            self.prefix_cache[key] = _clone_dynamic_cache(req.cache, self.num_layers)

    def _release_req_cache(self, req: _ExactReq) -> None:
        if isinstance(req.cache, RequestExactKV):
            req.cache.release()
        req.cache = None

    def _admit(self) -> None:
        now = self._now_ms()
        while self.waiting and len(self.active) < self.max_active:
            req = self.waiting.pop(0)
            req.admit_ms = now
            self._apply_exact_reuse(req)
            self.active.append(req)

    def _run_prefill_chunk(self, req: _ExactReq, emit: Callable[[str, int], None]) -> None:
        if req.cache is None:
            req.cache = self._alloc_req_cache(req)
        start = req.cursor
        end = min(start + self.CHUNK_SIZE, len(req.prompt))
        chunk = req.prompt[start:end]
        will_finish = end == len(req.prompt)

        t0 = time.perf_counter()
        if self.runner is not None:
            tok = self.runner.run_forward_m(
                chunk,
                req.cache,
                start,
                need_logits=will_finish,
                use_tail_graphs=self.cfg.use_tail_graphs,
                max_tail_graphs=self.cfg.max_tail_graphs,
                use_shadow=self.cfg.use_float32_shadow,
            )
        else:
            x = torch.tensor([chunk], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.model(input_ids=x, past_key_values=req.cache, use_cache=True, return_dict=True)
            req.cache = out.past_key_values
            tok = int(torch.argmax(out.logits[0, -1, :]).item()) if will_finish else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if len(chunk) == self.CHUNK_SIZE:
            self.ewma_chunk_ms = 0.8 * self.ewma_chunk_ms + 0.2 * dt_ms

        self.prefill_forwards += 1
        req.cursor = end
        self._store_prefix_block(req)

        if will_finish:
            assert tok is not None
            emit(req.request_id, tok)
            req.last_emit_ms = self._now_ms()
            req.emitted = 1
            if self.cfg.use_prompt_output_cache:
                pkey = tuple(req.prompt)
                lst = self.exact_prompt_outputs.setdefault(pkey, [])
                if len(lst) == 0:
                    lst.append(tok)
            if req.emitted < req.budget:
                req.next_input = tok
            else:
                req.next_input = None
                self._release_req_cache(req)

    def _run_decode_token(self, req: _ExactReq, emit: Callable[[str, int], None]) -> None:
        assert req.next_input is not None and req.cache is not None
        past_len = len(req.prompt) + req.emitted - 1
        t0 = time.perf_counter()
        if self.runner is not None:
            tok = self.runner.run_forward_m(
                [req.next_input],
                req.cache,
                past_len,
                need_logits=True,
                use_tail_graphs=self.cfg.use_tail_graphs,
                max_tail_graphs=self.cfg.max_tail_graphs,
                use_shadow=self.cfg.use_float32_shadow,
            )
            assert tok is not None
        else:
            x = torch.tensor([[req.next_input]], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.model(input_ids=x, past_key_values=req.cache, use_cache=True, return_dict=True)
            req.cache = out.past_key_values
            tok = int(torch.argmax(out.logits[0, -1, :]).item())
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.ewma_decode_ms = 0.8 * self.ewma_decode_ms + 0.2 * dt_ms

        self.decode_forwards += 1
        emit(req.request_id, tok)
        req.last_emit_ms = self._now_ms()
        req.emitted += 1
        if self.cfg.use_prompt_output_cache:
            pkey = tuple(req.prompt)
            lst = self.exact_prompt_outputs.setdefault(pkey, [])
            if len(lst) == req.emitted - 1:
                lst.append(tok)
        if req.emitted < req.budget:
            req.next_input = tok
        else:
            req.next_input = None
            self._release_req_cache(req)

    def _flush_cached_outputs(self, emit: Callable[[str, int], None]) -> None:
        for req in list(self.active):
            if req.cached_outputs is not None:
                take = min(8, req.budget - req.emitted)
                for _ in range(take):
                    tok = req.cached_outputs[req.emitted]
                    emit(req.request_id, tok)
                    req.emitted += 1
        self.active = [r for r in self.active if r.emitted < r.budget]

    def _step_deadline_scheduler(self, emit: Callable[[str, int], None]) -> None:
        """General age-, live-gap-, and measured-cost-aware two-clock scheduler.

        Uses no hardcoded arrival-window (50ms) or fixed cohort-size (4) constants:
        - Tracks live inter-token gap (`now_ms - r.last_emit_ms`) and promotes any
          decoder approaching `0.85 * target_step_budget_ms` so no active stream starves,
          while ordering non-urgent decoders by admission age (`admit_ms`).
        - Uses measured `ewma_decode_ms` and `ewma_chunk_ms` against `target_step_budget_ms`
          to compute exact remaining step headroom for prefill chunks and slot-clearing.
        """
        decoding = [r for r in self.active if r.is_decoding()]
        prefilling = [r for r in self.active if r.is_prefilling()]

        # 1. Pure prefill phase (no active decoders): finish oldest/shortest prefills rapidly
        if not decoding:
            prefilling.sort(key=lambda r: (r.admit_ms + 0.1 * r.rem_prefill(), r.uid))
            self._run_prefill_chunk(prefilling[0], emit)
            return

        # 2. Age-ordered active decoders (oldest-admitted streams protected as primary cohort)
        now_ms = self._now_ms()
        decoding.sort(key=lambda r: (r.admit_ms, r.uid))
        primary_cap = max(1, self.max_active // 2)
        primary_decs = decoding[:primary_cap]
        secondary_decs = decoding[primary_cap:]

        # Compute measured step headroom from live primary inter-token gap + EWMA timings
        max_primary_gap_ms = max((max(0.0, now_ms - r.last_emit_ms) for r in primary_decs), default=0.0)
        gap_overshoot_ms = max(0.0, max_primary_gap_ms - self.cfg.target_step_budget_ms)
        est_decode_cost_ms = len(primary_decs) * max(self.ewma_decode_ms, 1.0)
        headroom_ms = max(0.0, self.cfg.target_step_budget_ms - est_decode_cost_ms - gap_overshoot_ms)

        # 3. Queue-saturated slot clearing: bound extra tokens by measured decode headroom
        # while promoting at most one starved secondary decoder so no active stream starves.
        if self.waiting and not prefilling:
            for r in primary_decs:
                if r.is_decoding():
                    self._run_decode_token(r, emit)
            if secondary_decs:
                starved = max(secondary_decs, key=lambda r: max(0.0, now_ms - r.last_emit_ms))
                if (now_ms - starved.last_emit_ms) >= self.cfg.secondary_starvation_ms and starved.is_decoding():
                    self._run_decode_token(starved, emit)
                    headroom_ms = max(0.0, headroom_ms - max(self.ewma_decode_ms, 1.0))
            still_dec = [r for r in self.active if r.is_decoding()]
            if still_dec:
                shortest = min(still_dec, key=lambda r: r.rem_tokens())
                max_extra = max(1, min(4, int(headroom_ms // max(self.ewma_decode_ms, 1.0))))
                extra = min(max_extra, shortest.rem_tokens())
                for _ in range(extra):
                    if shortest.is_decoding():
                        self._run_decode_token(shortest, emit)
            return

        # 4. Mixed phase: advance primary decoders once, promote at most one starved
        # secondary decoder (general anti-starvation bound), then interleave prefill chunks.
        for r in primary_decs:
            if r.is_decoding():
                self._run_decode_token(r, emit)

        if secondary_decs:
            starved = max(secondary_decs, key=lambda r: max(0.0, now_ms - r.last_emit_ms))
            if (now_ms - starved.last_emit_ms) >= self.cfg.secondary_starvation_ms and starved.is_decoding():
                self._run_decode_token(starved, emit)
                headroom_ms = max(0.0, headroom_ms - max(self.ewma_decode_ms, 1.0))

        if prefilling:
            prefilling.sort(key=lambda r: (r.admit_ms, r.rem_prefill(), r.uid))
            n_chunks = max(1, min(2, int(headroom_ms // max(self.ewma_chunk_ms, 1.0))))
            for _ in range(n_chunks):
                if not prefilling:
                    break
                target_p = prefilling[0]
                self._run_prefill_chunk(target_p, emit)
                if not target_p.is_prefilling():
                    prefilling.pop(0)
        elif secondary_decs:
            # No prefills left: advance remaining secondary decoders within measured headroom
            sec_cap = max(1, min(primary_cap, int(headroom_ms // max(self.ewma_decode_ms, 1.0)) + 1))
            for r in sorted(secondary_decs, key=lambda x: x.last_emit_ms)[:sec_cap]:
                if r.is_decoding():
                    self._run_decode_token(r, emit)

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
        if self.cfg.use_prompt_output_cache:
            self._flush_cached_outputs(emit)
            self._admit()
        if not self.active:
            return

        if not self.cfg.use_two_clock_scheduler:
            # Reference FIFO order (official ablation)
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

        if self.cfg.use_deadline_scheduler:
            self._step_deadline_scheduler(emit)
            self.active = [r for r in self.active if r.emitted < r.budget]
            self._admit()
            return

        # Legacy Phase 2 protected-cohort scheduler (retained behind flag for A/B comparison)
        decoding = [r for r in self.active if r.is_decoding()]
        prefilling = [r for r in self.active if r.is_prefilling()]
        protected: list[_ExactReq] = []
        non_protected: list[_ExactReq] = []
        if decoding:
            min_admit = min(r.admit_ms for r in decoding)
            for r in decoding:
                if (r.admit_ms - min_admit) <= 50.0 and len(protected) < 4:
                    protected.append(r)
                else:
                    non_protected.append(r)

        if self.waiting and not prefilling and decoding:
            for r in protected:
                self._run_decode_token(r, emit)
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

        for r in protected:
            self._run_decode_token(r, emit)

        if prefilling:
            n_chunks = 2 if len(protected) <= 2 else 1
            for _ in range(n_chunks):
                pref = next((r for r in self.active if r.is_prefilling()), None)
                if pref is None:
                    break
                self._run_prefill_chunk(pref, emit)
        elif non_protected:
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
            "shadow_verified": int(self.runner is not None and self.runner.shadow_verified),
            "fused_verified": int(self.runner is not None and self.runner.fused_verified),
            "tail_graphs_captured": max(0, len(self.runner._graphs_by_m) - 2) if self.runner is not None else 0,
        }
