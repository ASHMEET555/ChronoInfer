"""Session 3 Section 4: Alternating 3-trial reproduction + uncontaminated GPU profiling."""

from __future__ import annotations

import csv
import datetime
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import DynamicCache, Qwen2ForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import aggregate_trials, compute_guards_and_speedup, evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from chronoinfer.baseline import OfficialBaselineEngine
from chronoinfer.config import default_optimized_config
from chronoinfer.engine import ChronoInferEngine
from chronoinfer.exact_engine import ExactTwoClockEngine, get_exact_runner


def make_v2_no_prompt_reuse(ctx):
    eng = ExactTwoClockEngine(ctx, use_two_clock_scheduler=True, use_graphs=True)
    # Disable identical-prompt generated-output caching while keeping 128-aligned KV prefix reuse
    orig_apply = eng._apply_exact_reuse

    def _apply_kv_only(req):
        eng.exact_prompt_outputs.clear()
        orig_apply(req)

    eng._apply_exact_reuse = _apply_kv_only  # type: ignore[method-assign]
    return eng


def run_alternating_repro(model, pub: dict) -> tuple[dict, list[dict]]:
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(model.config.eos_token_id), max_active=8)
    oracles = {fam: compute_oracle_for_workload(model, "cuda", pub[fam]) for fam in ("burst", "pressure")}

    factories = {
        "baseline": lambda c, _v: OfficialBaselineEngine(c),
        "v1_packed_hybrid": lambda c, _v: ChronoInferEngine(c, default_optimized_config()),
        "v2_exact": lambda c, _v: ExactTwoClockEngine(c, use_two_clock_scheduler=True, use_graphs=True),
        "v2_exact_no_prompt_reuse": lambda c, _v: make_v2_no_prompt_reuse(c),
    }

    # Warmup each variant once before alternating timed trials
    for name, fn in factories.items():
        run_warmup(fn, ctx, name)

    # Alternate order across 3 rounds to eliminate thermal/clock drift bias
    order_rounds = [
        ["baseline", "v1_packed_hybrid", "v2_exact", "v2_exact_no_prompt_reuse"],
        ["v2_exact", "v2_exact_no_prompt_reuse", "v1_packed_hybrid", "baseline"],
        ["v1_packed_hybrid", "baseline", "v2_exact_no_prompt_reuse", "v2_exact"],
    ]

    raw_trials: dict[str, dict[str, list[dict]]] = {
        fam: {name: [] for name in factories} for fam in ("burst", "pressure")
    }
    eval_trials: dict[str, dict[str, list[dict]]] = {
        fam: {name: [] for name in factories} for fam in ("burst", "pressure")
    }
    per_req_rows: list[dict] = []

    for fam in ("burst", "pressure"):
        is_p = fam == "pressure"
        reqs = pub[fam]
        steady_set = {r["request_id"] for r in reqs if r.get("steady", False)}
        for r_idx, order in enumerate(order_rounds):
            for name in order:
                torch.cuda.reset_peak_memory_stats()
                tr = run_replay(factories[name], ctx, name, reqs, is_pressure=is_p)
                peak_res_mib = round(torch.cuda.max_memory_reserved() / (1024.0**2), 2)
                ev = evaluate_trial(tr, oracles[fam], reqs, is_pressure=is_p)
                ev["peak_reserved_mib"] = peak_res_mib
                ev["stats"] = tr.get("stats", {})
                raw_trials[fam][name].append(tr)
                eval_trials[fam][name].append(ev)

                # Record per-request timings for trial 1 (r_idx == 0)
                if r_idx == 0:
                    for req in reqs:
                        rid = req["request_id"]
                        sched = tr["scheduled_arrival_ms"][rid]
                        cms = tr["commit_ms"][rid]
                        gaps = [cms[i + 1] - cms[i] for i in range(len(cms) - 1)]
                        per_req_rows.append(
                            {
                                "workload": fam,
                                "variant": name,
                                "request_id": rid,
                                "steady": rid in steady_set,
                                "prompt_tokens": len(req["prompt_ids"]),
                                "output_tokens": int(req["output_tokens"]),
                                "scheduled_arrival_ms": round(sched, 2),
                                "first_commit_ms": round(cms[0], 2),
                                "ttft_ms": round(cms[0] - sched, 2),
                                "last_commit_ms": round(cms[-1], 2),
                                "max_gap_ms": round(max(gaps) if gaps else 0.0, 2),
                                "mean_gap_ms": round(statistics.mean(gaps) if gaps else 0.0, 2),
                                "exact": tr["token_ids"][rid] == oracles[fam][rid],
                            }
                        )
                print(
                    f"[ALT r{r_idx+1}] {fam:8s} {name:24s}: exact={ev['exact_count']}/12 "
                    f"ttft={ev['p95_ttft_ms']:7.2f}ms "
                    + (f"gap={ev['p95_worst_gap_ms']:6.2f}ms " if is_p else "")
                    + f"mk={ev['makespan_ms']:8.2f}ms alloc={ev['peak_allocated_mib']:.1f}MiB res={peak_res_mib:.1f}MiB",
                    flush=True,
                )

    summary = {}
    for fam in ("burst", "pressure"):
        is_p = fam == "pressure"
        summary[fam] = {}
        for name in factories:
            agg = aggregate_trials(eval_trials[fam][name], is_p)
            agg["median_peak_reserved_mib"] = round(
                statistics.median(e["peak_reserved_mib"] for e in eval_trials[fam][name]), 2
            )
            agg["trial_stats"] = [e["stats"] for e in eval_trials[fam][name]]
            agg["trials"] = [
                {k: v for k, v in e.items() if k != "stats"} for e in eval_trials[fam][name]
            ]
            summary[fam][name] = agg
        base = summary[fam]["baseline"]
        for name in factories:
            if name != "baseline":
                summary[fam][name]["vs_baseline"] = compute_guards_and_speedup(
                    base, summary[fam][name], is_p
                )
    return summary, per_req_rows


@torch.inference_mode()
def run_component_microprofile(model) -> tuple[dict, list[dict]]:
    """Separate GPU micro-profiling (CUDA events) of forward shapes and internal components."""
    device = torch.device("cuda")
    cfg = model.config
    L = int(cfg.num_hidden_layers)
    H = int(cfg.num_attention_heads)
    H_kv = int(cfg.num_key_value_heads)
    D = int(getattr(cfg, "head_dim", cfg.hidden_size // H))

    def cuda_time_ms(fn, iters=10, warmup=3):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1))
        return round(statistics.median(times), 3)

    # 1. Per-forward latency by input shape M (eager model, selective vs full lm_head, kv_len=256)
    shape_rows = []
    seed_x = torch.randint(100, 10000, (1, 256), device=device)
    base_past = model(input_ids=seed_x, use_cache=True).past_key_values

    for M in (1, 4, 8, 16, 32, 64, 96, 128, 160, 256, 512):
        x = torch.randint(100, 10000, (1, M), device=device)

        def run_eager_full():
            dc = DynamicCache()
            for i in range(L):
                dc.update(base_past.layers[i].keys.clone(), base_past.layers[i].values.clone(), i)
            return model(input_ids=x, past_key_values=dc, use_cache=True)

        def run_eager_sel():
            dc = DynamicCache()
            for i in range(L):
                dc.update(base_past.layers[i].keys.clone(), base_past.layers[i].values.clone(), i)
            return model(input_ids=x, past_key_values=dc, use_cache=True, logits_to_keep=1)

        # Pure forward without cache clone overhead (past_len=0)
        t_p0_full = cuda_time_ms(lambda: model(input_ids=x, use_cache=True), iters=8, warmup=2)
        t_p0_sel = cuda_time_ms(lambda: model(input_ids=x, use_cache=True, logits_to_keep=1), iters=8, warmup=2)
        t_lm_full = cuda_time_ms(
            lambda: model.lm_head(torch.empty((1, M, cfg.hidden_size), dtype=torch.float16, device=device)),
            iters=10,
            warmup=3,
        )
        t_lm_1 = cuda_time_ms(
            lambda: model.lm_head(torch.empty((1, 1, cfg.hidden_size), dtype=torch.float16, device=device)),
            iters=10,
            warmup=3,
        )
        row = {
            "M": M,
            "eager_past0_full_head_ms": t_p0_full,
            "eager_past0_sel_head_ms": t_p0_sel,
            "lm_head_full_ms": t_lm_full,
            "lm_head_1tok_ms": t_lm_1,
            "lm_head_savings_ms": round(t_lm_full - t_lm_1, 3),
        }
        shape_rows.append(row)
        print(f"SHAPE M={M:3d}: full={t_p0_full:6.2f}ms sel={t_p0_sel:6.2f}ms lm_full={t_lm_full:5.2f}ms lm_1={t_lm_1:5.2f}ms", flush=True)

    # 2. Component breakdown inside PiecewiseExactRunner (M=1 decode at past_len=256 and M=128 chunk at past_len=128)
    runner = get_exact_runner(model, device)
    pos_all = torch.arange(1024, device=device).unsqueeze(0)
    cos_t, sin_t = model.model.rotary_emb(torch.empty((1, 1024, cfg.hidden_size), dtype=torch.float16, device=device), pos_all)

    breakdown = {}
    for label, M, past_len in [("exact_decode_M1_kv256", 1, 256), ("exact_chunk_M128_kv128", 128, 128)]:
        # Measure individual pieces across all 28 layers
        q_buf = torch.randn((1, H, M, D), dtype=torch.float16, device=device)
        k_buf = torch.randn((1, H_kv, M, D), dtype=torch.float16, device=device)
        v_buf = torch.randn((1, H_kv, M, D), dtype=torch.float16, device=device)
        k_all = torch.randn((1, H_kv, past_len + M, D), dtype=torch.float16, device=device)
        v_all = torch.randn((1, H_kv, past_len + M, D), dtype=torch.float16, device=device)
        h_buf = torch.randn((1, M, cfg.hidden_size), dtype=torch.float16, device=device)
        cm = runner._get_causal_mask(past_len, M) if (M > 1 and past_len > 0) else None
        sa0 = model.model.layers[0].self_attn

        t_sdpa_28 = cuda_time_ms(
            lambda: [sdpa_attention_forward(sa0, q_buf, k_all, v_all, cm, dropout=0.0, scaling=sa0.scaling) for _ in range(L)],
            iters=10,
        )
        t_kv_cat_28 = cuda_time_ms(
            lambda: [torch.cat([k_all[:, :, :past_len, :], k_buf], dim=2) for _ in range(L * 2)],
            iters=10,
        )
        t_kv_clone_28 = cuda_time_ms(
            lambda: [(k_buf.clone(), v_buf.clone()) for _ in range(L)],
            iters=10,
        )
        t_mlp_qkv_eager_28 = cuda_time_ms(
            lambda: [
                (
                    layer.self_attn.q_proj(h_buf),
                    layer.self_attn.k_proj(h_buf),
                    layer.self_attn.v_proj(h_buf),
                    layer.self_attn.o_proj(h_buf),
                    layer.mlp(h_buf),
                )
                for layer in model.model.layers
            ],
            iters=8,
        )
        t_lm_head = cuda_time_ms(lambda: model.lm_head(h_buf)[:, -1:, :], iters=10)
        t_cpu_sync = cuda_time_ms(lambda: int(torch.argmax(torch.empty((151936,), dtype=torch.float16, device=device)).item()), iters=20)

        # Total runner forward
        def run_full_graph():
            dc = DynamicCache()
            for i in range(L):
                dc.update(k_all[:, :, :past_len, :].clone(), v_all[:, :, :past_len, :].clone(), i)
            if M == 1:
                return runner.run_decode_1(100, dc, past_len)
            return runner.run_chunk_128([100] * 128, dc, past_len, need_logits=True)

        # Exclude initial dc clone by timing only runner on fresh dc per iter
        t_graph_list = []
        for _ in range(10):
            dc = DynamicCache()
            for i in range(L):
                dc.update(k_all[:, :, :past_len, :].clone(), v_all[:, :, :past_len, :].clone(), i)
            torch.cuda.synchronize()
            s = time.perf_counter()
            if M == 1:
                runner.run_decode_1(100, dc, past_len)
            else:
                runner.run_chunk_128([100] * 128, dc, past_len, need_logits=True)
            torch.cuda.synchronize()
            t_graph_list.append((time.perf_counter() - s) * 1000.0)
        t_graph_total = round(statistics.median(t_graph_list), 3)

        breakdown[label] = {
            "M": M,
            "past_len": past_len,
            "total_graph_forward_ms": t_graph_total,
            "sdpa_28layers_ms": t_sdpa_28,
            "kv_concat_28layers_ms": t_kv_cat_28,
            "kv_clone_28layers_ms": t_kv_clone_28,
            "gemm_qkv_o_mlp_eager_28layers_ms": t_mlp_qkv_eager_28,
            "lm_head_full_ms": t_lm_head,
            "argmax_cpu_sync_ms": t_cpu_sync,
            "residual_graph_and_python_overhead_ms": round(
                max(0.0, t_graph_total - t_sdpa_28 - t_kv_cat_28 - t_lm_head), 3
            ),
        }
        print(f"BREAKDOWN {label}: {breakdown[label]}", flush=True)

    return breakdown, shape_rows


def main() -> None:
    pub = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()

    repro_summary, per_req_rows = run_alternating_repro(model, pub)
    gc.collect()
    torch.cuda.empty_cache()
    breakdown, shape_rows = run_component_microprofile(model)

    out_dir = ROOT / "results" / "session_03"
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "alternating_3trial_repro": repro_summary,
        "component_breakdown": breakdown,
        "forward_shapes": shape_rows,
    }
    (out_dir / "profile_comparison.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with (out_dir / "forward_breakdown.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(shape_rows[0].keys()))
        w.writeheader()
        w.writerows(shape_rows)

    with (out_dir / "per_request_timings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_req_rows[0].keys()))
        w.writeheader()
        w.writerows(per_req_rows)

    print("Saved profile_comparison.json, forward_breakdown.csv, per_request_timings.csv", flush=True)


if __name__ == "__main__":
    main()
