"""Session 4: Controlled Packed Hybrid Recovery Matrix & Layer-Level Numerical Diagnosis.

Executes on NVIDIA Tesla T4 (Qwen/Qwen2.5-1.5B @ 8faed761, FP16 SDPA):
1. Reproduces Session 1 (v1-public-best @ 24c0536) baseline.
2. Evaluates the 11-configuration controlled optimization matrix across:
   - Stage 1: Known failing regression fixtures (seed=7777 rnd-0 + natural near-tie)
   - Stage 2: Official Public Burst + Public Pressure
3. Runs layer-by-layer / QKV / logit-margin divergence diagnosis on the first failing
   packed candidate.
4. Saves `results/session_04/experiment_matrix.csv`, `numerical_divergences.json`, and
   `run_log.jsonl`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import evaluate_trial
from benchmark.oracle import compute_oracle_for_workload, run_oracle_request
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine
from chronoinfer.exact_engine import ExactConfig, ExactTwoClockEngine


def build_stage1_regression_workload(tokenizer, seed: int = 9001) -> list[dict]:
    """Use trace 0 (`t00_natural_burst`, known Phase 1 divergence r5@13) from stress_50."""
    # Inline minimal generator matching benchmark/run_stress_50.py trace 0
    import random

    prose = (
        "Modern operating systems separate mechanism from policy so that schedulers can evolve "
        "independently of low-level context switching. When I/O-bound interactive tasks share a "
        "processor with CPU-bound batch jobs, priority inversion and tail-latency spikes emerge "
        "unless preemption quanta remain tightly bounded. Historical time-sharing systems solved "
        "this with multilevel feedback queues, aging counters, and dynamic quantum allocation. "
        "In GPU inference servers, the exact same tension reappears between prompt prefill and "
        "autoregressive token generation. Memory bandwidth limits single-token decode while "
        "tensor cores saturate during long prompt ingestion. A poorly timed 768-token prompt can "
        "freeze every active user stream for hundreds of milliseconds if the runtime lacks "
        "chunked prefill or hybrid batching. Conversely, prioritizing decode unconditionally "
        "starves newly arrived queries and explodes time-to-first-token percentiles. Careful "
        "empirical profiling on the actual target accelerator reveals where kernel launch overhead "
        "crosses over into compute saturation, guiding adaptive step budgets that protect both "
        "responsiveness and total throughput without sacrificing deterministic greedy outputs."
    )
    rng = random.Random(seed)
    pool = tokenizer.encode(prose, add_special_tokens=False)
    reqs = []
    for i in range(10):
        plen = rng.choice([96, 128, 135, 192, 256, 320])
        start = rng.randint(0, max(0, len(pool) - 1))
        seq = ((pool[start:] + pool[:start]) * ((plen // max(1, len(pool))) + 2))[:plen]
        reqs.append(
            {
                "request_id": f"nat-{i}",
                "arrival_ms": 0.0 if i < 6 else float((i - 5) * 15),
                "prompt_ids": seq,
                "output_tokens": 24,
            }
        )
    return reqs


def build_matrix() -> list[tuple[str, str, EngineConfig | ExactConfig]]:
    """Controlled optimization matrix required by Session 4 Section 5 & 10."""
    return [
        ("M0_s1_original_packed", "packed", EngineConfig()),
        ("M1_no_speculative", "packed", EngineConfig(use_speculative=False)),
        (
            "M2_oracle_128_chunks",
            "packed",
            EngineConfig(oracle_aligned_prefill_chunks=True, prefix_block_size=128),
        ),
        (
            "M3_isolated_prefill_packed_decode",
            "packed",
            EngineConfig(isolate_prefill=True, oracle_aligned_prefill_chunks=True, prefix_block_size=128),
        ),
        (
            "M4_packed_prefill_exact_decode",
            "packed",
            EngineConfig(isolate_decode=True, use_speculative=False),
        ),
        ("M5_no_prefix_cache", "packed", EngineConfig(use_prefix_cache=False)),
        (
            "M6_native_causal_mask",
            "packed",
            EngineConfig(use_native_causal_mask=True),
        ),
        (
            "M7_persistent_arena_ref_shaped",
            "packed",
            EngineConfig(
                use_persistent_arena_ref_shaped=True,
                oracle_aligned_prefill_chunks=True,
                use_speculative=False,
                prefix_block_size=128,
            ),
        ),
        (
            "M8_exact_spec_verify",
            "packed",
            EngineConfig(use_exact_spec_verify=True, use_native_causal_mask=True),
        ),
        (
            "M9_exact_fallback_s3b_fixed",
            "exact",
            ExactConfig(use_fused_ops=True, use_float32_shadow=True, use_deadline_scheduler=True),
        ),
        (
            "M10_exact_fallback_no_fused",
            "exact",
            ExactConfig(use_fused_ops=False, use_float32_shadow=True, use_deadline_scheduler=True),
        ),
    ]


@torch.inference_mode()
def diagnose_first_divergence(model: Qwen2ForCausalLM, device: str, req: dict, got_tokens: list[int], oracle_tokens: list[int]) -> dict:
    """Record top-5 logits, top-2 margin, and layer-by-layer hidden/QKV diff at first mismatch."""
    div_pos = next((i for i, (a, b) in enumerate(zip(got_tokens, oracle_tokens)) if a != b), None)
    if div_pos is None:
        return {"request_id": req["request_id"], "diverged": False}

    prompt = [int(x) for x in req["prompt_ids"]]
    prefix = prompt + oracle_tokens[:div_pos]

    # 1. Oracle forward (128-token chunks, attention_mask=None)
    past = None
    for s in range(0, len(prompt), 128):
        x = torch.tensor([prompt[s : s + 128]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True, output_hidden_states=True)
        past = out.past_key_values
    for t in oracle_tokens[:div_pos]:
        x = torch.tensor([[t]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True, output_hidden_states=True)
        past = out.past_key_values
    oracle_logits = out.logits[0, -1, :].float()
    oracle_h = [h[0, -1, :].float() for h in out.hidden_states]

    # 2. Single-shot unchunked + 4D boolean mask forward (mimicking packed prefill)
    x_full = torch.tensor([prefix], dtype=torch.long, device=device)
    n = len(prefix)
    ar = torch.arange(n, device=device)
    mask_4d = (ar[None, :] <= ar[:, None]).view(1, 1, n, n)
    out_4d = model(
        input_ids=x_full,
        attention_mask={"full_attention": mask_4d},
        use_cache=False,
        return_dict=True,
        output_hidden_states=True,
    )
    cand_logits = out_4d.logits[0, -1, :].float()
    cand_h = [h[0, -1, :].float() for h in out_4d.hidden_states]

    top5_o = torch.topk(oracle_logits, 5)
    top5_c = torch.topk(cand_logits, 5)
    layer_diffs = [
        round(float((oh - ch).abs().max().item()), 6)
        for oh, ch in zip(oracle_h, cand_h)
    ]
    first_nonzero_layer = next((i for i, d in enumerate(layer_diffs) if d > 0.0), None)

    return {
        "request_id": req["request_id"],
        "prompt_len": len(prompt),
        "first_div_pos": div_pos,
        "phase": "final_prefill" if div_pos == 0 else "decode",
        "oracle_tok": int(oracle_tokens[div_pos]),
        "candidate_tok": int(got_tokens[div_pos]),
        "oracle_top5_ids": top5_o.indices.tolist(),
        "oracle_top5_vals": [round(v, 5) for v in top5_o.values.tolist()],
        "oracle_margin": round(float(top5_o.values[0] - top5_o.values[1]), 6),
        "cand_4d_top5_ids": top5_c.indices.tolist(),
        "cand_4d_top5_vals": [round(v, 5) for v in top5_c.values.tolist()],
        "max_logit_diff": round(float((oracle_logits - cand_logits).abs().max().item()), 6),
        "first_nonzero_hidden_layer": first_nonzero_layer,
        "layer_max_abs_diffs": layer_diffs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "session_04")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "run_log.jsonl"

    def log(event: dict) -> None:
        event["ts_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    pub = json.loads(args.inputs.read_text(encoding="utf-8"))
    burst_reqs = pub["burst"] if isinstance(pub["burst"], list) else pub["burst"]["requests"]
    press_reqs = pub["pressure"] if isinstance(pub["pressure"], list) else pub["pressure"]["requests"]
    stage1_reqs = build_stage1_regression_workload(tokenizer, seed=9001)

    oracle_burst = compute_oracle_for_workload(model, device, burst_reqs)
    oracle_press = compute_oracle_for_workload(model, device, press_reqs)
    oracle_s1 = compute_oracle_for_workload(model, device, stage1_reqs)

    rows = []
    divergences = []

    for name, kind, cfg in build_matrix():
        def factory(c, _v, _kind=kind, _cfg=cfg):
            if _kind == "exact":
                return ExactTwoClockEngine(c, config=_cfg)
            return ChronoInferEngine(c, config=_cfg)

        run_warmup(factory, ctx, "optimized")

        tr_s1 = run_replay(factory, ctx, "optimized", stage1_reqs, is_pressure=False)
        ev_s1 = evaluate_trial(tr_s1, oracle_s1, stage1_reqs, is_pressure=False)

        tr_b = run_replay(factory, ctx, "optimized", burst_reqs, is_pressure=False)
        ev_b = evaluate_trial(tr_b, oracle_burst, burst_reqs, is_pressure=False)

        tr_p = run_replay(factory, ctx, "optimized", press_reqs, is_pressure=True)
        ev_p = evaluate_trial(tr_p, oracle_press, press_reqs, is_pressure=True)

        st_b = tr_b.get("stats", {})
        st_p = tr_p.get("stats", {})
        row = {
            "config_name": name,
            "engine_kind": kind,
            "s1_exact": f"{ev_s1['exact_count']}/{ev_s1['total_requests']}",
            "burst_exact": f"{ev_b['exact_count']}/{ev_b['total_requests']}",
            "burst_p95_ttft_ms": round(ev_b["p95_ttft_ms"], 2),
            "burst_makespan_ms": round(ev_b["makespan_ms"], 2),
            "burst_forwards": st_b.get("forward_count", st_b.get("prefill_forwards", 0) + st_b.get("decode_forwards", 0)),
            "burst_peak_mib": round(ev_b["peak_allocated_mib"], 1),
            "press_exact": f"{ev_p['exact_count']}/{ev_p['total_requests']}",
            "press_p95_gap_ms": round(ev_p["p95_worst_gap_ms"], 2),
            "press_p95_ttft_ms": round(ev_p["p95_ttft_ms"], 2),
            "press_makespan_ms": round(ev_p["makespan_ms"], 2),
            "press_forwards": st_p.get("forward_count", st_p.get("prefill_forwards", 0) + st_p.get("decode_forwards", 0)),
            "press_peak_mib": round(ev_p["peak_allocated_mib"], 1),
            "spec_accepted_b": st_b.get("spec_accepted", 0),
            "spec_drafted_b": st_b.get("spec_drafted", 0),
        }
        rows.append(row)
        log({"event": "matrix_row", **row})
        print(
            f"{name:34s} | s1={row['s1_exact']} | burst={row['burst_exact']} {row['burst_p95_ttft_ms']:7.1f}ms "
            f"(fwd={row['burst_forwards']:3d}) | press={row['press_exact']} gap={row['press_p95_gap_ms']:6.1f}ms "
            f"(fwd={row['press_forwards']:3d}) | peak={row['press_peak_mib']:6.1f}MiB",
            flush=True,
        )

        # Diagnose first Stage 1 mismatch if present
        if ev_s1["exact_count"] < ev_s1["total_requests"] and len(divergences) < 3:
            for req in stage1_reqs:
                rid = req["request_id"]
                got = tr_s1["token_ids"][rid]
                orc = oracle_s1[rid]
                if got != orc:
                    diag = diagnose_first_divergence(model, device, req, got, orc)
                    diag["config_name"] = name
                    divergences.append(diag)
                    break

    csv_path = args.out_dir / "experiment_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    div_path = args.out_dir / "numerical_divergences.json"
    div_path.write_text(json.dumps({"divergences": divergences}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {csv_path} and {div_path}", flush=True)


if __name__ == "__main__":
    main()
