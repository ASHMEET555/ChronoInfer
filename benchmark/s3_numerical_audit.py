"""Session 3 Section 5: Deep audit of ALL Phase 1 mismatches + Phase 2 CUDA graph verification."""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, DynamicCache, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.driver import run_replay
from benchmark.oracle import run_oracle_request
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from benchmark.run_stress_50 import build_50_diverse_traces
from chronoinfer.config import EngineConfig, default_optimized_config
from chronoinfer.engine import ChronoInferEngine
from chronoinfer.exact_engine import get_exact_runner


@torch.inference_mode()
def inspect_oracle_at_pos(model, prompt_ids: list[int], target_pos: int) -> dict:
    """Run exact B=1 128-chunk oracle and return top-5 logits & margin at target_pos."""
    past = None
    pos = 0
    n = len(prompt_ids)
    logits = None
    while pos < n:
        end = min(pos + 128, n)
        out = model(input_ids=torch.tensor([prompt_ids[pos:end]], device="cuda"), past_key_values=past, use_cache=True)
        past = out.past_key_values
        if end == n:
            logits = out.logits[0, -1, :]
        pos = end
    assert logits is not None
    tok = int(torch.argmax(logits).item())
    history = [tok]
    for step in range(1, target_pos + 1):
        out = model(input_ids=torch.tensor([[tok]], device="cuda"), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1, :]
        tok = int(torch.argmax(logits).item())
        history.append(tok)

    top5 = torch.topk(logits, 5)
    return {
        "oracle_tok": tok,
        "oracle_history_before_pos": history[:-1],
        "top5_ids": top5.indices.tolist(),
        "top5_vals": [round(float(v), 5) for v in top5.values.tolist()],
        "margin": round(float(top5.values[0] - top5.values[1]), 6),
    }


def audit_phase1_mismatches(model, tokenizer) -> list[dict]:
    """Audit all 17 recorded Phase 1 mismatches from stress_50_compare.json + rnd-0 seed 7777."""
    s50_cmp = json.loads((ROOT / "results" / "stress_50_compare.json").read_text(encoding="utf-8"))
    mm_list = s50_cmp["aggressive_v1"]["mismatches"]
    traces = {t["name"]: t for t in build_50_diverse_traces(tokenizer, seed=9001, n_traces=50)}
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(model.config.eos_token_id), max_active=8)

    records = []
    for item in mm_list:
        tname = item["trace"]
        mm = item["first_mismatch"]
        rid = mm["request_id"]
        div_pos = int(mm["pos"])
        t = traces[tname]
        req = next(r for r in t["requests"] if r["request_id"] == rid)

        # 1. Exact oracle logits & margin at divergence position
        ora = inspect_oracle_at_pos(model, req["prompt_ids"], div_pos)
        ora_full = run_oracle_request(model, "cuda", req["prompt_ids"], int(req["output_tokens"]))

        # 2. Isolate mechanism: does it still diverge when (a) isolated single req, (b) no_spec, (c) no_prefix, (d) no_hybrid?
        iso_results = {}
        for tag, cfg, sub_reqs in [
            ("isolated_single_req", default_optimized_config(), [req]),
            ("no_speculative", EngineConfig(use_speculative=False), t["requests"]),
            ("no_prefix_cache", EngineConfig(use_prefix_cache=False), t["requests"]),
            ("no_packed_hybrid", EngineConfig(use_packed_hybrid=False), t["requests"]),
        ]:
            tr = run_replay(lambda c, _v, _cfg=cfg: ChronoInferEngine(c, _cfg), ctx, tag, sub_reqs, is_pressure=t["is_pressure"])
            got = tr["token_ids"][rid]
            first_d = next((i for i, (g, w) in enumerate(zip(got, ora_full)) if g != w), None)
            iso_results[tag] = {"exact": got == ora_full, "first_diff_pos": first_d, "got_at_div": got[div_pos] if div_pos < len(got) else None}

        # Categorize likely root cause
        if ora["margin"] <= 0.032:
            cause = "fp16_near_tie_1_to_2_ulp"
        elif ora["margin"] <= 0.065:
            cause = "fp16_close_margin_3_to_4_ulp"
        else:
            cause = "non_tie_investigate"

        rec = {
            "trace": tname,
            "category": t["category"],
            "request_id": rid,
            "prompt_len": len(req["prompt_ids"]),
            "output_tokens": int(req["output_tokens"]),
            "first_div_pos": div_pos,
            "phase": "final_prefill" if div_pos == 0 else "decode",
            "v1_got_tok": mm["got"],
            "oracle_want_tok": mm["want"],
            "oracle_top5_ids": ora["top5_ids"],
            "oracle_top5_vals": ora["top5_vals"],
            "oracle_margin": ora["margin"],
            "oracle_history_before_div": ora["oracle_history_before_pos"],
            "isolation": iso_results,
            "root_cause_class": cause,
        }
        records.append(rec)
        print(
            f"DIV {tname:24s} {rid:28s} pos={div_pos:2d} ({rec['phase']:13s}) "
            f"got={mm['got']:6d} want={mm['want']:6d} margin={ora['margin']:.5f} "
            f"iso_1req={iso_results['isolated_single_req']['exact']} no_spec={iso_results['no_speculative']['exact']} "
            f"no_hyb={iso_results['no_packed_hybrid']['exact']} -> {cause}",
            flush=True,
        )
    return records


@torch.inference_mode()
def verify_phase2_cuda_graphs(model) -> list[dict]:
    """Exhaustive bit-exact verification of PiecewiseExactRunner across prompt/cache lengths."""
    runner = get_exact_runner(model, torch.device("cuda"))
    L = int(model.config.num_hidden_layers)
    checks = []
    test_lengths = [1, 16, 127, 128, 129, 255, 256, 384, 512, 768]

    for plen in test_lengths:
        prompt = [100 + ((i * 37 + plen) % 40000) for i in range(plen)]
        # Eager reference (128-chunk + 8 decodes)
        ref_past = None
        pos = 0
        ref_toks = []
        while pos < plen:
            end = min(pos + 128, plen)
            out = model(input_ids=torch.tensor([prompt[pos:end]], device="cuda"), past_key_values=ref_past, use_cache=True)
            ref_past = out.past_key_values
            if end == plen:
                ref_toks.append(int(torch.argmax(out.logits[0, -1, :]).item()))
            pos = end
        for _ in range(7):
            out = model(input_ids=torch.tensor([[ref_toks[-1]]], device="cuda"), past_key_values=ref_past, use_cache=True)
            ref_past = out.past_key_values
            ref_toks.append(int(torch.argmax(out.logits[0, -1, :]).item()))

        # PiecewiseExactRunner
        dc = DynamicCache()
        pos = 0
        g_toks = []
        while pos + 128 <= plen:
            tok = runner.run_chunk_128(prompt[pos : pos + 128], dc, pos, need_logits=(pos + 128 == plen))
            pos += 128
            if pos == plen:
                assert tok is not None
                g_toks.append(tok)
        if pos < plen:
            g_toks.append(runner.run_tail_chunk(prompt[pos:], dc))
            pos = plen
        for _ in range(7):
            g_toks.append(runner.run_decode_1(g_toks[-1], dc, pos))
            pos += 1

        # Compare all 28 layers KV tensors at end of generation!
        max_k_diff = max((ref_past.layers[i].keys - dc.layers[i].keys).abs().max().item() for i in range(L))
        max_v_diff = max((ref_past.layers[i].values - dc.layers[i].values).abs().max().item() for i in range(L))
        row = {
            "prompt_len": plen,
            "final_kv_len": plen + 7,
            "tokens_exact": g_toks == ref_toks,
            "max_k_abs_diff": max_k_diff,
            "max_v_abs_diff": max_v_diff,
            "graphs_enabled": runner.use_graphs,
        }
        checks.append(row)
        print(f"GRAPH CHECK plen={plen:3d} kv={plen+7:3d}: exact={row['tokens_exact']} max_k_diff={max_k_diff} max_v_diff={max_v_diff}", flush=True)
    return checks


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()

    p1_divs = audit_phase1_mismatches(model, tokenizer)
    p2_graph_checks = verify_phase2_cuda_graphs(model)

    out_dir = ROOT / "results" / "session_03"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "phase1_stress50_divergences_count": len(p1_divs),
        "phase1_divergences": p1_divs,
        "phase2_cuda_graph_verification": p2_graph_checks,
        "phase2_all_zero_kv_diff": all(
            c["tokens_exact"] and c["max_k_abs_diff"] == 0.0 and c["max_v_abs_diff"] == 0.0
            for c in p2_graph_checks
        ),
    }
    (out_dir / "numerical_divergences.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved results/session_03/numerical_divergences.json", flush=True)


if __name__ == "__main__":
    main()
