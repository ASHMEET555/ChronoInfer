"""Deep root-cause diagnosis of stress_7777 random_tokens_burst rnd-0@0 mismatch."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.driver import run_replay
from benchmark.oracle import run_oracle_request
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from benchmark.run_stress import build_stress_traces
from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine


@torch.inference_mode()
def run_isolated_with_chunk_size(model, device, prompt_ids: list[int], chunk_size: int) -> dict:
    past = None
    pos = 0
    n = len(prompt_ids)
    logits = None
    while pos < n:
        end = min(pos + chunk_size, n)
        x = torch.tensor([prompt_ids[pos:end]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        if end == n:
            logits = out.logits[0, -1, :]
        pos = end
    assert logits is not None
    top5 = torch.topk(logits, 5)
    argmax_id = int(torch.argmax(logits).item())
    # Also grab last-layer K/V norms for comparison
    k_last = past.layers[-1].keys if hasattr(past, "layers") else past.key_cache[-1]
    v_last = past.layers[-1].values if hasattr(past, "layers") else past.value_cache[-1]
    return {
        "chunk_size": chunk_size,
        "argmax": argmax_id,
        "top5_ids": top5.indices.tolist(),
        "top5_vals": [round(float(v), 5) for v in top5.values.tolist()],
        "margin": round(float(top5.values[0] - top5.values[1]), 6),
        "logit_271": round(float(logits[271]), 5),
        "logit_220": round(float(logits[220]), 5),
        "k_last_sum": round(float(k_last.float().sum()), 4),
        "v_last_sum": round(float(v_last.float().sum()), 4),
    }


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    traces = build_stress_traces(tokenizer, seed=7777)
    _, reqs = traces["random_tokens_burst"]
    rnd0 = next(r for r in reqs if r["request_id"] == "rnd-0")
    prompt = list(rnd0["prompt_ids"])

    # Save exact failing input fixture for permanent regression test
    fixture_path = ROOT / "tests" / "fixtures" / "rnd0_seed7777.json"
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(json.dumps({"seed": 7777, "trace": "random_tokens_burst", "rnd0": rnd0, "all_reqs": reqs}, indent=2) + "\n", encoding="utf-8")

    device = "cuda"
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    report: dict = {"prompt_len": len(prompt), "chunk_sweep": {}, "engine_variants": {}}

    # 1. Isolated chunk size sweep (128 = official oracle, plus 64, 96, 160, 256, 300, 512, full)
    for cs in (64, 96, 128, 160, 256, 300, 512, len(prompt)):
        r = run_isolated_with_chunk_size(model, device, prompt, cs)
        report["chunk_sweep"][str(cs)] = r
        print(f"ISOLATED chunk={cs:3d}: argmax={r['argmax']} top3={r['top5_ids'][:3]} vals={r['top5_vals'][:3]} margin={r['margin']} (271={r['logit_271']}, 220={r['logit_220']})", flush=True)

    # 2. Compare isolated vs packed multi-request engine variants
    oracle_toks = run_oracle_request(model, device, prompt, int(rnd0["output_tokens"]))
    report["oracle_tokens"] = oracle_toks

    configs = {
        "isolated_arena_single_req": (EngineConfig(), [rnd0]),
        "packed_default_opt": (EngineConfig(), reqs),
        "packed_no_selective_lm_head": (EngineConfig(use_selective_lm_head=False), reqs),
        "packed_no_prefix_cache": (EngineConfig(use_prefix_cache=False), reqs),
        "packed_no_speculative": (EngineConfig(use_speculative=False), reqs),
        "packed_no_hybrid": (EngineConfig(use_packed_hybrid=False), reqs),
        "packed_fixed_128_1req": (EngineConfig(use_adaptive_budget=False, fixed_prefill_budget=128, max_prefill_reqs_per_step=1), reqs),
        "packed_idle128_busy128": (EngineConfig(idle_prefill_budget=128, busy_step_token_cap=128, busy_min_prefill_budget=128), reqs),
    }

    for name, (cfg, trace_reqs) in configs.items():
        tr = run_replay(lambda c, _v, _cfg=cfg: ChronoInferEngine(c, _cfg), ctx, name, trace_reqs, is_pressure=False)
        got = tr["token_ids"]["rnd-0"]
        exact = got == oracle_toks
        first_diff = next((i for i, (g, w) in enumerate(zip(got, oracle_toks)) if g != w), None)
        report["engine_variants"][name] = {
            "exact": exact,
            "first_diff_pos": first_diff,
            "got_0": got[0],
            "want_0": oracle_toks[0],
            "got_head": got[:5],
            "want_head": oracle_toks[:5],
        }
        print(f"ENGINE {name:28s}: exact={exact} got[0]={got[0]} want[0]={oracle_toks[0]} diff_pos={first_diff}", flush=True)

    # 3. Also test packed sequence length effect directly (prompt + dummy pad tokens from another uid)
    print("\n--- Packed M-length sweep with rnd-0 isolated in PackedKVArena ---", flush=True)
    report["packed_m_sweep"] = {}
    for extra in (0, 1, 4, 16, 32, 64, 128, 212):
        # Run rnd-0 in chunks of 128 vs full prompt, with `extra` tokens from uid=2 packed in the final step
        with torch.inference_mode():
            from chronoinfer.kv_arena import PackedKVArena
            cfg_m = model.config
            arena = PackedKVArena(
                num_layers=int(cfg_m.num_hidden_layers),
                num_kv_heads=int(cfg_m.num_key_value_heads),
                head_dim=int(getattr(cfg_m, "head_dim", cfg_m.hidden_size // cfg_m.num_attention_heads)),
                capacity=2048,
                dtype=torch.float16,
                device=torch.device(device),
            )
            # Prefill first (len(prompt) - 44) tokens in 128-chunks, then pack final chunk with `extra` uid=2 tokens
            pos = 0
            while pos + 128 < len(prompt):
                chunk = prompt[pos : pos + 128]
                arena.prepare_step([1] * len(chunk), {1})
                attn = arena.build_attention_mask(arena.used, len(chunk), 1)
                x = torch.tensor([chunk], dtype=torch.long, device=device)
                p = torch.tensor([list(range(pos, pos + len(chunk)))], dtype=torch.long, device=device)
                model(input_ids=x, attention_mask=attn, position_ids=p, past_key_values=arena, use_cache=True, logits_to_keep=1)
                arena.commit_step()
                pos += len(chunk)
            tail = prompt[pos:]
            packed_toks = tail + [100] * extra
            packed_pos = list(range(pos, len(prompt))) + list(range(extra))
            packed_uids = [1] * len(tail) + [2] * extra
            arena.prepare_step(packed_uids, {1, 2} if extra > 0 else {1})
            attn = arena.build_attention_mask(arena.used, len(packed_toks), 1 if extra == 0 else None)
            x = torch.tensor([packed_toks], dtype=torch.long, device=device)
            p = torch.tensor([packed_pos], dtype=torch.long, device=device)
            keep_t = torch.tensor([len(tail) - 1], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=attn, position_ids=p, past_key_values=arena, use_cache=True, logits_to_keep=keep_t)
            logits = out.logits[0, 0, :]
            top3 = torch.topk(logits, 3)
            am = int(torch.argmax(logits).item())
            report["packed_m_sweep"][str(len(packed_toks))] = {
                "extra": extra,
                "n_new": len(packed_toks),
                "argmax": am,
                "top3_ids": top3.indices.tolist(),
                "top3_vals": [round(float(v), 5) for v in top3.values.tolist()],
                "margin": round(float(top3.values[0] - top3.values[1]), 6),
                "logit_271": round(float(logits[271]), 5),
                "logit_220": round(float(logits[220]), 5),
            }
            print(f"PACKED final_chunk={len(tail)} + extra={extra:3d} (M={len(packed_toks):3d}): argmax={am} margin={float(top3.values[0]-top3.values[1]):.5f} 271={float(logits[271]):.4f} 220={float(logits[220]):.4f}", flush=True)

    out_path = ROOT / "results" / "diagnose_rnd0.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved diagnosis to {out_path}", flush=True)


if __name__ == "__main__":
    main()
