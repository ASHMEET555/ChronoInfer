"""Session 3 Section 8: Independent 8-trace validation & 8-trace holdout simulated official scoring (3 trials)."""

from __future__ import annotations

import datetime
import json
import random
import statistics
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

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import aggregate_trials, compute_guards_and_speedup, evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from benchmark.run_stress_50 import DOMAIN_TEXTS
from chronoinfer.baseline import OfficialBaselineEngine
from chronoinfer.config import default_optimized_config
from chronoinfer.engine import ChronoInferEngine
from chronoinfer.exact_engine import ExactTwoClockEngine


def make_v2_no_prompt_reuse(ctx):
    eng = ExactTwoClockEngine(ctx, use_two_clock_scheduler=True, use_graphs=True)
    orig_apply = eng._apply_exact_reuse

    def _apply_kv_only(req):
        eng.exact_prompt_outputs.clear()
        orig_apply(req)

    eng._apply_exact_reuse = _apply_kv_only  # type: ignore[method-assign]
    return eng


def build_official_like_suite(tokenizer, seed: int, prefix_name: str) -> list[dict]:
    """Build 8 official-like hidden traces (4 Burst + 4 Pressure) within exact official bounds."""
    rng = random.Random(seed)
    pools = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in DOMAIN_TEXTS.items()}
    keys = list(pools.keys())
    eos_id = int(tokenizer.eos_token_id)

    def sample(kind: str, length: int) -> list[int]:
        if kind == "random":
            return [rng.randint(10, 120000) for _ in range(length)]
        base = pools[kind]
        st = rng.randint(0, max(0, len(base) - 1))
        seq = base[st:] + base[:st]
        while len(seq) < length:
            other = pools[rng.choice(keys)]
            ost = rng.randint(0, max(0, len(other) - 1))
            seq = seq + other[ost:] + other[:ost]
        return seq[:length]

    suite = []
    # 4 Burst traces
    # B1: Chunk-boundary + mixed domains + EOS inside prompt
    b1_lens = [127, 128, 129, 255, 256, 512, 768, 64, 32, 384]
    b1_reqs = []
    for i, ln in enumerate(b1_lens):
        p = sample(keys[i % len(keys)], ln)
        if i == 2:
            p[ln // 2] = eos_id
        b1_reqs.append({"request_id": f"{prefix_name}-b1-{i}", "arrival_ms": float((i // 3) * 70), "prompt_ids": p, "output_tokens": rng.choice([8, 16, 24]), "steady": False})
    suite.append({"name": f"{prefix_name}_burst_1_boundaries", "family": "burst", "is_pressure": False, "requests": b1_reqs})

    # B2: Queue saturation (14 requests > 8 active) with identical prompts + different budgets
    shared_p = sample("code", 256)
    b2_reqs = []
    for i in range(14):
        if i in (0, 5, 10):
            p = list(shared_p)
            out_t = [12, 24, 16][i // 5]
        elif i % 3 == 1:
            p = list(shared_p[:192]) + sample("prose", 64)
            out_t = 16
        else:
            p = sample(rng.choice(keys), rng.choice([96, 192, 384, 512]))
            out_t = rng.choice([8, 16, 20])
        b2_reqs.append({"request_id": f"{prefix_name}-b2-{i}", "arrival_ms": float((i // 4) * 90), "prompt_ids": p, "output_tokens": out_t, "steady": False})
    suite.append({"name": f"{prefix_name}_burst_2_queue_shared", "family": "burst", "is_pressure": False, "requests": b2_reqs})

    # B3: Multilingual + math + irregular arrivals
    b3_reqs = [
        {"request_id": f"{prefix_name}-b3-{i}", "arrival_ms": float(rng.choice([0, 0, 35, 110, 260, 500])), "prompt_ids": sample("multilingual" if i % 2 == 0 else "math", rng.choice([48, 128, 300, 640])), "output_tokens": rng.choice([6, 12, 24, 32]), "steady": False}
        for i in range(10)
    ]
    suite.append({"name": f"{prefix_name}_burst_3_multi_math", "family": "burst", "is_pressure": False, "requests": b3_reqs})

    # B4: Random valid token IDs + max output 64 on one request
    b4_reqs = [
        {"request_id": f"{prefix_name}-b4-{i}", "arrival_ms": float((i % 3) * 60), "prompt_ids": sample("random", rng.choice([64, 128, 256, 512])), "output_tokens": 64 if i == 0 else 16, "steady": False}
        for i in range(8)
    ]
    suite.append({"name": f"{prefix_name}_burst_4_random_maxout", "family": "burst", "is_pressure": False, "requests": b4_reqs})

    # 4 Pressure traces (4 steady at t=0 + delayed waves triggered on 4th commit)
    for p_idx in range(1, 5):
        steady_lens = [128, 128, 128, 128] if p_idx == 1 else [rng.choice([64, 128, 192, 256]) for _ in range(4)]
        steady_outs = [32, 32, 32, 32] if p_idx <= 2 else [rng.choice([20, 28, 36, 48]) for _ in range(4)]
        p_reqs = [
            {"request_id": f"{prefix_name}-p{p_idx}-s{i}", "arrival_ms": 0.0, "prompt_ids": sample(keys[(i + p_idx) % len(keys)], steady_lens[i]), "output_tokens": steady_outs[i], "steady": True}
            for i in range(4)
        ]
        n_del = 6 if p_idx < 4 else 8
        for j in range(n_del):
            dom = "random" if (p_idx == 4 and j % 2 == 0) else keys[(j + p_idx) % len(keys)]
            p_reqs.append(
                {
                    "request_id": f"{prefix_name}-p{p_idx}-d{j}",
                    "arrival_ms": float(0 if j == 0 else (j // 2) * 50),
                    "prompt_ids": sample(dom, rng.choice([384, 512, 768])),
                    "output_tokens": rng.choice([12, 16]),
                    "steady": False,
                }
            )
        suite.append({"name": f"{prefix_name}_pressure_{p_idx}", "family": "pressure", "is_pressure": True, "requests": p_reqs})

    return suite


def evaluate_suite(model, suite: list[dict], trials: int = 3) -> dict:
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(model.config.eos_token_id), max_active=8)
    factories = {
        "baseline": lambda c, _v: OfficialBaselineEngine(c),
        "v1_packed_hybrid": lambda c, _v: ChronoInferEngine(c, default_optimized_config()),
        "v2_exact": lambda c, _v: ExactTwoClockEngine(c, use_two_clock_scheduler=True, use_graphs=True),
        "v2_exact_no_prompt_reuse": lambda c, _v: make_v2_no_prompt_reuse(c),
    }
    for name, fn in factories.items():
        run_warmup(fn, ctx, name)

    per_trace = {}
    for t in suite:
        tname = t["name"]
        is_p = t["is_pressure"]
        reqs = t["requests"]
        oracle = compute_oracle_for_workload(model, "cuda", reqs)
        per_trace[tname] = {"family": t["family"], "variants": {}}
        for name, fn in factories.items():
            evs = [evaluate_trial(run_replay(fn, ctx, name, reqs, is_pressure=is_p), oracle, reqs, is_pressure=is_p) for _ in range(trials)]
            per_trace[tname]["variants"][name] = aggregate_trials(evs, is_p)
        base = per_trace[tname]["variants"]["baseline"]
        for name in factories:
            if name != "baseline":
                per_trace[tname]["variants"][name]["vs_baseline"] = compute_guards_and_speedup(
                    base, per_trace[tname]["variants"][name], is_p
                )
        v1_s = per_trace[tname]["variants"]["v1_packed_hybrid"]["vs_baseline"]
        v2_s = per_trace[tname]["variants"]["v2_exact"]["vs_baseline"]
        print(
            f"SUITE {tname:30s} | v1: ex={per_trace[tname]['variants']['v1_packed_hybrid']['min_exact_fraction']:.2f} "
            f"spd={v1_s['speedup']:4.2f}x pts={v1_s['trace_points_20']:5.2f} | "
            f"v2: ex={per_trace[tname]['variants']['v2_exact']['min_exact_fraction']:.2f} "
            f"spd={v2_s['speedup']:4.2f}x pts={v2_s['trace_points_20']:5.2f}",
            flush=True,
        )

    # Aggregate simulated official 70-point numerical score per variant
    scores = {}
    for name in ("v1_packed_hybrid", "v2_exact", "v2_exact_no_prompt_reuse"):
        ex_fracs = [per_trace[t["name"]]["variants"][name]["min_exact_fraction"] for t in suite]
        exact_pts = 30.0 * statistics.mean(ex_fracs)
        burst_pts = statistics.mean(
            per_trace[t["name"]]["variants"][name]["vs_baseline"]["trace_points_20"]
            for t in suite if t["family"] == "burst"
        )
        press_pts = statistics.mean(
            per_trace[t["name"]]["variants"][name]["vs_baseline"]["trace_points_20"]
            for t in suite if t["family"] == "pressure"
        )
        scores[name] = {
            "exact_points_30": round(exact_pts, 2),
            "burst_points_20": round(burst_pts, 2),
            "pressure_points_20": round(press_pts, 2),
            "total_numerical_70": round(exact_pts + burst_pts + press_pts, 2),
            "exact_traces": sum(1 for f in ex_fracs if f == 1.0),
            "total_traces": len(suite),
        }
    return {"scores": scores, "traces": per_trace}


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()

    val_suite = build_official_like_suite(tokenizer, seed=31415, prefix_name="val")
    holdout_suite = build_official_like_suite(tokenizer, seed=42424, prefix_name="hold")

    print("=== RUNNING 8-TRACE VALIDATION SUITE (3 trials each) ===", flush=True)
    val_res = evaluate_suite(model, val_suite, trials=3)
    print("VALIDATION SCORES:", json.dumps(val_res["scores"], indent=2), flush=True)

    print("\n=== RUNNING 8-TRACE HOLDOUT SUITE (3 trials each) ===", flush=True)
    hold_res = evaluate_suite(model, holdout_suite, trials=3)
    print("HOLDOUT SCORES:", json.dumps(hold_res["scores"], indent=2), flush=True)

    out_dir = ROOT / "results" / "session_03"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "validation_seed": 31415,
        "holdout_seed": 42424,
        "validation": val_res,
        "holdout": hold_res,
    }
    (out_dir / "simulated_scores.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Saved results/session_03/simulated_scores.json", flush=True)


if __name__ == "__main__":
    main()
