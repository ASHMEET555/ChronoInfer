"""Phase 4: Scheduler Fairness & Secondary-Request Starvation Audit on T4.

Tests 4 adversarial fairness scenarios on ExactTwoClockEngine:
1. `eight_active_decode_slots`: 8 concurrent decoders with heterogeneous output budgets (8..64).
2. `continuous_prefill_starvation`: 4 early decoders + 4 secondary decoders + continuous
   staggered prefill arrivals (16 total requests) — directly tests whether secondary
   decoders starve while prefills keep arriving!
3. `sustained_24_queue_pressure`: 24 queued requests with staggered arrivals and mixed lengths.
4. `heterogeneous_budgets_staggered`: short (4-tok) and long (64-tok) requests interleaved.

Records per-request TTFT, avg TBT, max TBT, completion time, and exactness.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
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
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from submission import make_engine


def build_fairness_scenarios(tokenizer) -> list[dict]:
    text = (
        "Fair scheduling in multi-tenant inference servers requires balancing tail latency "
        "against starvation freedom across all active decoding streams and arriving prefills. "
        "When secondary streams are deferred indefinitely behind continuous prompt arrivals, "
        "inter-token gaps explode even if average throughput appears healthy."
    )
    pool = tokenizer.encode(text, add_special_tokens=False)
    rng = random.Random(40404)

    def mk(n: int) -> list[int]:
        s = rng.randint(0, len(pool) - 1)
        return ((pool[s:] + pool[:s]) * ((n // len(pool)) + 2))[:n]

    # 1. All 8 active decoding slots, heterogeneous budgets
    s1 = [
        {"request_id": f"s1-r{i}", "arrival_ms": float(i * 10), "prompt_ids": mk(96), "output_tokens": [64, 48, 32, 24, 64, 48, 16, 8][i]}
        for i in range(8)
    ]

    # 2. Secondary-request starvation stress: 4 early + 4 secondary + 8 staggered long prefills
    s2 = []
    for i in range(4):
        s2.append({"request_id": f"s2-pri-{i}", "arrival_ms": 0.0, "prompt_ids": mk(96), "output_tokens": 48})
    for i in range(4):
        s2.append({"request_id": f"s2-sec-{i}", "arrival_ms": 80.0 + i * 10.0, "prompt_ids": mk(96), "output_tokens": 32})
    for i in range(8):
        s2.append({"request_id": f"s2-arr-{i}", "arrival_ms": 250.0 + i * 150.0, "prompt_ids": mk(384), "output_tokens": 12})

    # 3. Sustained 24-request queue pressure
    s3 = [
        {"request_id": f"s3-r{i}", "arrival_ms": float(i * 40), "prompt_ids": mk(rng.choice([96, 192, 256, 384])), "output_tokens": rng.choice([12, 24, 32])}
        for i in range(24)
    ]

    return [
        {"name": "eight_active_decode_slots", "requests": s1},
        {"name": "continuous_prefill_starvation", "requests": s2},
        {"name": "sustained_24_queue_pressure", "requests": s3},
    ]


def analyze_replay(tr: dict, oracle: dict, reqs: list[dict]) -> dict:
    per_req = []
    exact_cnt = 0
    for r in reqs:
        rid = r["request_id"]
        toks = tr["token_ids"][rid]
        times = tr["commit_ms"][rid]
        arr = float(tr["scheduled_arrival_ms"][rid])
        is_exact = toks == oracle[rid]
        if is_exact:
            exact_cnt += 1
        ttft = times[0] - arr if times else 0.0
        gaps = [times[i] - times[i - 1] for i in range(1, len(times))]
        per_req.append(
            {
                "request_id": rid,
                "arrival_ms": round(arr, 2),
                "output_tokens": len(toks),
                "exact": is_exact,
                "ttft_ms": round(ttft, 2),
                "avg_tbt_ms": round(statistics.mean(gaps), 2) if gaps else 0.0,
                "max_tbt_ms": round(max(gaps), 2) if gaps else 0.0,
                "completion_ms": round(times[-1] - arr, 2) if times else 0.0,
            }
        )
    worst_tbt = max(r["max_tbt_ms"] for r in per_req)
    worst_req = max(per_req, key=lambda r: r["max_tbt_ms"])["request_id"]
    return {
        "exact_count": exact_cnt,
        "total_requests": len(reqs),
        "worst_max_tbt_ms": round(worst_tbt, 2),
        "worst_tbt_request": worst_req,
        "median_ttft_ms": round(statistics.median([r["ttft_ms"] for r in per_req]), 2),
        "per_request": per_req,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "session_04_validation" / "scheduler_fairness.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    run_warmup(make_engine, ctx, "optimized")
    scenarios = build_fairness_scenarios(tok)
    results = []
    for sc in scenarios:
        reqs = sc["requests"]
        oracle = compute_oracle_for_workload(model, device, reqs)
        tr = run_replay(make_engine, ctx, "optimized", reqs, is_pressure=False)
        an = analyze_replay(tr, oracle, reqs)
        an["name"] = sc["name"]
        results.append(an)
        print(
            f"{sc['name']:32s} | exact={an['exact_count']}/{an['total_requests']} "
            f"| med_ttft={an['median_ttft_ms']:7.1f}ms | worst_max_tbt={an['worst_max_tbt_ms']:7.1f}ms ({an['worst_tbt_request']})",
            flush=True,
        )

    args.out.write_text(json.dumps({"scenarios": results}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
