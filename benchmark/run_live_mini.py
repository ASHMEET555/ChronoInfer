"""Live technical check mini-trace: 4 short burst + 4 steady streams followed by 2 long prompts."""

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

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from submission import make_engine


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    pub = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)

    # Mini-trace per evaluation.md: 4 short burst requests + 4 steady streams followed by 2 long prompts
    mini_burst = pub["burst"][:4]
    steady = [r for r in pub["pressure"] if r.get("steady", False)][:4]
    delayed = [r for r in pub["pressure"] if not r.get("steady", False)][:2]
    mini_pressure = steady + delayed

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    run_warmup(make_engine, ctx, "optimized")

    out = {}
    for name, reqs, is_p in [("mini_burst", mini_burst, False), ("mini_pressure", mini_pressure, True)]:
        oracle = compute_oracle_for_workload(model, device, reqs)
        tr = run_replay(make_engine, ctx, "optimized", reqs, is_pressure=is_p)
        ev = evaluate_trial(tr, oracle, reqs, is_pressure=is_p)
        out[name] = {"metrics": ev, "stats": tr["stats"], "scheduled_arrival_ms": tr["scheduled_arrival_ms"], "commit_ms": tr["commit_ms"]}
        gap_s = f" p95_gap={ev['p95_worst_gap_ms']}ms" if is_p else ""
        print(
            f"[LIVE MINI] {name:14s}: exact={ev['exact_count']}/{ev['total_requests']} "
            f"p95_ttft={ev['p95_ttft_ms']}ms{gap_s} makespan={ev['makespan_ms']}ms "
            f"peak={ev['peak_allocated_mib']}MiB stats={tr['stats']}",
            flush=True,
        )

    out_path = ROOT / "results" / "live_mini_trace.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
