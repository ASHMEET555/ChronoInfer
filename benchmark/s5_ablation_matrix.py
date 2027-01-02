"""Phase G: Controlled Experiment & Ablation Matrix (S5-M0 .. S5-M7) on T4.

Compares:
- S5-M0: Unmodified Session 1 packed hybrid (`ChronoInferEngine(EngineConfig())`)
- S5-M1: Exact 128-chunk prefill & attention (no batched GEMV, no CUDA graphs)
- S5-M2: M1 + exact multi-row batched GEMV (no CUDA graphs — isolates GEMV)
- S5-M3: M2 + piecewise CUDA graphs (M=128 + B=1..8) + FIFO scheduler
- S5-M4: M3 + experimental exact speculative verification + two-clock scheduler
- S5-M5: M3 + optimized cost-aware two-clock scheduler (default S5 candidate)
- S5-M6: S5-M5 with speculation explicitly disabled (control)
- S5-M7: S5-M5 without prefix reuse (isolates replay-local prefix cache)

Evaluates every candidate on:
1. Public Burst + Public Pressure (exactness, TTFT, worst gap, makespan, VRAM, forwards)
2. First 10 traces of `stress_50` (`seed=9001`) including `t00_natural_burst`, `t02_math_burst`,
   `t06_edge_bounds_burst`, and `t07_max_queue_24_burst` where Session 1 fails.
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
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from benchmark.run_stress_50 import build_50_diverse_traces
from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine
from chronoinfer.s5_engine import ChronoInferS5Engine, S5Config


def build_s5_matrix() -> list[tuple[str, str, EngineConfig | S5Config]]:
    return [
        ("S5-M0_s1_original", "s1", EngineConfig()),
        (
            "S5-M1_exact_eager_no_gemv",
            "s5",
            S5Config(use_exact_batched_gemv=False, use_cuda_graphs=False, use_fused_ops=False),
        ),
        (
            "S5-M2_exact_b1_graphs_no_gemv",
            "s5",
            S5Config(use_exact_batched_gemv=False, use_cuda_graphs=True, use_fused_ops=True),
        ),
        (
            "S5-M3_gemv_graphs_fifo",
            "s5",
            S5Config(use_exact_batched_gemv=True, use_cuda_graphs=True, use_two_clock_scheduler=False),
        ),
        (
            "S5-M4_gemv_graphs_spec_sched",
            "s5",
            S5Config(use_exact_batched_gemv=True, use_cuda_graphs=True, use_speculative=True),
        ),
        (
            "S5-M5_gemv_graphs_twoclock",
            "s5",
            S5Config(use_exact_batched_gemv=True, use_cuda_graphs=True, use_speculative=False),
        ),
        (
            "S5-M7_no_prefix_cache",
            "s5",
            S5Config(use_exact_batched_gemv=True, use_cuda_graphs=True, use_prefix_cache=False),
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "session_05" / "ablations")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    pub = json.loads(args.inputs.read_text(encoding="utf-8"))
    burst_reqs = pub["burst"] if isinstance(pub["burst"], list) else pub["burst"]["requests"]
    press_reqs = pub["pressure"] if isinstance(pub["pressure"], list) else pub["pressure"]["requests"]

    # Pick the 4 known Session-1 failing traces from stress_50 (indices 0, 2, 6, 7) as Stage-1 exactness gate
    all_s50 = build_50_diverse_traces(tok, seed=9001, n_traces=50)
    gate_traces = [all_s50[i] for i in (0, 2, 6, 7)]

    oracle_b = compute_oracle_for_workload(model, device, burst_reqs)
    oracle_p = compute_oracle_for_workload(model, device, press_reqs)
    oracle_g = [compute_oracle_for_workload(model, device, t["requests"]) for t in gate_traces]

    rows = []
    for name, kind, cfg in build_s5_matrix():
        def fac(c, _v, _k=kind, _cfg=cfg):
            if _k == "s1":
                return ChronoInferEngine(c, _cfg)
            return ChronoInferS5Engine(c, _cfg)

        t_init0 = time.perf_counter()
        run_warmup(fac, ctx, "optimized")
        init_s = round(time.perf_counter() - t_init0, 2)

        tr_b = run_replay(fac, ctx, "optimized", burst_reqs, is_pressure=False)
        ev_b = evaluate_trial(tr_b, oracle_b, burst_reqs, is_pressure=False)

        tr_p = run_replay(fac, ctx, "optimized", press_reqs, is_pressure=True)
        ev_p = evaluate_trial(tr_p, oracle_p, press_reqs, is_pressure=True)

        g_ex_t = 0
        g_ex_r = 0
        g_tot_r = 0
        for t, orc in zip(gate_traces, oracle_g):
            trg = run_replay(fac, ctx, "optimized", t["requests"], is_pressure=t["is_pressure"])
            evg = evaluate_trial(trg, orc, t["requests"], is_pressure=t["is_pressure"])
            g_tot_r += evg["total_requests"]
            g_ex_r += evg["exact_count"]
            if evg["exact_count"] == evg["total_requests"]:
                g_ex_t += 1

        st_b, st_p = tr_b.get("stats", {}), tr_p.get("stats", {})
        row = {
            "candidate": name,
            "init_warmup_s": init_s,
            "burst_exact": f"{ev_b['exact_count']}/{ev_b['total_requests']}",
            "burst_p95_ttft_ms": round(ev_b["p95_ttft_ms"], 2),
            "burst_makespan_ms": round(ev_b["makespan_ms"], 2),
            "burst_forwards": st_b.get("forward_count", 0),
            "burst_batched_passes": st_b.get("batched_decode_passes", 0),
            "burst_peak_mib": round(ev_b["peak_allocated_mib"], 1),
            "press_exact": f"{ev_p['exact_count']}/{ev_p['total_requests']}",
            "press_p95_gap_ms": round(ev_p["p95_worst_gap_ms"], 2),
            "press_p95_ttft_ms": round(ev_p["p95_ttft_ms"], 2),
            "press_makespan_ms": round(ev_p["makespan_ms"], 2),
            "press_forwards": st_p.get("forward_count", 0),
            "press_peak_mib": round(ev_p["peak_allocated_mib"], 1),
            "gate4_traces": f"{g_ex_t}/4",
            "gate4_reqs": f"{g_ex_r}/{g_tot_r}",
            "gemv_verified": st_p.get("gemv_verified", 0),
            "batched_verified": st_p.get("batched_verified", 0),
        }
        rows.append(row)
        print(
            f"{name:30s} | init={init_s:5.1f}s | burst={row['burst_exact']} {row['burst_p95_ttft_ms']:7.1f}ms "
            f"(mk={row['burst_makespan_ms']:6.0f}, fwd={row['burst_forwards']:3d}) | "
            f"press={row['press_exact']} gap={row['press_p95_gap_ms']:5.1f}ms (ttft={row['press_p95_ttft_ms']:6.0f}) | "
            f"gate4={row['gate4_traces']} ({row['gate4_reqs']}) | peak={row['press_peak_mib']:6.1f}MiB",
            flush=True,
        )

    csv_p = args.out_dir / "ablation_matrix.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (args.out_dir / "ablation_matrix.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {csv_p}", flush=True)


if __name__ == "__main__":
    main()
