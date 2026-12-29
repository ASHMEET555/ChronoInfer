"""Controlled ablation and hyperparameter sweep runner on Colab T4."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import aggregate_trials, compute_guards_and_speedup, evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from chronoinfer.baseline import OfficialBaselineEngine
from chronoinfer.config import EngineConfig, default_ablation_config, default_optimized_config
from chronoinfer.engine import ChronoInferEngine


def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


ABLATION_CONFIGS: dict[str, EngineConfig] = {
    "optimized": default_optimized_config(),
    "official_ablation_no_adaptive_sched": default_ablation_config(),
    "no_packed_hybrid": EngineConfig(use_packed_hybrid=False),
    "no_prefix_cache": EngineConfig(use_prefix_cache=False),
    "no_speculative": EngineConfig(use_speculative=False),
    "no_selective_lm_head": EngineConfig(use_selective_lm_head=False),
    "fixed_chunk_128": EngineConfig(use_adaptive_budget=False, fixed_prefill_budget=128),
    "no_srpf_fifo": EngineConfig(use_srpf_scheduling=False),
    "spec_k4": EngineConfig(spec_max_draft=4),
    "busy_budget_128_192": EngineConfig(busy_prefill_budget_low=128, busy_prefill_budget_high=192),
    "busy_budget_64_128": EngineConfig(busy_prefill_budget_low=64, busy_prefill_budget_high=128),
    "margin_guard_on": EngineConfig(use_margin_guard=True, margin_guard_threshold=0.08),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--inputs", type=Path, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=ROOT / "experiments" / "registry.jsonl")
    parser.add_argument("--out-csv", type=Path, default=ROOT / "experiments" / "matrix.csv")
    args = parser.parse_args()

    if args.inputs is not None and args.inputs.exists():
        workloads = json.loads(args.inputs.read_text(encoding="utf-8"))
    else:
        tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        workloads = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    oracles = {fam: compute_oracle_for_workload(model, device, workloads[fam]) for fam in ("burst", "pressure")}

    # Run baseline once for ratios
    base_aggs = {}
    for fam in ("burst", "pressure"):
        is_p = fam == "pressure"
        factory = lambda c, _v: OfficialBaselineEngine(c)
        run_warmup(factory, ctx, "baseline")
        evs = [evaluate_trial(run_replay(factory, ctx, "baseline", workloads[fam], is_p), oracles[fam], workloads[fam], is_p) for _ in range(args.trials)]
        base_aggs[fam] = aggregate_trials(evs, is_p)
        print(f"BASELINE {fam}: {base_aggs[fam]}", flush=True)

    selected = list(ABLATION_CONFIGS.keys())
    if args.only:
        selected = [k.strip() for k in args.only.split(",") if k.strip()]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    sha = get_git_sha()
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"

    rows = []
    for name in selected:
        cfg = ABLATION_CONFIGS[name]
        factory = lambda c, _v, _cfg=cfg: ChronoInferEngine(c, _cfg)
        run_warmup(factory, ctx, name)
        rec = {
            "experiment_id": f"{name}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "git_commit": sha,
            "configuration": name,
            "gpu_name": gpu_name,
            "model_revision": TARGET_REVISION,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "trials": args.trials,
            "optimization_flags": cfg.to_dict(),
        }
        for fam in ("burst", "pressure"):
            is_p = fam == "pressure"
            evs = []
            last_stats = {}
            for _ in range(args.trials):
                tr = run_replay(factory, ctx, name, workloads[fam], is_p)
                evs.append(evaluate_trial(tr, oracles[fam], workloads[fam], is_p))
                last_stats = tr.get("stats", {})
            agg = aggregate_trials(evs, is_p)
            vs = compute_guards_and_speedup(base_aggs[fam], agg, is_p)
            rec[fam] = {**agg, **vs, "stats": last_stats}

        with args.out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        row = {
            "configuration": name,
            "burst_exact": rec["burst"]["min_exact_fraction"],
            "burst_p95_ttft_ms": rec["burst"]["median_p95_ttft_ms"],
            "burst_makespan_ms": rec["burst"]["median_makespan_ms"],
            "burst_speedup": rec["burst"]["speedup"],
            "pressure_exact": rec["pressure"]["min_exact_fraction"],
            "pressure_p95_gap_ms": rec["pressure"]["median_p95_worst_gap_ms"],
            "pressure_p95_ttft_ms": rec["pressure"]["median_p95_ttft_ms"],
            "pressure_makespan_ms": rec["pressure"]["median_makespan_ms"],
            "pressure_speedup": rec["pressure"]["speedup"],
            "peak_vram_mib": max(rec["burst"]["median_peak_mib"], rec["pressure"]["median_peak_mib"]),
            "guard_passed": rec["burst"]["guard_passed"] and rec["pressure"]["guard_passed"],
        }
        rows.append(row)
        print(
            f"{name:34s} | Burst: exact={row['burst_exact']:.2f} ttft={row['burst_p95_ttft_ms']:7.1f}ms ({row['burst_speedup']:4.2f}x) | "
            f"Press: exact={row['pressure_exact']:.2f} gap={row['pressure_p95_gap_ms']:5.1f}ms ({row['pressure_speedup']:4.2f}x) "
            f"ttft={row['pressure_p95_ttft_ms']:6.1f}ms | peak={row['peak_vram_mib']:.0f}MiB",
            flush=True,
        )

    with args.out_csv.open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
