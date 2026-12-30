"""Session 3B Phase A: Individual feature-flag benchmark on Public Burst/Pressure + hard Burst traces."""

from __future__ import annotations

import datetime
import json
import sys
import time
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
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from benchmark.s3_validation_bench import build_official_like_suite
from chronoinfer.baseline import OfficialBaselineEngine
from chronoinfer.exact_engine import ExactConfig, ExactTwoClockEngine, _RUNNER_CACHE

PHASE_A_FLAGS: dict[str, ExactConfig] = {
    "v2_baseline_legacy_sched": ExactConfig(
        use_graphs=True,
        use_tail_graphs=False,
        use_prealloc_kv=False,
        use_float32_shadow=False,
        use_deadline_scheduler=False,
        use_prompt_output_cache=False,
    ),
    "A1_deadline_sched_only": ExactConfig(
        use_graphs=True,
        use_tail_graphs=False,
        use_prealloc_kv=False,
        use_float32_shadow=False,
        use_deadline_scheduler=True,
        use_prompt_output_cache=False,
    ),
    "A2_prealloc_kv_only": ExactConfig(
        use_graphs=True,
        use_tail_graphs=False,
        use_prealloc_kv=True,
        use_float32_shadow=False,
        use_deadline_scheduler=False,
        use_prompt_output_cache=False,
    ),
    "A3_prealloc_kv_plus_f32_shadow": ExactConfig(
        use_graphs=True,
        use_tail_graphs=False,
        use_prealloc_kv=True,
        use_float32_shadow=True,
        use_deadline_scheduler=False,
        use_prompt_output_cache=False,
    ),
    "A4_tail_graphs_only": ExactConfig(
        use_graphs=True,
        use_tail_graphs=True,
        use_prealloc_kv=False,
        use_float32_shadow=False,
        use_deadline_scheduler=False,
        use_prompt_output_cache=False,
    ),
    "A5_all_phase_a_combined": ExactConfig(
        use_graphs=True,
        use_tail_graphs=True,
        use_prealloc_kv=True,
        use_float32_shadow=True,
        use_deadline_scheduler=True,
        use_prompt_output_cache=False,
    ),
}


def main() -> None:
    pub = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    val_b3 = next(t for t in build_official_like_suite(tok, seed=31415, prefix_name="val") if t["name"] == "val_burst_3_multi_math")
    hold_b4 = next(t for t in build_official_like_suite(tok, seed=42424, prefix_name="hold") if t["name"] == "hold_burst_4_random_maxout")

    workloads = [
        ("pub_burst", False, pub["burst"]),
        ("pub_pressure", True, pub["pressure"]),
        ("val_burst_3", False, val_b3["requests"]),
        ("hold_burst_4", False, hold_b4["requests"]),
    ]

    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to("cuda").eval()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=int(model.config.eos_token_id), max_active=8)

    oracles = {wname: compute_oracle_for_workload(model, "cuda", reqs) for wname, _, reqs in workloads}

    # Baseline once for speedup ratios
    base_res = {}
    run_warmup(lambda c, _v: OfficialBaselineEngine(c), ctx, "baseline")
    for wname, is_p, reqs in workloads:
        tr = run_replay(lambda c, _v: OfficialBaselineEngine(c), ctx, "baseline", reqs, is_pressure=is_p)
        base_res[wname] = evaluate_trial(tr, oracles[wname], reqs, is_pressure=is_p)
    print(
        f"BASELINE | pub_burst={base_res['pub_burst']['p95_ttft_ms']}ms | "
        f"pub_press_gap={base_res['pub_pressure']['p95_worst_gap_ms']}ms | "
        f"val_b3={base_res['val_burst_3']['p95_ttft_ms']}ms | hold_b4={base_res['hold_burst_4']['p95_ttft_ms']}ms",
        flush=True,
    )

    results = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "baseline": base_res, "configs": {}}
    for cname, cfg in PHASE_A_FLAGS.items():
        factory = lambda c, _v, _cfg=cfg: ExactTwoClockEngine(c, config=_cfg)
        run_warmup(factory, ctx, cname)
        c_out = {"config": cfg.to_dict(), "workloads": {}}
        for wname, is_p, reqs in workloads:
            tr = run_replay(factory, ctx, cname, reqs, is_pressure=is_p)
            ev = evaluate_trial(tr, oracles[wname], reqs, is_pressure=is_p)
            b_m = base_res[wname]["p95_worst_gap_ms"] if is_p else base_res[wname]["p95_ttft_ms"]
            t_m = ev["p95_worst_gap_ms"] if is_p else ev["p95_ttft_ms"]
            ev["speedup"] = round(b_m / max(0.001, t_m), 2)
            ev["stats"] = tr["stats"]
            c_out["workloads"][wname] = ev
        results["configs"][cname] = c_out
        pb = c_out["workloads"]["pub_burst"]
        pp = c_out["workloads"]["pub_pressure"]
        vb = c_out["workloads"]["val_burst_3"]
        hb = c_out["workloads"]["hold_burst_4"]
        all_ex = all(w["exact_fraction"] == 1.0 for w in c_out["workloads"].values())
        print(
            f"{cname:30s} | ex={all_ex!s:5s} | "
            f"Burst={pb['p95_ttft_ms']:6.1f}ms ({pb['speedup']:4.2f}x) | "
            f"PressGap={pp['p95_worst_gap_ms']:5.1f}ms ({pp['speedup']:4.2f}x) | "
            f"val_b3={vb['p95_ttft_ms']:6.1f}ms ({vb['speedup']:4.2f}x) | "
            f"hold_b4={hb['p95_ttft_ms']:6.1f}ms ({hb['speedup']:4.2f}x) | "
            f"sh={pb['stats']['shadow_verified']} tail={vb['stats']['tail_graphs_captured']}",
            flush=True,
        )

    out_path = ROOT / "results" / "session_03b" / "phase_a_flags.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
