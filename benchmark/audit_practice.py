"""Independent auditor for results/practice.json and official contract compliance."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def nearest_rank_p95(values: list[float]) -> float:
    s = sorted(values)
    idx = max(1, math.ceil(0.95 * len(s))) - 1
    return float(s[idx])


def audit_practice(practice_path: Path, workloads_path: Path | None = None) -> dict:
    data = json.loads(practice_path.read_text(encoding="utf-8"))
    env = data["environment"]
    required_env = {"gpu", "torch", "transformers", "target_revision"}
    missing_env = required_env - set(env.keys())
    if missing_env:
        raise ValueError(f"Missing environment keys: {missing_env}")

    # Load public-workloads.json to identify steady request IDs and expected budgets
    manifest_path = workloads_path or (ROOT / "public-workloads.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    steady_ids = {row["request_id"] for row in manifest["pressure"] if row.get("steady", False)}
    expected_budgets = {
        fam: {row["request_id"]: int(row["output_tokens"]) for row in manifest[fam]}
        for fam in ("burst", "pressure")
    }

    report: dict = {"environment": env, "contract_checks": [], "families": {}}

    for fam in ("burst", "pressure"):
        is_pressure = fam == "pressure"
        fam_data = data["workloads"][fam]

        # Build independent reference tokens from baseline trial 0, and verify all 3 baseline trials agree
        base_trials = fam_data["baseline"]["trials"]
        assert len(base_trials) == 3, f"{fam} baseline needs 3 trials"
        ref_tokens = base_trials[0]["token_ids"]
        for ti, tr in enumerate(base_trials[1:], start=2):
            assert tr["token_ids"] == ref_tokens, f"{fam} baseline trial {ti} diverged from trial 1"

        fam_out = {}
        for variant in ("baseline", "optimized", "ablation"):
            trials = fam_data[variant]["trials"]
            assert len(trials) == 3, f"{fam}/{variant} needs 3 trials, got {len(trials)}"

            trial_rows = []
            for ti, tr in enumerate(trials):
                toks_map = tr["token_ids"]
                sched_map = tr["scheduled_arrival_ms"]
                commit_map = tr["commit_ms"]

                # Contract checks
                assert set(toks_map.keys()) == set(expected_budgets[fam].keys()), f"{fam}/{variant} t{ti} missing reqs"
                exact_count = 0
                ttfts = []
                all_commits = []
                for rid, budget in expected_budgets[fam].items():
                    toks = toks_map[rid]
                    cms = commit_map[rid]
                    assert len(toks) == budget, f"{fam}/{variant} t{ti} {rid} len {len(toks)} != {budget}"
                    assert len(cms) == budget, f"{fam}/{variant} t{ti} {rid} commit len {len(cms)} != {budget}"
                    assert all(isinstance(t, int) for t in toks), f"non-int token in {fam}/{variant} {rid}"
                    # Monotonic non-decreasing commit timestamps
                    for j in range(len(cms) - 1):
                        assert cms[j + 1] >= cms[j] - 1e-6, f"non-monotonic commit_ms in {rid}"
                    ttft = float(cms[0]) - float(sched_map[rid])
                    assert ttft >= -1e-3, f"negative TTFT {ttft} for {rid}"
                    ttfts.append(ttft)
                    all_commits.extend(float(c) for c in cms)
                    if toks == ref_tokens[rid]:
                        exact_count += 1

                makespan = max(all_commits) - min(float(sched_map[rid]) for rid in expected_budgets[fam])
                row = {
                    "trial": ti + 1,
                    "exact_count": exact_count,
                    "total_requests": len(expected_budgets[fam]),
                    "exact_fraction": exact_count / len(expected_budgets[fam]),
                    "p95_ttft_ms": round(nearest_rank_p95(ttfts), 2),
                    "makespan_ms": round(makespan, 2),
                    "peak_allocated_mib": round(float(tr["peak_allocated_mib"]), 2),
                }
                if is_pressure:
                    max_gaps = []
                    for rid in sorted(steady_ids):
                        cms = commit_map[rid]
                        gaps = [float(cms[j + 1]) - float(cms[j]) for j in range(len(cms) - 1)]
                        max_gaps.append(max(gaps))
                    row["steady_max_gaps_ms"] = [round(g, 2) for g in max_gaps]
                    row["p95_worst_gap_ms"] = round(nearest_rank_p95(max_gaps), 2)
                trial_rows.append(row)

            agg = {
                "min_exact_fraction": min(r["exact_fraction"] for r in trial_rows),
                "all_exact": all(r["exact_fraction"] == 1.0 for r in trial_rows),
                "median_p95_ttft_ms": round(statistics.median(r["p95_ttft_ms"] for r in trial_rows), 2),
                "median_makespan_ms": round(statistics.median(r["makespan_ms"] for r in trial_rows), 2),
                "median_peak_mib": round(statistics.median(r["peak_allocated_mib"] for r in trial_rows), 2),
                "trials": trial_rows,
            }
            if is_pressure:
                agg["median_p95_worst_gap_ms"] = round(
                    statistics.median(r["p95_worst_gap_ms"] for r in trial_rows), 2
                )
            fam_out[variant] = agg

        base = fam_out["baseline"]
        for variant in ("optimized", "ablation"):
            cand = fam_out[variant]
            mk_ratio = cand["median_makespan_ms"] / max(0.001, base["median_makespan_ms"])
            if not is_pressure:
                b, t = base["median_p95_ttft_ms"], cand["median_p95_ttft_ms"]
                guard_ok = cand["all_exact"] and mk_ratio <= 1.25
                pts = 20.0 * min(1.0, b / (2.0 * max(0.001, t))) if guard_ok else 0.0
                cand["audit_vs_baseline"] = {
                    "speedup": round(b / max(0.001, t), 2),
                    "makespan_ratio": round(mk_ratio, 3),
                    "guard_passed": guard_ok,
                    "normalized_score_20": round(pts, 2),
                }
            else:
                b, t = base["median_p95_worst_gap_ms"], cand["median_p95_worst_gap_ms"]
                ttft_ratio = cand["median_p95_ttft_ms"] / max(0.001, base["median_p95_ttft_ms"])
                guard_ok = cand["all_exact"] and mk_ratio <= 1.25 and ttft_ratio <= 1.25
                pts = 20.0 * min(1.0, b / (2.0 * max(0.001, t))) if guard_ok else 0.0
                cand["audit_vs_baseline"] = {
                    "speedup": round(b / max(0.001, t), 2),
                    "makespan_ratio": round(mk_ratio, 3),
                    "ttft_ratio": round(ttft_ratio, 3),
                    "guard_passed": guard_ok,
                    "normalized_score_20": round(pts, 2),
                }
        report["families"][fam] = fam_out

    report["contract_checks"] = [
        "environment_keys_present",
        "three_trials_per_variant_per_family",
        "exact_output_budgets_and_int_tokens",
        "monotonic_commit_timestamps_and_nonnegative_ttft",
        "baseline_self_consistency_across_trials",
    ]
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--practice", type=Path, default=ROOT / "results" / "practice.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rep = audit_practice(args.practice)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== INDEPENDENT PRACTICE AUDIT ===")
    print("Env:", rep["environment"])
    print("Contract checks PASSED:", len(rep["contract_checks"]))
    for fam in ("burst", "pressure"):
        for var in ("baseline", "optimized", "ablation"):
            a = rep["families"][fam][var]
            gap_s = f" gap={a['median_p95_worst_gap_ms']}ms" if "median_p95_worst_gap_ms" in a else ""
            vs = f" | {a['audit_vs_baseline']}" if "audit_vs_baseline" in a else ""
            print(
                f"  {fam:8s} {var:9s}: exact={a['all_exact']} ttft={a['median_p95_ttft_ms']}ms"
                f"{gap_s} mk={a['median_makespan_ms']}ms peak={a['median_peak_mib']}MiB{vs}"
            )


if __name__ == "__main__":
    main()
