from __future__ import annotations

import math
import statistics
from typing import Any


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        raise ValueError("nearest_rank_p95 requires nonempty values")
    s = sorted(values)
    idx = max(1, math.ceil(0.95 * len(s))) - 1
    return float(s[idx])


def evaluate_trial(
    trial: dict[str, Any],
    oracle: dict[str, list[int]],
    requests: list[dict[str, Any]],
    is_pressure: bool,
) -> dict[str, Any]:
    token_ids = trial["token_ids"]
    sched_ms = trial["scheduled_arrival_ms"]
    commit_ms = trial["commit_ms"]

    exact_count = 0
    first_mismatch = None
    for rid, want in oracle.items():
        got = token_ids.get(rid, [])
        if got == want:
            exact_count += 1
        elif first_mismatch is None:
            for pos, (g, w) in enumerate(zip(got, want)):
                if g != w:
                    first_mismatch = {"request_id": rid, "pos": pos, "got": g, "want": w}
                    break
            if first_mismatch is None:
                first_mismatch = {
                    "request_id": rid,
                    "pos": min(len(got), len(want)),
                    "got_len": len(got),
                    "want_len": len(want),
                }

    total = len(oracle)
    ttfts = [commit_ms[rid][0] - sched_ms[rid] for rid in oracle]
    all_commits = [t for rid in oracle for t in commit_ms[rid]]
    makespan = max(all_commits) - min(sched_ms[rid] for rid in oracle)

    res: dict[str, Any] = {
        "exact_count": exact_count,
        "total_requests": total,
        "exact_fraction": exact_count / total if total else 1.0,
        "p95_ttft_ms": round(nearest_rank_p95(ttfts), 2),
        "makespan_ms": round(makespan, 2),
        "peak_allocated_mib": round(float(trial["peak_allocated_mib"]), 2),
    }
    if first_mismatch is not None:
        res["first_mismatch"] = first_mismatch

    if is_pressure:
        steady_ids = [str(r["request_id"]) for r in requests if r.get("steady", False)]
        max_gaps = []
        for rid in steady_ids:
            cs = commit_ms[rid]
            gaps = [cs[i + 1] - cs[i] for i in range(len(cs) - 1)]
            max_gaps.append(max(gaps) if gaps else 0.0)
        res["p95_worst_gap_ms"] = round(nearest_rank_p95(max_gaps), 2)

    return res


def aggregate_trials(
    trial_metrics: list[dict[str, Any]],
    is_pressure: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "min_exact_fraction": min(m["exact_fraction"] for m in trial_metrics),
        "all_exact": all(m["exact_fraction"] == 1.0 for m in trial_metrics),
        "median_p95_ttft_ms": round(statistics.median(m["p95_ttft_ms"] for m in trial_metrics), 2),
        "median_makespan_ms": round(statistics.median(m["makespan_ms"] for m in trial_metrics), 2),
        "median_peak_mib": round(statistics.median(m["peak_allocated_mib"] for m in trial_metrics), 2),
    }
    if is_pressure:
        out["median_p95_worst_gap_ms"] = round(
            statistics.median(m["p95_worst_gap_ms"] for m in trial_metrics), 2
        )
    return out


def compute_guards_and_speedup(
    baseline_agg: dict[str, Any],
    candidate_agg: dict[str, Any],
    is_pressure: bool,
) -> dict[str, Any]:
    makespan_ratio = candidate_agg["median_makespan_ms"] / max(0.001, baseline_agg["median_makespan_ms"])
    if not is_pressure:
        b = baseline_agg["median_p95_ttft_ms"]
        t = candidate_agg["median_p95_ttft_ms"]
        guard_ok = candidate_agg["all_exact"] and makespan_ratio <= 1.25
        score = 20.0 * min(1.0, b / (2.0 * max(0.001, t))) if guard_ok else 0.0
        return {
            "speedup": round(b / max(0.001, t), 2),
            "makespan_ratio": round(makespan_ratio, 3),
            "guard_passed": guard_ok,
            "trace_points_20": round(score, 2),
        }
    else:
        b = baseline_agg["median_p95_worst_gap_ms"]
        t = candidate_agg["median_p95_worst_gap_ms"]
        ttft_ratio = candidate_agg["median_p95_ttft_ms"] / max(0.001, baseline_agg["median_p95_ttft_ms"])
        guard_ok = candidate_agg["all_exact"] and makespan_ratio <= 1.25 and ttft_ratio <= 1.25
        score = 20.0 * min(1.0, b / (2.0 * max(0.001, t))) if guard_ok else 0.0
        return {
            "speedup": round(b / max(0.001, t), 2),
            "makespan_ratio": round(makespan_ratio, 3),
            "ttft_ratio": round(ttft_ratio, 3),
            "guard_passed": guard_ok,
            "trace_points_20": round(score, 2),
        }
