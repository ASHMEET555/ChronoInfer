"""Score saved holdout records using evaluation.md, not runner-reported points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def trace_points(base_ms: float, opt_ms: float, eligible: bool) -> float:
    if not eligible:
        return 0.0
    return 20.0 * min(1.0, base_ms / (2.0 * max(0.001, opt_ms)))


def compute_official_score(records: list[dict]) -> dict:
    """Family means and worst-run request fractions; inputs may be exploratory."""
    if not records:
        raise ValueError("No trace records")
    fractions = []
    families = {False: [], True: []}
    for record in records:
        n = record["total_requests"]
        exact = record["exact_requests"]
        if not 0 <= exact <= n or n <= 0:
            raise ValueError("Invalid request counts")
        fractions.append(exact / n)
        eligible = record["all_exact"] and exact == n and record["guard_passed"]
        families[bool(record["is_pressure"])].append(
            trace_points(record["base_metric_ms"], record["opt_metric_ms"], eligible)
        )
    correctness = 30.0 * sum(fractions) / len(fractions)
    burst = sum(families[False]) / len(families[False]) if families[False] else 0.0
    pressure = sum(families[True]) / len(families[True]) if families[True] else 0.0
    return {
        "total_traces": len(records),
        "exact_traces": sum(bool(r["all_exact"]) for r in records),
        "guard_failures": sum(not r["guard_passed"] for r in records),
        "total_requests": sum(r["total_requests"] for r in records),
        "exact_requests": sum(r["exact_requests"] for r in records),
        "correctness_30": correctness,
        "burst_20": burst,
        "pressure_20": pressure,
        "simulated_total_70": round(correctness + burst + pressure, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    records = source["traces"]
    corrected = {
        "source": str(args.input),
        "scope": "Exploratory recomputation from saved rounded medians and recorded exactness/guards; not an official judge score.",
        "trial_counts": sorted(set(r["trials"] for r in records)),
        "summary": compute_official_score(records),
        "traces": [
            {**r, "points_20": trace_points(
                r["base_metric_ms"], r["opt_metric_ms"],
                r["all_exact"] and r["exact_requests"] == r["total_requests"] and r["guard_passed"]
            )}
            for r in records
        ],
    }
    output = json.dumps(corrected, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    print(json.dumps(corrected["summary"], indent=2))


if __name__ == "__main__":
    main()
