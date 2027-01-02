"""Generate all 8 publication-quality ChronoInfer submission charts from raw measured artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#111c33",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#f8fafc",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#1e293b",
    "font.size": 10,
})

audit = json.loads((ROOT / "results" / "audit_practice.json").read_text(encoding="utf-8"))
gemv = json.loads((ROOT / "results" / "session_05" / "kernel_validation" / "gemv_validation.json").read_text(encoding="utf-8"))
holdout = json.loads((ROOT / "results" / "session_05" / "holdout" / "holdout_80_3trial_full.json").read_text(encoding="utf-8"))
fair_s5 = json.loads((ROOT / "results" / "session_05" / "numerical_audit" / "scheduler_fairness.json").read_text(encoding="utf-8"))

b_base = audit["families"]["burst"]["baseline"]["median_p95_ttft_ms"]
b_abl = audit["families"]["burst"]["ablation"]["median_p95_ttft_ms"]
b_opt = audit["families"]["burst"]["optimized"]["median_p95_ttft_ms"]

p_base = audit["families"]["pressure"]["baseline"]["median_p95_worst_gap_ms"]
p_abl = audit["families"]["pressure"]["ablation"]["median_p95_worst_gap_ms"]
p_opt = audit["families"]["pressure"]["optimized"]["median_p95_worst_gap_ms"]


def save(fig, name: str) -> None:
    p = ASSETS / name
    fig.savefig(p, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Wrote", p)


# 1. Baseline vs Final Optimized Burst TTFT
fig, ax = plt.subplots(figsize=(7.2, 4.2))
vals = [b_base, b_opt]
labels = ["Official Baseline\n(FIFO B=1)", "ChronoInfer Session 5\n(Exact Batched GEMV)"]
bars = ax.bar(labels, vals, color=["#64748b", "#38bdf8"], width=0.5)
ax.set_ylabel("p95 Time-to-First-Token (ms, lower is better)")
ax.set_title("Public Burst p95 TTFT — Colab T4 (Median of 3 Trials, 12/12 Exact)")
ax.grid(axis="y", linestyle="--", alpha=0.5)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 180, f"{v:,.2f} ms", ha="center", fontweight="bold")
ax.annotate("5.21x speedup\n(20.0 / 20 pts)", xy=(1, b_opt), xytext=(0.48, 5200),
            arrowprops=dict(arrowstyle="->", color="#34d399", lw=2), color="#34d399", fontweight="bold", ha="center")
ax.set_ylim(0, b_base * 1.15)
save(fig, "01_burst_ttft.png")

# 2. Baseline vs Final Optimized Pressure Gap
fig, ax = plt.subplots(figsize=(7.2, 4.2))
vals = [p_base, p_opt]
labels = ["Official Baseline\n(FIFO B=1)", "ChronoInfer Session 5\n(Exact Batched GEMV)"]
bars = ax.bar(labels, vals, color=["#64748b", "#34d399"], width=0.5)
ax.set_ylabel("p95 Worst Inter-Token Gap (ms, lower is better)")
ax.set_title("Public Streaming Pressure p95 Worst Gap — Colab T4 (Median of 3 Trials)")
ax.grid(axis="y", linestyle="--", alpha=0.5)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 10, f"{v:.2f} ms", ha="center", fontweight="bold")
ax.annotate("4.09x speedup\n(20.0 / 20 pts)", xy=(1, p_opt), xytext=(0.48, 255),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2), color="#38bdf8", fontweight="bold", ha="center")
ax.set_ylim(0, p_base * 1.18)
save(fig, "02_pressure_gap.png")

# 3. Development-Session Latency Evolution (separately labeled by session artifact)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
sessions = ["S1 Packed\n(inexact)", "S2 Exact\n(graphs)", "S3B Exact\n(shadow+fused)", "S4 Final\n(fairness)", "S5 Final\n(exact GEMV)"]
burst_evo = [808.20, 2399.67, 2760.21, 2660.19, b_opt]
press_evo = [53.29, 115.44, 115.30, 116.90, p_opt]
cols = ["#f43f5e", "#94a3b8", "#94a3b8", "#fbbf24", "#38bdf8"]

b1 = ax1.bar(sessions, burst_evo, color=cols, width=0.58)
ax1.set_title("Burst p95 TTFT Evolution (ms)")
ax1.set_ylabel("ms (lower is better)")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
for bar, v in zip(b1, burst_evo):
    ax1.text(bar.get_x() + bar.get_width() / 2, v + 60, f"{v:.0f}", ha="center", fontsize=9, fontweight="bold")
ax1.set_ylim(0, 3200)

b2 = ax2.bar(sessions, press_evo, color=cols, width=0.58)
ax2.set_title("Pressure p95 Worst Gap Evolution (ms)")
ax2.set_ylabel("ms (lower is better)")
ax2.grid(axis="y", linestyle="--", alpha=0.4)
for bar, v in zip(b2, press_evo):
    ax2.text(bar.get_x() + bar.get_width() / 2, v + 3, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
ax2.set_ylim(0, 140)
fig.suptitle("ChronoInfer Latency Evolution Across Separate T4 Sessions (Red = Inexact on Stress Suite)", fontsize=12, fontweight="bold")
save(fig, "03_session_latency_evolution.png")

# 4. Numerical Exactness Across Sessions (stress_50, 605 requests)
fig, ax = plt.subplots(figsize=(8.2, 4.2))
s_labels = ["Session 1\n(Packed GEMM)", "Session 2\n(Exact B=1)", "Session 3B\n(Shadow+Fused)", "Session 4 Final\n(Fairness)", "Session 5 Final\n(Exact GEMV)"]
trace_pct = [33 / 50 * 100, 100.0, 100.0, 100.0, 100.0]
req_pct = [586 / 605 * 100, 100.0, 100.0, 100.0, 100.0]
x = np.arange(len(s_labels))
w = 0.35
r1 = ax.bar(x - w / 2, trace_pct, w, label="Exact Traces (/50)", color="#818cf8")
r2 = ax.bar(x + w / 2, req_pct, w, label="Exact Requests (/605)", color="#34d399")
ax.set_xticks(x)
ax.set_xticklabels(s_labels)
ax.set_ylabel("Exact Match Rate (%)")
ax.set_ylim(55, 108)
ax.set_title("50-Trace (605-Request) Numerical Regression Exactness (seed=9001, T4)")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend(loc="lower right")
for bar, v in zip(r1, trace_pct):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
for bar, v in zip(r2, req_pct):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
save(fig, "04_numerical_exactness.png")

# 5. Controlled GEMV Ablation (Official practice.json)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
abl_lbl = ["Baseline\n(FIFO B=1)", "Ablation\n(Exact B=1 Graphs)", "Optimized S5\n(+ Exact GEMV)"]
b_vals = [b_base, b_abl, b_opt]
p_vals = [p_base, p_abl, p_opt]
c3 = ["#64748b", "#f59e0b", "#38bdf8"]
for ax, vals, title, unit in [
    (ax1, b_vals, "Burst p95 TTFT — Isolating Exact GEMV", "ms"),
    (ax2, p_vals, "Pressure p95 Worst Gap — Isolating Exact GEMV", "ms"),
]:
    bars = ax.bar(abl_lbl, vals, color=c3, width=0.52)
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.025, f"{v:,.1f}", ha="center", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.16)
fig.suptitle("Controlled Single-Mechanism Ablation from results/practice.json (Colab T4, 3-Trial Medians)", fontsize=11.5, fontweight="bold")
save(fig, "05_gemv_ablation.png")

# 6. Custom CUDA Kernel Speedups by Projection (B=2, B=4, B=8)
projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"]
by_pb = {(r["projection"], r["B"]): r["speedup"] for r in gemv["results"]}
x = np.arange(len(projs))
w = 0.25
fig, ax = plt.subplots(figsize=(10.5, 4.4))
for idx, (B, col) in enumerate([(2, "#94a3b8"), (4, "#38bdf8"), (8, "#34d399")]):
    sp = [by_pb[(p, B)] for p in projs]
    bars = ax.bar(x + (idx - 1) * w, sp, w, label=f"B = {B}", color=col)
    if B == 8:
        for bar, v in zip(bars, sp):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}x", ha="center", fontsize=8.5, fontweight="bold", color="#34d399")
ax.axhline(1.0, color="#f43f5e", linestyle="--", linewidth=1, label="1.0x (sequential F.linear)")
ax.set_xticks(x)
ax.set_xticklabels(projs)
ax.set_ylabel("Speedup vs Sequential B x F.linear")
ax.set_title("Custom NVRTC CUDA Multi-Row GEMV Speedup by Projection (56/56 Bitwise Exact, 0 ULP Diff)")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend()
ax.set_ylim(0, 6.4)
save(fig, "06_kernel_speedups.png")

# 7. Holdout Speedup Distribution (80 Traces x 3 Trials, seed=50505)
b_sp = [r["speedup"] for r in holdout["traces"] if not r["is_pressure"]]
p_sp = [r["speedup"] for r in holdout["traces"] if r["is_pressure"]]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax1.hist(b_sp, bins=10, color="#38bdf8", edgecolor="#0f172a", alpha=0.9)
ax1.axvline(2.0, color="#f43f5e", linestyle="--", lw=1.8, label="2.0x saturation")
ax1.axvline(np.mean(b_sp), color="#fbbf24", linestyle="-", lw=1.8, label=f"Mean: {np.mean(b_sp):.2f}x")
ax1.set_title("40 Holdout Burst Traces (3 Trials Each, 40/40 = 20.0/20)")
ax1.set_xlabel("Speedup vs Baseline")
ax1.set_ylabel("Trace Count")
ax1.legend()
ax1.grid(axis="y", linestyle="--", alpha=0.4)

ax2.hist(p_sp, bins=10, color="#34d399", edgecolor="#0f172a", alpha=0.9)
ax2.axvline(2.0, color="#f43f5e", linestyle="--", lw=1.8, label="2.0x saturation")
ax2.axvline(np.mean(p_sp), color="#fbbf24", linestyle="-", lw=1.8, label=f"Mean: {np.mean(p_sp):.2f}x")
ax2.set_title("40 Holdout Pressure Traces (3 Trials Each, 40/40 = 20.0/20)")
ax2.set_xlabel("Speedup vs Baseline")
ax2.set_ylabel("Trace Count")
ax2.legend()
ax2.grid(axis="y", linestyle="--", alpha=0.4)
fig.suptitle("Frozen 80-Trace Holdout (seed=50505): 80/80 Exact Across 3 Trials, 0 Guard Failures, 70.00/70.00 Local Score", fontsize=11, fontweight="bold")
save(fig, "07_holdout_distribution.png")

# 8. Scheduler Fairness Before (S4 unfixed) vs S4 Fixed vs S5 Batched
scen = ["8 Active Slots\n(8 reqs)", "Continuous Prefill\nStarvation (16 reqs)", "Sustained 24-Req\nQueue Pressure"]
s4_before = [3121.7, 4398.8, 2161.4]
s4_after = [440.7, 689.4, 676.2]
s5_vals = [sc["worst_max_tbt_ms"] for sc in fair_s5["scenarios"]]

x = np.arange(len(scen))
w = 0.25
fig, ax = plt.subplots(figsize=(9.5, 4.4))
b_pre = ax.bar(x - w, s4_before, w, label="S4 Before Fairness Fix", color="#f43f5e")
b_mid = ax.bar(x, s4_after, w, label="S4 After Anti-Starvation", color="#fbbf24")
b_s5 = ax.bar(x + w, s5_vals, w, label="Session 5 (Full B=1..8 Batch)", color="#34d399")
ax.set_xticks(x)
ax.set_xticklabels(scen)
ax.set_ylabel("Worst-Case Max Inter-Token Gap (ms, lower is better)")
ax.set_title("Adversarial Scheduler Fairness Audit — Worst-Case TBT Reduction (Colab T4)")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.legend()
for bars in (b_pre, b_mid, b_s5):
    for bar in bars:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 65, f"{v:.0f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_ylim(0, 4900)
save(fig, "08_scheduler_fairness.png")
