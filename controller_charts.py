"""
Charts for the adaptive-controller experiments.

Reads controller_results.json and fl_planner_results.json and writes static
figures for the report (copies with hyphenated names go to report/):

    controller_latency.png   session latency per scenario and strategy
    controller_upload.png    upload volume per session
    controller_success.png   requests completed within the deadline
    fl_planner_accuracy.png  predicted vs measured federated round time

Colours are the validated categorical order (blue, orange, aqua, yellow),
assigned to strategies in a fixed order and never re-cycled. Two of them sit
below 3:1 contrast on white, so every bar group is labelled and the report
carries the same numbers as tables.
"""
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STRATEGIES = ["fixed", "manual", "adaptive", "feedback"]
LABELS = {"fixed": "fixed (original)", "manual": "manual (expert, offline)",
          "adaptive": "adaptive, no feedback", "feedback": "adaptive + feedback"}
COLORS = {"fixed": "#2a78d6", "manual": "#eb6834", "adaptive": "#1baf7a", "feedback": "#eda100"}
MODE_COLORS = {"plain": "#2a78d6", "secagg": "#eb6834", "he": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def grouped(ax, scenarios, values, log=False, fmt="{:.0f}"):
    width = 0.8 / len(STRATEGIES)
    x = np.arange(len(scenarios))
    for i, st in enumerate(STRATEGIES):
        vals = [values.get((sc, st)) for sc in scenarios]
        pos = x - 0.4 + width * (i + 0.5)
        heights = [v if v is not None else 0 for v in vals]
        # 2 px surface gap between adjacent bars: a white edge
        ax.bar(pos, heights, width, color=COLORS[st], label=LABELS[st],
               edgecolor="white", linewidth=1.0)
        for p, v in zip(pos, vals):
            if v is not None:
                ax.text(p, v * (1.08 if log else 1.0) + (0 if log else max(heights) * 0.01),
                        fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=MUTED, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    if log:
        ax.set_yscale("log")


def publish(name):
    plt.savefig(name)
    plt.close()
    os.makedirs("report", exist_ok=True)
    shutil.copy(name, os.path.join("report", name.replace("_", "-")))
    print("wrote", name)


def main():
    res = json.load(open("controller_results.json"))
    summary = res["summary"]
    order = ["wifi", "broadband", "mobile", "satellite", "constrained", "drift", "contention",
             "precise-mobile", "precise-constrained", "loss-1pct", "loss-5pct"]
    scenarios = [s for s in order if any(r["scenario"] == s for r in summary)]
    get = lambda key: {(r["scenario"], r["strategy"]): r[key] for r in summary}

    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped(ax, scenarios, get("session_latency_s_median"), log=True, fmt="{:.1f}")
    ax.set_ylabel("session latency, seconds (log scale)")
    ax.set_title("Total time for the 10-request workload (median of repetitions)", color=INK, loc="left")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.28))
    publish("controller_latency.png")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    grouped(ax, scenarios, get("bytes_up_mb_per_session"), log=True, fmt="{:.1f}")
    ax.set_ylabel("uploaded per session, MB (log scale)")
    ax.set_title("Communication volume, including probes and key uploads", color=INK, loc="left")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.28))
    publish("controller_upload.png")

    fig, ax = plt.subplots(figsize=(10, 3.6))
    success = {k: v * 100 for k, v in get("success_rate").items()}
    grouped(ax, scenarios, success, fmt="{:.0f}%")
    ax.set_ylim(0, 115)
    ax.set_ylabel("requests within 30 s deadline, %")
    ax.set_title("Successful requests", color=INK, loc="left")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.3))
    publish("controller_success.png")

    try:
        fl = json.load(open("fl_planner_results.json"))
    except OSError:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    rows = fl["validation"]
    hi = max(max(r["predicted_s"], r["measured_s"]) for r in rows) * 1.3
    lo = min(min(r["predicted_s"], r["measured_s"]) for r in rows) * 0.7
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", label="perfect prediction")
    for mode in ["plain", "secagg", "he"]:
        pts = [(r["measured_s"], r["predicted_s"]) for r in rows if r["mode"] == mode]
        ax.scatter(*zip(*pts), s=42, color=MODE_COLORS[mode], edgecolor="white", linewidth=1.5,
                   label={"plain": "plain", "secagg": "secure aggregation", "he": "homomorphic"}[mode],
                   zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("measured round time, s"); ax.set_ylabel("predicted round time, s")
    s = fl["summary"]
    ax.set_title(f"Federated planner: median error {s['median_error']*100:.1f}%", color=INK, loc="left")
    ax.legend(loc="upper left")
    publish("fl_planner_accuracy.png")


if __name__ == "__main__":
    main()
