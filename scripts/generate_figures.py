"""Figures for a pilot run (aggregate data only), written to figures/pilot/<experiment_id>/.

1. risk_coverage.png     - selective risk vs. coverage; left: the three compared
                           methods, right: adaptive vs. random-allocation control
                           vs. full recheck; B0 (no selection) as a gray reference
2. differences.png       - paired differences with 95% cluster-bootstrap CIs
3. reliability.png       - reliability diagrams (small multiples)

Colours follow the method, never its rank (validated categorical palette,
fixed slot order); text uses text inks; every figure carries the run banner
(exploratory pilot / pipeline test).

Usage: python scripts/generate_figures.py --run <experiment_id>
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.paths import REPO_ROOT  # noqa: E402

# validated categorical slots (light surface), assigned per method - fixed, never cycled
COLOR = {
    "A_calibrated_confidence": "#257de0",          # slot 1 blue
    "B_fixed_second_look": "#f47230",              # slot 2 orange
    "C_adaptive_recheck": "#00b894",               # slot 3 aqua
    "R_random_recheck": "#f2a600",                 # slot 4 yellow
    "F_full_recheck": "#ee7fac",                   # slot 5 magenta
    "C_adaptive_recheck_policy_aware": "#008a17",  # slot 6 green
    "B0_unfiltered": "#8c8c8c",                    # neutral reference (not a series hue)
}
LABEL = {
    "A_calibrated_confidence": "A  calibrated confidence (1 call)",
    "B_fixed_second_look": "B  fixed second look (2 calls)",
    "C_adaptive_recheck": "C  adaptive recheck (2 calls)",
    "R_random_recheck": "R  random recheck (2 calls)",
    "F_full_recheck": "F  full recheck (3 calls)",
    "C_adaptive_recheck_policy_aware": "C' adaptive, policy-aware calib.",
    "B0_unfiltered": "B0 no selection",
}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def risk_coverage(run_dir, out, summary, primary_cov, n_eval):
    curves = defaultdict(lambda: ([], []))
    for r in _read_csv(run_dir / "risk_coverage.csv"):
        curves[r["method"]][0].append(float(r["coverage"]))
        curves[r["method"]][1].append(float(r["selective_risk"]))
    panels = [("Compared methods", ["A_calibrated_confidence", "B_fixed_second_look", "C_adaptive_recheck"]),
              ("Adaptive vs. control and reference", ["C_adaptive_recheck", "R_random_recheck", "F_full_recheck"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, dpi=200)
    for ax, (title, methods) in zip(axes, panels):
        _style(ax)
        x0, y0 = curves["B0_unfiltered"]
        if x0:
            ax.plot(x0, y0, color=COLOR["B0_unfiltered"], linewidth=1.2, linestyle=(0, (4, 3)),
                    label=LABEL["B0_unfiltered"])
        for m in methods:
            x, y = curves.get(m, ([], []))
            if not x:
                continue
            ax.plot(x, y, color=COLOR[m], linewidth=1.8, label=LABEL[m], solid_capstyle="round")
        ax.axvline(primary_cov, color=INK2, linewidth=0.8, linestyle=":")
        ax.text(primary_cov, 1.0, f" primary coverage {primary_cov:g}", color=INK2, fontsize=7, va="top",
                transform=ax.get_xaxis_transform())
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Coverage (fraction of claims kept)", color=INK2, fontsize=8)
        ax.set_xlim(0, 1.0)
        ax.legend(frameon=False, fontsize=7, loc="lower right", labelcolor=INK)  # empty region; keeps B0 line clear
    axes[0].set_ylabel("Selective risk (unsupported among kept)", color=INK2, fontsize=8)
    fig.suptitle(f"Selective risk vs. coverage, held-out claims (n = {n_eval})", color=INK, fontsize=11, x=0.01,
                 y=0.985, ha="left")
    fig.text(0.01, 0.005, summary["banner"], color=INK2, fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out / "risk_coverage.png", facecolor=SURFACE)
    plt.close(fig)


def differences(run_dir, out, summary, population="all_organs"):
    rows = [r for r in _read_csv(run_dir / "differences.csv") if r["population"] == population]
    metrics = [("risk@0.7", "Selective risk @ 0.7 coverage (primary)"), ("aurc", "AURC")]
    order = ["C_adaptive_recheck - B_fixed_second_look", "C_adaptive_recheck - A_calibrated_confidence",
             "B_fixed_second_look - A_calibrated_confidence", "C_adaptive_recheck - R_random_recheck",
             "F_full_recheck - C_adaptive_recheck", "C_adaptive_recheck_policy_aware - B_fixed_second_look"]
    pretty = {"C_adaptive_recheck - B_fixed_second_look": "C - B  adaptive vs fixed 2nd look (primary)",
              "C_adaptive_recheck - A_calibrated_confidence": "C - A  adaptive vs calibrated conf.",
              "B_fixed_second_look - A_calibrated_confidence": "B - A  fixed 2nd look vs calibrated conf.",
              "C_adaptive_recheck - R_random_recheck": "C - R  adaptive vs random allocation",
              "F_full_recheck - C_adaptive_recheck": "F - C  full recheck vs adaptive",
              "C_adaptive_recheck_policy_aware - B_fixed_second_look": "C' - B  policy-aware calib. (sensitivity)"}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 3.8), dpi=200, sharey=True,
                             gridspec_kw={"wspace": 0.62})
    for ax, (mk, title) in zip(axes, metrics):
        _style(ax)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.grid(False, axis="y")
        ys, labels = [], []
        for i, comp in enumerate(order):
            r = next((r for r in rows if r["comparison"] == comp and r["metric"] == mk), None)
            if r is None or r["estimate"] in ("", None):
                continue
            est = float(r["estimate"])
            lo = float(r["ci95_low"]) if r["ci95_low"] not in ("", None) else est
            hi = float(r["ci95_high"]) if r["ci95_high"] not in ("", None) else est
            y = len(order) - i
            ax.plot([lo, hi], [y, y], color=INK, linewidth=1.6, solid_capstyle="round")
            ax.plot([est], [y], marker="o", markersize=6, color=INK, markeredgecolor=SURFACE, markeredgewidth=1.5)
            # numbers in a fixed column right of the panel (never collide with marks or titles)
            ax.text(1.02, y, f"{est:+.3f}  [{lo:+.3f}, {hi:+.3f}]", color=INK2, fontsize=6.8, va="center",
                    ha="left", transform=ax.get_yaxis_transform(), family="monospace")
            ys.append(y)
            labels.append(pretty[comp])
        ax.axvline(0, color=INK2, linewidth=0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=7.5, color=INK)
        ax.set_title(title, color=INK, fontsize=9.5, loc="left")
        ax.set_xlabel("Difference (negative = first method has lower risk)", color=INK2, fontsize=8)
    fig.suptitle("Paired differences, 95% cluster-bootstrap CIs (case groups; calibrators refitted per replicate)",
                 color=INK, fontsize=10, x=0.01, y=0.985, ha="left")
    fig.text(0.01, 0.005, summary["banner"], color=INK2, fontsize=7, ha="left", va="bottom")
    fig.subplots_adjust(left=0.18, right=0.85, top=0.84, bottom=0.2)
    fig.savefig(out / "differences.png", facecolor=SURFACE)
    plt.close(fig)


def reliability(run_dir, out, summary):
    rows = _read_csv(run_dir / "reliability.csv")
    methods = ["A_calibrated_confidence", "B_fixed_second_look", "C_adaptive_recheck", "F_full_recheck"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), dpi=200, sharey=True)
    for ax, m in zip(axes, methods):
        _style(ax)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle=":")
        pts = [r for r in rows if r["method"] == m and int(r["n"]) > 0]
        xs = [float(r["mean_predicted"]) for r in pts]
        ys = [float(r["observed_supported"]) for r in pts]
        ns = [int(r["n"]) for r in pts]
        ax.plot(xs, ys, color=COLOR[m], linewidth=1.6)
        ax.scatter(xs, ys, s=[12 + 3 * n for n in ns], color=COLOR[m], edgecolor=SURFACE, linewidth=1.2, zorder=3)
        # counts listed once per panel (empty lower-right region) instead of on the marks: no collisions
        ax.text(0.98, 0.03, "claims per bin, low to high:\n" + ", ".join(str(n) for n in ns), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6, color=INK2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(LABEL[m], color=INK, fontsize=8, loc="left")
        ax.set_xlabel("Predicted P(supported)", color=INK2, fontsize=7.5)
    axes[0].set_ylabel("Observed fraction supported", color=INK2, fontsize=7.5)
    fig.suptitle("Reliability on held-out claims (marker size = claims per bin; 10 equal-width bins)", color=INK, fontsize=10,
                 x=0.01, ha="left")
    fig.text(0.01, 0.005, summary["banner"], color=INK2, fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(out / "reliability.png", facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = REPO_ROOT / "results" / "pilot" / args.run
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    out = REPO_ROOT / "figures" / "pilot" / args.run
    out.mkdir(parents=True, exist_ok=True)
    pop = next(p for p in summary["populations"] if p["population"] == "all_organs")
    risk_coverage(run_dir, out, summary, float(summary["primary"]["coverage"]), pop["n_eval_claims"])
    differences(run_dir, out, summary)
    reliability(run_dir, out, summary)
    print(f"figures written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
