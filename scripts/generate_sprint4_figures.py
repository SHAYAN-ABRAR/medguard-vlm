"""Sprint 4 figures from results/sprint4/analysis.json (aggregate data only), written to figures/sprint4/.

1. frontier.png             error, coverage, missed abnormalities and 4B use against GPU time per question
2. frontier_by_dataset.png  the error-time frontier in each dataset
3. gate_differences.png     adaptive escalation minus direct 4B and minus random escalation, with 95% intervals

Colours follow the policy, in the palette's fixed order (as in generate_figures.py).
Usage: python scripts/generate_sprint4_figures.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from generate_figures import GRID, INK, INK2, SURFACE, _style  # noqa: E402
from src.utils.paths import FIGURES_DIR, REPO_ROOT  # noqa: E402

SERIES = {"adaptive": ("#257de0", "Cascade: escalate the least confident", "o"), "random_escalation": ("#f47230", "Cascade: escalate at random", "s"),
          "random_routing": ("#00b894", "One model per question, coin flip", "^"), "router": ("#f2a600", "One model per question, learned", "D"),
          "recheck": ("#ee7fac", "2B looks again at 1024 px", "v")}
DIRECT = {"2b": "2B alone", "4b": "4B alone", "verify_all": "2B then 4B, always"}
NOTE = "Exploratory development data (812 questions, reused from earlier sprints). Not independent validation."
ROUTER = "The learned router sees question features the other policies do not; when all see them, its advantage disappears. Dashed: a predictor that never sees the image."


def frontier(ax, scope: dict, grid: list, value, ylabel: str, f_star, blind: float | None = None) -> None:
    F = scope["frontier"]
    for k, (color, _, marker) in SERIES.items():
        pts = sorted((F[f"{k}@{f:g}"]["cost_s"], value(F[f"{k}@{f:g}"])) for f in grid)
        ax.plot(*zip(*pts), color=color, lw=2, marker=marker, ms=5, mec=SURFACE, mew=0.8, zorder=3 + (k == "adaptive"))
    for k, name in DIRECT.items():
        x, y = F[k]["cost_s"], value(F[k])
        ax.plot(x, y, "*", ms=13, color=INK, mec=SURFACE, mew=1, zorder=6)
        ax.annotate(name, (x, y), xytext=(0, 11), textcoords="offset points", ha="right" if k == "verify_all" else "left" if k == "2b" else "center", fontsize=8, color=INK,
                    zorder=7, bbox={"fc": SURFACE, "ec": "none", "pad": 0.8, "alpha": 0.85})
    if blind is not None:
        ax.axhline(blind, color=INK, lw=1.3, ls=(0, (5, 4)), zorder=2)
        ax.annotate(f"no image at all: {blind:.1f}%", (1, blind), xycoords=("axes fraction", "data"), xytext=(-3, 4), textcoords="offset points", ha="right", fontsize=8, color=INK,
                    bbox={"fc": SURFACE, "ec": "none", "pad": 0.8, "alpha": 0.85}, zorder=7)
    if f_star:
        x, y = F[f"adaptive@{f_star:g}"]["cost_s"], value(F[f"adaptive@{f_star:g}"])
        ax.plot(x, y, "o", ms=13, mfc="none", mec=INK, mew=1.4, zorder=6)
    ax.set_xlabel("Warm GPU seconds per incoming question", fontsize=9, color=INK2)
    ax.set_title(ylabel, fontsize=10, color=INK, loc="left")
    _style(ax)


def legend(fig, y: float, f_star) -> None:
    h = [plt.Line2D([], [], color=c, lw=2, marker=m, ms=6, mec=SURFACE, label=n) for c, n, m in SERIES.values()]
    h.append(plt.Line2D([], [], color=INK, lw=0, marker="*", ms=11, label="Direct models"))
    if f_star:
        h.append(plt.Line2D([], [], color=INK, lw=0, marker="o", mfc="none", ms=10, label=f"Primary budget (escalate {f_star:.0%})"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)


def main() -> int:
    res = json.loads((REPO_ROOT / "results/sprint4/analysis.json").read_text(encoding="utf-8"))
    out, grid, f_star = FIGURES_DIR / "sprint4", res["plan"]["escalation_grid"], res["f_star"]
    out.mkdir(parents=True, exist_ok=True)
    pooled, blind = res["results"]["pooled"], res["blind_controls"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), dpi=130, facecolor=SURFACE)
    for ax, (value, title) in zip(axes.flat, ((lambda m: 100 * m["risk"][0], "Error rate among answered questions, 70% coverage (%)"),
                                              (lambda m: 100 * m["coverage_at_20pct_error"], "Questions answerable with at most 20% errors (%)"),
                                              (lambda m: 100 * m["abnormal_missed"], "Abnormal questions answered 'normal', 70% coverage (%)"),
                                              (lambda m: 100 * m["share_using_4b"], "Questions that use the 4B (%)"))):
        frontier(ax, pooled, grid, value, title, f_star, 100 * blind["pooled"]["blind_plus_image_size"]["error_at_70pct"][0] if title.startswith("Error") else None)
    fig.suptitle("Reliability against compute, both datasets pooled", x=0.01, ha="left", fontsize=13, color=INK)
    legend(fig, 0.035, f_star)
    fig.text(0.01, 0.005, f"{ROUTER}\n{NOTE}", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 0.985))
    fig.savefig(out / "frontier.png", facecolor=SURFACE)
    plt.close(fig)

    names = {"vqa_rad": "VQA-RAD", "slake": "SLAKE"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=130, facecolor=SURFACE)
    for ax, (k, n) in zip(axes, names.items()):
        r = res["results"][k]
        frontier(ax, r, grid, lambda m: 100 * m["risk"][0], f"{n}: error rate at 70% coverage (%), {r['n']} questions", f_star,
                 100 * blind[k]["blind_plus_image_size"]["error_at_70pct"][0])
    fig.suptitle("Error against compute in each dataset", x=0.01, ha="left", fontsize=13, color=INK)
    legend(fig, 0.07, f_star)
    fig.text(0.01, 0.01, f"{ROUTER}\n{NOTE}", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.17, 1, 0.98))
    fig.savefig(out / "frontier_by_dataset.png", facecolor=SURFACE)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=130, sharey=True, facecolor=SURFACE)
    for ax, (against, title) in zip(axes, (("4b", "Cascade minus 4B alone"), ("random_escalation", "Cascade minus random escalation"))):
        for i, (scope, color, name) in enumerate((("pooled", INK, "Pooled"), ("vqa_rad", "#5f5f5f", "VQA-RAD"), ("slake", "#8c8c8c", "SLAKE"))):
            d = res["results"][scope]["adaptive_minus"][against]
            x = [100 * f + 1.6 * (i - 1) for f in grid]
            v = [[100 * a for a in d[str(f)]] for f in grid]
            ax.errorbar(x, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], fmt="osD"[i], ms=5.5, color=color, elinewidth=1.4, label=name)
        ax.axhline(0, color=INK2, lw=1)
        if f_star:
            ax.axvspan(100 * f_star - 4, 100 * f_star + 4, color=GRID, zorder=0)
        ax.set_title(f"{title}, percentage points of error", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Share of questions escalated (%)", fontsize=9, color=INK2)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    axes[0].text(0.99, 0.02, "below 0: cascade better", transform=axes[0].transAxes, ha="right", fontsize=8, color=INK2)
    fig.suptitle("Differences in error rate at 70% coverage, 95% cluster-bootstrap intervals (shaded: primary budget)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, NOTE, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    fig.savefig(out / "gate_differences.png", facecolor=SURFACE)
    print(f"written: {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
