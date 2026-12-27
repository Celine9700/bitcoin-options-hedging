"""Draw the figures from the saved reports.  python figures.py [development|test]"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import DAYS, SIDES
from panel import HERE

INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {"regression_all": ("#257de0", "o", "Regression on past days"), "svi_moneyness": ("#f47230", "s", "SVI, smile moves with price"), "heston_mv": ("#00b894", "^", "Heston, minimum variance")}


def buckets(period):
    report = json.loads((HERE / "reports" / f"{period}.json").read_text(encoding="utf-8"))["one_day"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, term in zip(axes, DAYS):
        for c in (c for c in report["cells"] if c["days"] == term):
            y = SIDES.index(c["strike"])
            for i, (m, (colour, mark, label)) in enumerate(STYLE.items()):
                g = c["gain"][m]
                at = y + 0.24 * (i - 1)
                ax.plot([100 * g["low"], 100 * g["high"]], [at, at], color=colour, lw=2, solid_capstyle="round")
                ax.plot(100 * g["gain"], at, mark, color=colour, ms=7, mec="white", mew=1, label=label if y == 2 else None)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(term, fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SOFT, length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(5), [s.capitalize() for s in SIDES])
    axes[0].set_ylabel("Strike against the forward price", color=SOFT)
    fig.supxlabel("Squared one-day hedging error removed, compared with Black's delta, %  (left of zero is worse)", fontsize=10, color=SOFT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle(f"Hedging error by option type, {report['first']} to {report['last']}", x=0.5, y=0.99, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(HERE / "reports" / f"hedge_error_{period}.png", dpi=150)


def simulated():
    rows = json.loads((HERE / "reports" / "simulated.json").read_text(encoding="utf-8"))["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    n = [r["hedges"] for r in rows]
    for ax, key, theory, title in ((axes[0], "error_sd", "theory_sd", "Standard deviation of the hedging error"), (axes[1], "mean_cost", "theory_cost", "Average hedging cost")):
        ax.plot(n, [1e4 * r[theory] for r in rows], color=SOFT, lw=2, label="Theory")
        ax.plot(n, [1e4 * r[key] for r in rows], "o", color="#257de0", ms=7, mec="white", label="Simulated")
        ax.set(xscale="log", title=title, xlabel="Hedges over 30 days", ylabel="Basis points of the bitcoin price", ylim=(0, None))
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.grid(color=GRID, lw=0.8)
        ax.spines[:].set_visible(False)
        ax.legend(frameon=False)
        ax.title.set_size(10)
    fig.suptitle("Simulated Black world, 50% volatility: hedging more often cuts error and raises cost", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "reports" / "simulated.png", dpi=140)


if __name__ == "__main__":
    buckets(sys.argv[1] if len(sys.argv) > 1 else "test")
    simulated()
