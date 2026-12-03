"""S6: figures for the README and the report (figures/*.png and *.pdf)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGURES, LABELS, RESULTS  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COLORS = {
    "arc": "#1f77b4",
    "hellaswag": "#ff7f0e",
    "mmlu": "#2ca02c",
    "truthfulqa": "#d62728",
    "winogrande": "#9467bd",
    "gsm8k": "#8c564b",
    "average": "#000000",
}


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_resolution(res):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    labels = ["[0,0.5)", "[0.5,1)", "[1,2)", "[2,3)", "[3,5)", ">=5"]
    xs = np.arange(len(labels))
    for t, e in res["P2_resolution_random"].items():
        if t not in COLORS:
            continue
        ys = [e["bins"][lab]["share_sig"] for lab in labels]
        ax.plot(xs, ys, marker="o", ms=3, lw=2.2 if t == "average" else 1.2, color=COLORS[t], label=LABELS[t])
    ax.set_xticks(xs, ["<0.5", "0.5–1", "1–2", "2–3", "3–5", "≥5"])
    ax.set_xlabel("observed gap between two models (points)")
    ax.set_ylabel("share of pairs significant (α = 0.05)")
    ax.set_ylim(0, 1.02)
    ax.axhline(0.05, color="grey", lw=0.6, ls=":")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "fig1_resolution_curve")


def fig_ranks(target="average"):
    df = pd.read_csv(RESULTS / "p4_rank_sets.csv")
    d = df[df.target == target].sort_values("point_rank")
    fig, ax = plt.subplots(figsize=(5.2, 6.0))
    y = d.point_rank.to_numpy()
    ax.hlines(y, d.rank_lower, d.rank_upper, color="#1f77b4", lw=2)
    ax.plot(d.point_rank, y, "k|", ms=6)
    ax.set_xlabel("rank (95% simultaneous confidence set)")
    ax.set_ylabel(f"position in the top sample ({len(d)} models with per-item data)")
    ax.set_ylim(len(d) + 0.5, 0.5)
    ax.set_title(f"{LABELS[target]}: which ranks each top model could hold", fontsize=9)
    save(fig, f"fig2_rank_sets_{target}")


def fig_calibration(res):
    r = res["P6_calibration"]["results"]
    rows = []
    for key, v in r.items():
        split, target, method = key.split("|")
        rows.append((split, target, method, v["mean_exceedance"], v["p2.5"], v["p97.5"]))
    order = sorted(rows, key=lambda x: (x[0], x[1], x[2]))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    names = []
    for i, (split, target, method, m, lo, hi) in enumerate(order):
        col = "#2ca02c" if method in ("cluster", "cr1") else ("#d62728" if split[0] in "bc" else "#7f7f7f")
        ax.barh(i, m, color=col)
        ax.plot([lo, hi], [i, i], color="k", lw=0.8)
        tag = {
            "a_random_item": "random items",
            "b_mmlu_subject": "held-out subjects",
            "c_hellaswag_activity": "held-out activities",
        }[split]
        names.append(f"{LABELS[target]}, {tag}: {method} SE")
    ax.axvline(0.05, color="k", ls="--", lw=0.8)
    ax.set_yticks(range(len(order)), names, fontsize=7)
    ax.set_xlabel("share of pairs with |replication z| > 1.96 (nominal 0.05)")
    ax.invert_yaxis()
    save(fig, "fig3_calibration")


def fig_mde(res):
    e = res["P3_mde"]
    ts = [t for t in e if t in COLORS and t != "average"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.bar([LABELS[t] for t in ts], [e[t]["mde_pts"] for t in ts], color=[COLORS[t] for t in ts])
    ax.set_ylabel("MDE, 80% power (points)")
    ax.tick_params(axis="x", labelsize=7)
    save(fig, "fig4_mde")


def main() -> int:
    res = json.loads((RESULTS / "results.json").read_text())
    fig_resolution(res)
    fig_ranks("average")
    fig_ranks("mmlu")
    fig_calibration(res)
    fig_mde(res)
    print("figures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
