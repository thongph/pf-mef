"""Figures of the results section.

    python make_figures.py

fig_loc_rate.pdf  (Figure 2) localisation of mismatched views (L2, L2E) against the mismatch rate, from ../results_v3.
fig_views.pdf     (Figure 3) localisation of mismatched views against the number of views V', from the L4 runs of
                  run_ver4.py: ../results_v3/L4/L4_*.csv (shipped) or, if that folder is empty, results/ver4/L4_*.csv
                  (create them with  python run_ver4.py --only L4).
Both are written to ../figures/.
"""
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("PFMEF_RESULTS") or os.path.join(HERE, "..", "results_v3")  # PFMEF_RESULTS overrides the results folder
FIG = os.path.join(HERE, "..", "figures")
C = ["BDGP", "CiteSeer", "Cora", "ACM"]
REAL = ["COIL20-MV", "Fashion-MV", "KMNIST-MV", "USPS-MV", "NG5-MV"]
SPLIT = ["Yeast", "Ecoli", "PenDigits", "Waveform"]
METHODS = [("PF-MEF-V rho", r"$\rho^V$", "#1f4e9e", "o", "-", 2.2), ("PF-MEF-V", "PF-MEF-V", "#1f4e9e", "s", "--", 1.4),
           ("NC-view", "NC-view", "#8c8c8c", "^", "-", 1.2), ("HOAD-view", "HOAD-view", "#c0504d", "D", "-", 1.2),
           ("SRLSP-view", "SRLSP-view", "#e69f00", "v", "-", 1.2), ("CrossPred", "CrossPred", "#4d4d4d", "x", ":", 1.2)]


def load(exp):
    return pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RES, exp, "*.csv"))], ignore_index=True)


def fig_loc_rate():
    L2, L2E = load("L2"), load("L2E")
    panels = [("Groups A+B", L2[~L2.dataset.isin(C)]), ("Group C", L2[L2.dataset.isin(C)]),
              ("Group E-real", L2E[L2E.dataset.isin(REAL)]), ("Group E-split", L2E[L2E.dataset.isin(SPLIT)])]
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.1))
    for a, (title, df) in zip(ax, panels):
        rates = sorted(df.rate.unique())
        for m, lab, col, mk, ls, lw in METHODS:
            y = [df[(df.method == m) & (df.rate == r)].AUROC.mean() for r in rates]
            a.plot([100 * r for r in rates], y, color=col, marker=mk, ls=ls, lw=lw, ms=4, label=lab)
        a.set_title(title, fontsize=10); a.set_xlabel("mismatched samples (%)", fontsize=9)
        a.set_xticks([100 * r for r in rates]); a.tick_params(labelsize=8); a.grid(alpha=.3)
    ax[0].set_ylabel("AUROC (all observed pairs)", fontsize=9)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_loc_rate.pdf"), bbox_inches="tight"); plt.close(fig)
    print("written figures/fig_loc_rate.pdf")


def fig_views():
    fs = glob.glob(os.path.join(RES, "L4", "L4_*.csv")) or glob.glob(os.path.join(HERE, "results", "ver4", "L4_*.csv"))
    if not fs:
        print("figures/fig_views.pdf skipped: no L4_*.csv in ../results_v3/L4 or results/ver4 (run  python run_ver4.py --only L4  first)")
        return
    df = pd.concat([pd.read_csv(f) for f in fs])
    df = df[df.method == "PF r only"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for d, g in df.groupby("dataset"):
        m = g.groupby("V").AUROC.mean()
        ax.plot(m.index, m.values, marker="o", label=d)
    ax.set_xlabel("number of views V'"); ax.set_ylabel("AUROC (all pairs)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_views.pdf")); plt.close(fig)
    print("written figures/fig_views.pdf")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_loc_rate()
    fig_views()
