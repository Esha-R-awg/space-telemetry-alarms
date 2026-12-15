"""Paper figures from the result tables (plain matplotlib; page width 7.2 in, 9/8/7 pt text)."""
# Methods: fig1_budget_adherence.png
# 1. Each detector's per-step scores were turned into robust z-scores using only past values.
# 2. For each requested false-alarm budget, thresholds were chosen on the mission's pooled nominal calibration split (no labels).
# 3. The realised false-alarm events per 10k test steps were then counted against the expert labels.
# 4. Static threshold vs budget-calibrated NDT (proposed); points are means over seeds for iForest and LSTM; dotted line: realised = requested; realised 0 is drawn at the "0" tick (0.3).
# Methods: fig2_tradeoff.png
# 1. Same calibration as fig1, across budgets 2-50 false alarms per 10k steps.
# 2. Event recall = share of labelled anomaly events with at least one alarm inside them.
# 3. Budget-calibrated NDT (proposed) tunes NDT strictness on nominal data to each budget; stars: original NDT with fixed pruning p = 0.13 (no budget).
# Methods: fig3_crossmission.png
# 1. Budget-calibrated NDT and static threshold; target-calibrated: budget 10/10k calibrated on the target mission's own nominal data.
# 2. Transferred, label-free: thresholds calibrated on the other mission's nominal data, reused unchanged.
# 3. Transferred, label-tuned: policy maximising event F0.5 on the other mission's test labels, reused unchanged.
# 4. Oracle: policy tuned on the target's own labels (upper bound, not deployable).
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg

a, cfg = args_and_cfg()
tab, figdir = os.path.join(a.out, "tables"), os.path.join(a.out, "figures")
os.makedirs(figdir, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
DET = {"value_dev": ("Value deviation", "#7f7f7f"), "iforest": ("Isolation Forest", "#1b9e77"),
       "ridge_ar": ("Ridge AR forecaster", "#d95f02"), "lstm": ("LSTM forecaster", "#4b3a9c")}
POL = {"static": ("Static threshold", "o", "-"), "severity": ("Severity-gated 3-of-5", "^", ":"),
       "ndt_budget": ("Budget-calibrated NDT (proposed)", "D", "--")}
main = pd.read_csv(os.path.join(tab, "main_inmission.csv"))
ndt = pd.read_csv(os.path.join(tab, "ndt.csv"))
cross = pd.read_csv(os.path.join(tab, "crossmission.csv"))
mm = main.groupby(["detector", "mission", "policy", "budget"], as_index=False)[["fa_per_10k", "recall", "precision", "f05", "median_delay", "short_recall"]].mean()
nm = ndt.groupby(["detector", "mission"], as_index=False)[["fa_per_10k", "recall"]].mean()

# ---- Fig 1: budget adherence
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, mis in zip(axs, ["SMAP", "MSL"]):
    B = np.array(cfg["budgets_per_10k"], float)
    ax.plot(B, B, ls=(0, (1, 2)), c="#6B6B6B", lw=1.2, zorder=0, label="realised = requested")
    for d, (lab, col) in DET.items():
        for p in ["static", "ndt_budget"]:
            g = mm[(mm.detector == d) & (mm.mission == mis) & (mm.policy == p)].sort_values("budget")
            ax.plot(g.budget, g.fa_per_10k.clip(lower=0.3), marker=POL[p][1], ls=POL[p][2], color=col, lw=1, ms=4,
                    label=f"{lab}, {POL[p][0].split(' (')[0][0].lower() + POL[p][0].split(' (')[0][1:]}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(B); ax.set_xticklabels([f"{int(b)}" for b in B])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0", "1", "3", "10", "30"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Requested false alarms per 10k steps")
    ax.set_title(f"{mis}: realised vs requested false-alarm rate")
    ax.margins(0.05)
axs[0].set_ylabel("Realised false alarms per 10k test steps")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.26), fontsize=7)
fig.savefig(os.path.join(figdir, "fig1_budget_adherence.png")); plt.close(fig)

# ---- Fig 2: recall vs realised false alarms
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, mis in zip(axs, ["SMAP", "MSL"]):
    for d in ["lstm", "ridge_ar"]:
        lab, col = DET[d]
        for p, (pl, mk, ls) in POL.items():
            g = mm[(mm.detector == d) & (mm.mission == mis) & (mm.policy == p)].sort_values("budget")
            ax.plot(g.fa_per_10k.clip(lower=0.3), g.recall, marker=mk, ls=ls, color=col, lw=1, ms=4, label=f"{lab}, {pl}")
        n = nm[(nm.detector == d) & (nm.mission == mis)]
        ax.plot(n.fa_per_10k.clip(lower=0.3), n.recall, marker="*", ms=10, ls="none", color=col, mec="k", mew=0.5,
                label=f"{lab}, NDT (Hundman 2018)")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xticks([0.3, 1, 3, 10, 30]); ax.set_xticklabels(["≤0.3", "1", "3", "10", "30"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Realised false alarms per 10k test steps")
    ax.set_title(f"{mis}: recall gained per false alarm")
axs[0].set_ylabel("Event recall")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.33), fontsize=7)
fig.savefig(os.path.join(figdir, "fig2_tradeoff.png")); plt.close(fig)

# ---- Fig 3: cross-mission
modes = [("A_target_calibrated", "Budget-calibrated NDT, target-calibrated"), ("B_transfer_labelfree", "Budget-calibrated NDT, transferred"),
         ("C_transfer_labeltuned_any", "Transferred, label-tuned"), ("Oracle_target_labeltuned_any", "Oracle (target labels)")]
cm = cross.copy()
cm = cm[(cm.policy.isin(["ndt_budget"])) | cm["mode"].str.startswith(("C_", "Oracle"))]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, metric, xl in zip(axs, ["fa_per_10k", "recall"], ["False alarms per 10k target steps", "Event recall on target"]):
    yt, yl = [], []
    y = 0
    for tgt in ["MSL", "SMAP"]:
        for d in ["lstm", "ridge_ar"]:
            lab, col = DET[d]
            for j, (mode, ml) in enumerate(modes):
                g = cm[(cm.target == tgt) & (cm.detector == d) & (cm["mode"] == mode)]
                if mode.startswith(("A_", "B_")):
                    g = g[g.policy == "ndt_budget"]
                v = g[metric].mean()
                ax.plot(v, y - j * 0.18, marker="osDv"[j], color=col, ms=4, ls="none",
                        label=ml if (tgt == "MSL" and d == "lstm") else None)
            yt.append(y - 0.27); yl.append(f"{'SMAP→MSL' if tgt == 'MSL' else 'MSL→SMAP'}\n{lab}")
            y -= 1
    ax.set_yticks(yt); ax.set_yticklabels(yl if metric == "fa_per_10k" else [])
    ax.set_xlabel(xl)
    if metric == "fa_per_10k":
        ax.axvline(cfg["primary_budget"], ls="--", c="#6B6B6B", lw=1)
        ax.set_xscale("log")
        ax.set_title("Transfer and the false-alarm budget (10 per 10k)")
    else:
        ax.set_xlim(0, 1.02); ax.set_title("Recall on the target mission")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=7)
fig.savefig(os.path.join(figdir, "fig3_crossmission.png")); plt.close(fig)
print("figures written")
