"""Write the LaTeX tables used in paper/main.tex directly from results/tables (no hand-typed numbers)."""
import os
import numpy as np
import pandas as pd
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg

a, cfg = args_and_cfg()
tab = os.path.join(a.out, "tables")
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "tables")
os.makedirs(dst, exist_ok=True)
DN = {"lstm": "LSTM", "ridge_ar": "Ridge AR", "iforest": "iForest", "value_dev": "Value dev."}
f2 = lambda v: "--" if not np.isfinite(v) else f"{v:.2f}"

# ---- Table: recall at matched realised false-alarm rate
mf = pd.read_csv(os.path.join(tab, "matched_fa_recall.csv"))
lines = []
for mis in ["SMAP", "MSL"]:
    for det in ["lstm", "ridge_ar", "iforest"]:
        cells = [mis if det == "lstm" else "", DN[det]]
        for t in [2.0, 5.0]:
            g = mf[(mf.detector == det) & (mf.mission == mis) & (mf.fa_target == t)].set_index("policy")
            s, v, n = g.loc["static"], g.loc["severity"], g.loc["ndt_budget"]
            d = n.diff_vs_static
            ci = (f"[{n.diff_ci_lo:+.2f}, {n.diff_ci_hi:+.2f}]" if np.isfinite(n.diff_ci_lo) else "")
            sig = np.isfinite(n.diff_ci_lo) and n.diff_ci_lo > 0
            nd = f"\\textbf{{{f2(n.recall)}}}" if sig else f2(n.recall)
            cells += [f2(s.recall), f2(v.recall), nd, (f"{d:+.2f} {ci}" if np.isfinite(d) else "--")]
        lines.append(" & ".join(cells) + r" \\")
    if mis == "SMAP":
        lines.append(r"\midrule")
open(os.path.join(dst, "matched_recall.tex"), "w").write("\n".join(lines) + "\n")

# ---- Table: budget adherence and transfer
mi = pd.read_csv(os.path.join(tab, "main_inmission.csv"))
mi = mi[mi.detector.isin(["lstm", "ridge_ar", "iforest", "value_dev"])]
r = mi.groupby(["detector", "mission", "policy", "budget"], as_index=False).fa_per_10k.mean()
r["ratio"] = r.fa_per_10k / r.budget
cr = pd.read_csv(os.path.join(tab, "crossmission.csv"))
cr = cr[cr.detector.isin(["lstm", "ridge_ar", "iforest", "value_dev"]) & (cr["mode"] == "B_transfer_labelfree")]
crg = cr.groupby(["detector", "source", "policy"], as_index=False).fa_per_10k.mean()
PN = {"static": "Static threshold", "kofn": "3-of-5 persistence", "severity": "Severity-gated 3-of-5",
      "ndt_budget": "Budget-calibrated NDT"}
lines = []
for p in ["static", "kofn", "severity", "ndt_budget"]:
    g = r[r.policy == p]; t = crg[crg.policy == p]
    lines.append(" & ".join([PN[p], f"{int((g.fa_per_10k > g.budget).sum())}/{len(g)}", f"{g.ratio.median():.2f}",
                             f"{int((t.fa_per_10k > cfg['primary_budget']).sum())}/{len(t)}",
                             f"{t.fa_per_10k.max():.1f}"]) + r" \\")
open(os.path.join(dst, "adherence.tex"), "w").write("\n".join(lines) + "\n")
print(open(os.path.join(dst, "matched_recall.tex")).read()); print(open(os.path.join(dst, "adherence.tex")).read())
