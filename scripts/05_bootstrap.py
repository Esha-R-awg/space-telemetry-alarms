"""Channel-level bootstrap CIs at the primary budget, and paired differences vs. the static policy."""
import os
import numpy as np
import pandas as pd
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg

a, cfg = args_and_cfg()
tab = os.path.join(a.out, "tables")
pc = pd.read_csv(os.path.join(tab, "perchannel.csv"))
pc = pc[pc.budget == cfg["primary_budget"]]
rng = np.random.default_rng(cfg["bootstrap"]["seed"])
NBOOT = cfg["bootstrap"]["n"]


def metrics(df):
    L, D = df.n_labels.sum(), df.n_detected.sum()
    A, TP, FP, N = df.n_alarm_events.sum(), df.n_tp_alarm.sum(), df.n_fp_alarm.sum(), df.n_steps.sum()
    rec = D / L if L else np.nan
    prec = TP / A if A else np.nan
    f05 = (1.25 * prec * rec / (0.25 * prec + rec)) if A and (prec + rec) > 0 else 0.0
    return np.array([rec, 1e4 * FP / N, prec, f05])


out = []
for (det, seed, mis), g in pc.groupby(["detector", "seed", "mission"]):
    chans = g.chan_id.unique()
    by = {p: gp.set_index("chan_id").loc[chans] for p, gp in g.groupby("policy")}
    idx = [rng.integers(0, len(chans), len(chans)) for _ in range(NBOOT)]
    for p, gp in by.items():
        pt = metrics(gp)
        bs = np.array([metrics(gp.iloc[i]) for i in idx])
        for j, nm in enumerate(["recall", "fa_per_10k", "precision", "f05"]):
            lo, hi = np.nanpercentile(bs[:, j], [2.5, 97.5])
            out.append(dict(detector=det, seed=seed, mission=mis, policy=p, contrast="level", metric=nm,
                            estimate=pt[j], ci_lo=lo, ci_hi=hi))
        if p != "static":
            base = by["static"]
            d_pt = pt - metrics(base)
            d_bs = np.array([metrics(gp.iloc[i]) - metrics(base.iloc[i]) for i in idx])
            for j, nm in enumerate(["recall", "fa_per_10k", "precision", "f05"]):
                lo, hi = np.nanpercentile(d_bs[:, j], [2.5, 97.5])
                out.append(dict(detector=det, seed=seed, mission=mis, policy=p, contrast="minus_static", metric=nm,
                                estimate=d_pt[j], ci_lo=lo, ci_hi=hi))
pd.DataFrame(out).to_csv(os.path.join(tab, "bootstrap_primary.csv"), index=False)
print("bootstrap rows", len(out))
