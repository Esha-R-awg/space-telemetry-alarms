"""Recall at matched realised false-alarm rates, with channel-bootstrap CIs for policy differences.

Each policy is run at budgets 2-50 per 10k; its realised (test) false-alarm rate differs from the
requested one, so policies are compared on their operating curves: recall is interpolated (linearly
in log10 false-alarm rate, after making the curve monotone) at target rates of 1, 2 and 5 per 10k.
A target outside a curve's realised range gives NaN. Uncertainty: channels are resampled within a
mission (the same resample for every policy and seed); seeded detectors are averaged over seeds.
"""
import os
import numpy as np
import pandas as pd
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg

a, cfg = args_and_cfg()
tab = os.path.join(a.out, "tables")
pc = pd.read_csv(os.path.join(tab, "perchannel.csv"))
TARGETS = [1.0, 2.0, 5.0]
POLICIES = ["static", "severity", "ndt_budget"]
NBOOT = 1000
rng = np.random.default_rng(cfg["bootstrap"]["seed"])


def interp_curves(fa, rec):
    """fa, rec: (..., n_budgets). Returns (..., len(TARGETS)) recall at the target FA rates."""
    out = np.full(fa.shape[:-1] + (len(TARGETS),), np.nan)
    flat_fa, flat_rec = fa.reshape(-1, fa.shape[-1]), rec.reshape(-1, rec.shape[-1])
    flat_out = out.reshape(-1, len(TARGETS))
    for i in range(flat_fa.shape[0]):
        x = np.log10(np.maximum(flat_fa[i], 1e-3)); y = flat_rec[i]
        o = np.argsort(x, kind="stable"); x, y = x[o], np.maximum.accumulate(y[o])
        for j, t in enumerate(np.log10(TARGETS)):
            if x[0] <= t <= x[-1]:
                flat_out[i, j] = np.interp(t, x, y)
    return out


rows = []
for (det, mis), g in pc.groupby(["detector", "mission"]):
    if det == "random":
        continue
    seeds = sorted(g.seed.unique()); budgets = sorted(g.budget.unique())
    chans = sorted(g.chan_id.unique()); C = len(chans)
    # arrays [seed, policy, budget, channel]
    D = np.zeros((len(seeds), len(POLICIES), len(budgets), C)); F = np.zeros_like(D)
    idx = {c: i for i, c in enumerate(chans)}
    for r in g.itertuples(index=False):
        if r.policy not in POLICIES:
            continue
        k = (seeds.index(r.seed), POLICIES.index(r.policy), budgets.index(r.budget), idx[r.chan_id])
        D[k], F[k] = r.n_detected, r.n_fp_alarm
    one = g[(g.seed == seeds[0]) & (g.policy == "static") & (g.budget == budgets[0])].set_index("chan_id").loc[chans]
    L, N = one.n_labels.to_numpy(float), one.n_steps.to_numpy(float)

    def curves(w):  # w: (B, C) channel weights -> recall@targets (B, seed, policy, target)
        rec = np.einsum("bc,spkc->bspk", w, D) / (w @ L)[:, None, None, None]
        fa = 1e4 * np.einsum("bc,spkc->bspk", w, F) / (w @ N)[:, None, None, None]
        return interp_curves(fa, rec)

    point = np.nanmean(curves(np.ones((1, C))), axis=1)[0]          # (policy, target)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(NBOOT)]).astype(float)
    boot = np.nanmean(curves(W), axis=1)                             # (boot, policy, target)
    for pi, pol in enumerate(POLICIES):
        for ti, t in enumerate(TARGETS):
            rec = dict(detector=det, mission=mis, policy=pol, fa_target=t, recall=point[pi, ti],
                       ci_lo=np.nanpercentile(boot[:, pi, ti], 2.5) if np.isfinite(boot[:, pi, ti]).any() else np.nan,
                       ci_hi=np.nanpercentile(boot[:, pi, ti], 97.5) if np.isfinite(boot[:, pi, ti]).any() else np.nan)
            if pol != "static":
                d = boot[:, pi, ti] - boot[:, 0, ti]
                ok = np.isfinite(d)
                rec.update(diff_vs_static=point[pi, ti] - point[0, ti],
                           diff_ci_lo=np.percentile(d[ok], 2.5) if ok.mean() > 0.9 else np.nan,
                           diff_ci_hi=np.percentile(d[ok], 97.5) if ok.mean() > 0.9 else np.nan)
            rows.append(rec)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(tab, "matched_fa_recall.csv"), index=False)
print(out.round(3).to_string(index=False))

# ---- point estimates of delay and short-event recall at matched realised false-alarm rates
mi = pd.read_csv(os.path.join(tab, "main_inmission.csv"))
mi = mi[(mi.detector != "random") & mi.policy.isin(POLICIES)]
mm = mi.groupby(["detector", "mission", "policy", "budget"], as_index=False)[
    ["fa_per_10k", "recall", "median_delay", "short_recall", "precision"]].mean()
rows2 = []
for (det, mis, pol), g in mm.groupby(["detector", "mission", "policy"]):
    g = g.sort_values("fa_per_10k")
    x = np.log10(np.maximum(g.fa_per_10k.to_numpy(), 1e-3))
    for t in TARGETS:
        lt = np.log10(t)
        rec = dict(detector=det, mission=mis, policy=pol, fa_target=t)
        for col in ["median_delay", "short_recall", "precision"]:
            y = g[col].to_numpy(float); ok = np.isfinite(y)
            rec[col] = np.interp(lt, x[ok], y[ok]) if ok.sum() >= 2 and x[ok][0] <= lt <= x[ok][-1] else np.nan
        rows2.append(rec)
pd.DataFrame(rows2).to_csv(os.path.join(tab, "matched_fa_delay.csv"), index=False)
print("matched_fa_delay.csv written")
