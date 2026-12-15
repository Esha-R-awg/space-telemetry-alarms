"""Calibrate alarm policies and evaluate all detectors under one event-level protocol.

Modes
  A  in-mission, label-free: budget calibrated on the mission's pooled nominal calibration split.
  B  cross-mission, label-free: thresholds calibrated on the *source* mission's calibration pool,
     applied unchanged to the target mission.
  C  cross-mission, label-tuned: policy chosen to maximise event F0.5 on the source mission's
     *test labels*, applied unchanged to the target (no target labels used). The in-target
     label-tuned oracle is reported only as an upper bound.
Also: Hundman-style NDT (label- and budget-free), ablations, random-score sanity check, bootstrap CIs.
"""
import glob, json, os, re
import numpy as np
import pandas as pd
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg
from fabad.data import channel_table
from fabad.scoring import rolling_robust_z, static_robust_z
from fabad import calibrate as C
from fabad import policies as P
from fabad import ndt_budget as NBG
from fabad.metrics import evaluate_channel, aggregate, point_adjusted_f1
from fabad.calibrate import pooled_fa_rate

a, cfg = args_and_cfg()
tabdir = os.path.join(a.out, "tables"); os.makedirs(tabdir, exist_ok=True)
info = channel_table(a.data).set_index("chan_id")
lens = [e - s + 1 for seqs in info.sequences for s, e in seqs]
short_len = float(np.quantile(lens, 0.33)) if cfg["short_len"] == "auto_p33" else float(cfg["short_len"])
missions = {m: info.index[info.spacecraft == m].tolist() for m in ["SMAP", "MSL"]}
G, NB = cfg["merge_gap"], cfg["normalisation"]
import fabad.metrics as _M
_M.MAX_ALARM_LEN = cfg["max_alarm_len"]
pol = cfg["policy"]
BUDGETS, B0 = cfg["budgets_per_10k"], cfg["primary_budget"]


def load_scores(path):
    d = np.load(path)
    out = {}
    for ch in info.index:
        rc, rt = d[f"{ch}|cal"].astype(np.float64), d[f"{ch}|test"].astype(np.float64)
        zc, zt = rolling_robust_z(rc, rt, NB["window"], NB["min_periods"], NB["sigma_floor"])
        sc, st = static_robust_z(rc[NB["skip_cal_warmup"]:], rt, NB["sigma_floor"])
        out[ch] = dict(raw_cal=rc, raw_test=rt, zc=zc[NB["skip_cal_warmup"]:], zt=zt, szc=sc, szt=st)
    return out


def run_masks(S, chans, maskfn, key="zt"):
    rows = []
    for ch in chans:
        m = maskfn(S[ch][key])
        r = evaluate_channel(m, info.loc[ch, "sequences"], len(m), G, short_len)
        r["chan_id"] = ch
        rows.append(r)
    return rows


def run_ndt_budget(S, chans, prm, test_cache):
    """Budget-calibrated NDT on the test streams; candidates are cached per (channel, z_min)."""
    rows = []
    c2 = dict(cfg["ndt"], z_min=prm["z_min"])
    for ch in chans:
        key = (ch, prm["z_min"])
        if key not in test_cache:
            test_cache[key] = P.ndt_candidates(S[ch]["raw_cal"], S[ch]["raw_test"], c2)
        m = P.ndt_prune(test_cache[key], prm["prune_p"])
        r = evaluate_channel(m, info.loc[ch, "sequences"], len(m), G, short_len)
        r["chan_id"] = ch
        rows.append(r)
    return rows


def record(store, base, rows, extra=None):
    d = dict(base); d.update(aggregate(rows))
    if extra: d.update(extra)
    store.append(d)


main, abl, cross, ndt_rows, sanity, perchan = [], [], [], [], [], []
files = sorted(glob.glob(os.path.join(a.out, "scores", "*.npz")))
for f in files:
    det, seed = re.match(r"(.+)_s(\d+)\.npz", os.path.basename(f)).groups(); seed = int(seed)
    print("evaluating", det, seed, flush=True)
    S = load_scores(f)
    params_A = {}
    test_cache = {}
    # ---------------- Mode A: in-mission label-free budgets
    for m, chans in missions.items():
        zc = [S[c]["zc"] for c in chans]
        for B in BUDGETS:
            for name in ["static", "kofn", "severity"]:
                prm = C.calibrate(name, zc, B, G, pol["k"], pol["n"], pol["hi_share"])
                params_A[(m, B, name)] = prm
                rows = run_masks(S, chans, lambda z: C.apply(name, prm, z))
                cal_fa = pooled_fa_rate(zc, lambda z: C.apply(name, prm, z), G)
                record(main, dict(detector=det, seed=seed, mission=m, mode="A_inmission", policy=name,
                                  budget=B), rows, dict(cal_fa_per_10k=cal_fa, params=json.dumps(prm)))
                for r in rows:
                    perchan.append(dict(detector=det, seed=seed, mission=m, policy=name, budget=B, **{k: v for k, v in r.items() if k != "delays"}))
        # ---------------- budget-calibrated NDT (proposed): Hundman's NDT with label-free strictness
        rc = [S[c]["raw_cal"] for c in chans]
        cal_cache = {}
        for B in BUDGETS:
            prm = NBG.calibrate(rc, B, G, cfg["ndt"], warmup=NB["skip_cal_warmup"], cache=cal_cache)
            params_A[(m, B, "ndt_budget")] = prm
            rows = run_ndt_budget(S, chans, prm, test_cache)
            cal_fa = NBG.calibration_rate(rc, prm, G, cfg["ndt"], warmup=NB["skip_cal_warmup"])
            record(main, dict(detector=det, seed=seed, mission=m, mode="A_inmission", policy="ndt_budget",
                              budget=B), rows, dict(cal_fa_per_10k=cal_fa, params=json.dumps(prm)))
            for r in rows:
                perchan.append(dict(detector=det, seed=seed, mission=m, policy="ndt_budget", budget=B, **{k: v for k, v in r.items() if k != "delays"}))
        # ---------------- ablations at the primary budget
        for k, n in cfg["ablations"]["kofn_variants"]:
            prm = C.calibrate("kofn", zc, B0, G, k, n)
            record(abl, dict(detector=det, seed=seed, mission=m, ablation=f"kofn_{k}of{n}", budget=B0),
                   run_masks(S, chans, lambda z: C.apply("kofn", prm, z)), dict(params=json.dumps(prm)))
            prm = C.calibrate("severity", zc, B0, G, k, n, pol["hi_share"])
            record(abl, dict(detector=det, seed=seed, mission=m, ablation=f"severity_{k}of{n}", budget=B0),
                   run_masks(S, chans, lambda z: C.apply("severity", prm, z)), dict(params=json.dumps(prm)))
        for hs in cfg["ablations"]["hi_shares"]:
            prm = C.calibrate("severity", zc, B0, G, pol["k"], pol["n"], hs)
            record(abl, dict(detector=det, seed=seed, mission=m, ablation=f"severity_hishare{hs}", budget=B0),
                   run_masks(S, chans, lambda z: C.apply("severity", prm, z)), dict(params=json.dumps(prm)))
        szc = [S[c]["szc"] for c in chans]
        for name in ["static", "kofn", "severity"]:
            prm = C.calibrate(name, szc, B0, G, pol["k"], pol["n"], pol["hi_share"])
            record(abl, dict(detector=det, seed=seed, mission=m, ablation=f"staticnorm_{name}", budget=B0),
                   run_masks(S, chans, lambda z: C.apply(name, prm, z), key="szt"), dict(params=json.dumps(prm)))
        # ---------------- NDT (Hundman et al. 2018), label- and budget-free
        rows = []
        for ch in chans:
            mk = P.ndt(S[ch]["raw_cal"], S[ch]["raw_test"], cfg["ndt"])
            r = evaluate_channel(mk, info.loc[ch, "sequences"], len(mk), G, short_len); rows.append(r)
        record(ndt_rows, dict(detector=det, seed=seed, mission=m, policy="NDT_pruned"), rows)
        # ---------------- sanity: point-adjusted F1 vs event metrics (static policy, primary budget)
        prm = params_A[(m, B0, "static")]
        tp = fp = fn = 0
        for ch in chans:
            t_, f_, n_ = point_adjusted_f1(C.apply("static", prm, S[ch]["zt"]), info.loc[ch, "sequences"])
            tp += t_; fp += f_; fn += n_
        pa = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        ev = [r for r in main if r["detector"] == det and r["seed"] == seed and r["mission"] == m
              and r["policy"] == "static" and r["budget"] == B0][0]
        sanity.append(dict(detector=det, seed=seed, mission=m, pa_f1=pa, event_f1=ev["f1"], event_f05=ev["f05"],
                           recall=ev["recall"], fa_per_10k=ev["fa_per_10k"]))
    # ---------------- Mode B and C: cross-mission
    for src, tgt in [("SMAP", "MSL"), ("MSL", "SMAP")]:
        tch, sch = missions[tgt], missions[src]
        for name in ["static", "kofn", "severity"]:
            prm = params_A[(src, B0, name)]
            record(cross, dict(detector=det, seed=seed, source=src, target=tgt, mode="B_transfer_labelfree",
                               policy=name, budget=B0), run_masks(S, tch, lambda z: C.apply(name, prm, z)),
                   dict(params=json.dumps(prm)))
            prm_t = params_A[(tgt, B0, name)]
            record(cross, dict(detector=det, seed=seed, source=tgt, target=tgt, mode="A_target_calibrated",
                               policy=name, budget=B0), run_masks(S, tch, lambda z: C.apply(name, prm_t, z)),
                   dict(params=json.dumps(prm_t)))
        prm = params_A[(src, B0, "ndt_budget")]
        record(cross, dict(detector=det, seed=seed, source=src, target=tgt, mode="B_transfer_labelfree",
                           policy="ndt_budget", budget=B0), run_ndt_budget(S, tch, prm, test_cache),
               dict(params=json.dumps(prm)))
        prm_t = params_A[(tgt, B0, "ndt_budget")]
        record(cross, dict(detector=det, seed=seed, source=tgt, target=tgt, mode="A_target_calibrated",
                           policy="ndt_budget", budget=B0), run_ndt_budget(S, tch, prm_t, test_cache),
               dict(params=json.dumps(prm_t)))
        # label-tuned on source test labels
        grid = C.tau_grid([S[c]["zc"] for c in sch])
        coarse = grid[np.linspace(0, len(grid) - 1, 40).astype(int)]
        cands = [("static", dict(tau=t)) for t in coarse]
        for k, n in cfg["ablations"]["kofn_variants"]:
            cands += [("kofn", dict(tau_lo=t, k=k, n=n)) for t in coarse]
        c15 = coarse[::3]
        cands += [("severity", dict(tau_hi=h, tau_lo=l, k=pol["k"], n=pol["n"])) for h in c15 for l in c15 if l < h]

        def best_on(chans):
            best = None
            for name, prm in cands:
                agg = aggregate(run_masks(S, chans, lambda z: C.apply(name, prm, z)))
                if best is None or agg["f05"] > best[2]["f05"]:
                    best = (name, prm, agg)
            return best
        for family in ["any", "static"]:
            sub = cands if family == "any" else [c for c in cands if c[0] == "static"]
            saved = cands
            cands = sub
            bn, bp, bagg = best_on(sch)
            record(cross, dict(detector=det, seed=seed, source=src, target=tgt, mode=f"C_transfer_labeltuned_{family}",
                               policy=bn, budget=np.nan), run_masks(S, tch, lambda z: C.apply(bn, bp, z)),
                   dict(params=json.dumps(bp), source_f05=bagg["f05"]))
            on, op, oagg = best_on(tch)
            record(cross, dict(detector=det, seed=seed, source=tgt, target=tgt, mode=f"Oracle_target_labeltuned_{family}",
                               policy=on, budget=np.nan), run_masks(S, tch, lambda z: C.apply(on, op, z)),
                   dict(params=json.dumps(op)))
            cands = saved

for name, store in [("main_inmission", main), ("ablations", abl), ("crossmission", cross),
                    ("ndt", ndt_rows), ("sanity_pointadjust", sanity), ("perchannel", perchan)]:
    pd.DataFrame(store).to_csv(os.path.join(tabdir, f"{name}.csv"), index=False)
json.dump(dict(short_len=short_len), open(os.path.join(tabdir, "eval_meta.json"), "w"))
print("short_len", short_len, "done")
