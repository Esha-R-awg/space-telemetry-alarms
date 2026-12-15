"""Budget-calibrated NDT: Hundman's NDT whose strictness is set, without labels, so that the pooled
nominal calibration streams produce at most B alarm events per 10k steps.

The knob is a single ordered ladder from strict to loose: pruning p from 0.95 down to 0 at the default
z range, then lower z_min values with p = 0 (more candidate sequences). As for the threshold policies,
the ladder is scanned from the strict end and the last setting before the calibration rate first
exceeds B is kept.
"""
import numpy as np
from . import policies as P
from .metrics import alarm_events

P_GRID = [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.17, 0.15, 0.13,
          0.11, 0.09, 0.07, 0.05, 0.03, 0.02, 0.01, 0.0]
LOOSE_ZMIN = [2.0, 1.5, 1.0]


def ladder():
    return [(None, p) for p in P_GRID] + [(z, 0.0) for z in LOOSE_ZMIN]


def calibration_streams(raw_cal, warmup):
    """Split each channel's calibration errors into NDT history (first `warmup`) and judged part."""
    return [(r[:warmup], r[warmup:]) for r in raw_cal]


def calibrate(raw_cal, budget, merge_gap, cfg, warmup=50, cache=None):
    """Return (z_min, p) meeting the budget on calibration data; cache holds candidates per z_min."""
    streams = calibration_streams(raw_cal, warmup)
    n = sum(len(t) for _, t in streams)
    cache = {} if cache is None else cache
    chosen = ladder()[0]
    for z, p in ladder():
        if z not in cache:
            cache[z] = [P.ndt_candidates(h, t, cfg, z_min=z) for h, t in streams]
        a = sum(len(alarm_events(P.ndt_prune(c, p), merge_gap)) for c in cache[z])
        if 1e4 * a / n > budget:
            break
        chosen = (z, p)
    return dict(z_min=chosen[0] if chosen[0] is not None else cfg["z_min"], prune_p=chosen[1])


def calibration_rate(raw_cal, params, merge_gap, cfg, warmup=50):
    streams = calibration_streams(raw_cal, warmup)
    n = sum(len(t) for _, t in streams)
    c2 = dict(cfg, z_min=params["z_min"], prune_p=params["prune_p"])
    a = sum(len(alarm_events(P.ndt(h, t, c2), merge_gap)) for h, t in streams)
    return 1e4 * a / n


def apply(raw_cal, raw_test, params, cfg):
    c2 = dict(cfg, z_min=params["z_min"], prune_p=params["prune_p"])
    return P.ndt(raw_cal, raw_test, c2)
