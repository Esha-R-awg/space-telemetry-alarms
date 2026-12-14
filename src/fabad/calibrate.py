"""Label-free false-alarm-budget calibration on pooled nominal calibration streams."""
import numpy as np
from . import policies as P
from .metrics import alarm_events


def pooled_fa_rate(z_list, policy, merge_gap):
    """Alarm events per 10k steps on nominal calibration streams (all alarms there are false)."""
    n = sum(len(z) for z in z_list)
    a = sum(len(alarm_events(policy(z), merge_gap)) for z in z_list)
    return 1e4 * a / n


def tau_grid(z_list, n_grid=240):
    """Candidate thresholds: a fixed linear/geometric ladder plus upper quantiles of the pooled
    calibration scores (so that bounded or discrete score distributions are resolved finely)."""
    allz = np.concatenate(z_list)
    hi = max(np.quantile(allz, 0.9999) * 1.5, 10.0)
    q = np.quantile(allz, 1 - np.geomspace(5e-2, 1e-5, 160))
    return np.unique(np.concatenate([np.linspace(0.5, 12, 116), np.geomspace(12, hi, n_grid - 116),
                                     q[q > 0], [allz.max() + 1e-9]]))


def smallest_tau(z_list, make_policy, budget, merge_gap, grid):
    """Lowest threshold reached by descending the grid from the top until the pooled calibration
    false-alarm rate first exceeds `budget` (the threshold one step above that point is returned).

    A descending scan is used instead of bisection because the event count is not monotone in tau:
    at very low thresholds alarms merge into one long event per channel, which would look "cheap".
    """
    g = np.sort(np.asarray(grid))[::-1]
    chosen = float(g[0])
    for t in g:
        if pooled_fa_rate(z_list, make_policy(t), merge_gap) > budget:
            break
        chosen = float(t)
    return chosen


def calibrate(policy_name, z_list, budget, merge_gap, k=3, n=5, hi_share=0.5):
    """Return policy parameters that meet `budget` false-alarm events / 10k steps on calibration data."""
    grid = tau_grid(z_list)
    if policy_name == "static":
        t = smallest_tau(z_list, lambda t: (lambda z: P.static(z, t)), budget, merge_gap, grid)
        return dict(tau=t)
    if policy_name == "kofn":
        t = smallest_tau(z_list, lambda t: (lambda z: P.k_of_n(z, t, k, n)), budget, merge_gap, grid)
        return dict(tau_lo=t, k=k, n=n)
    if policy_name == "severity":
        t_hi = smallest_tau(z_list, lambda t: (lambda z: P.static(z, t)), hi_share * budget, merge_gap, grid)
        sub = grid[grid <= t_hi]
        if sub.size == 0:
            sub = grid[:1]
        t_lo = smallest_tau(z_list, lambda t: (lambda z: P.severity_gated(z, t_hi, t, k, n)),
                            budget, merge_gap, sub)
        return dict(tau_hi=t_hi, tau_lo=min(t_lo, t_hi), k=k, n=n)
    raise ValueError(policy_name)


def apply(policy_name, params, z):
    if policy_name == "static":
        return P.static(z, params["tau"])
    if policy_name == "kofn":
        return P.k_of_n(z, params["tau_lo"], params["k"], params["n"])
    if policy_name == "severity":
        return P.severity_gated(z, params["tau_hi"], params["tau_lo"], params["k"], params["n"])
    raise ValueError(policy_name)
