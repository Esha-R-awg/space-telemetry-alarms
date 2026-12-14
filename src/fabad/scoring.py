"""Turning raw scores into comparable anomaly scores z_t (label-free, causal)."""
import numpy as np
import pandas as pd

IQR_TO_SIGMA = 1.349


def rolling_robust_z(cal_scores, test_scores, window, min_periods, sigma_floor=0.01, z_clip=1e4):
    """Causal robust z-score: (s_t - median) / (IQR/1.349) over the previous `window` scores.

    The calibration stream precedes the test stream, so test normalisation starts from nominal history.
    Only past values are used (closed='left'), so no future information enters z_t.
    """
    s = pd.Series(np.concatenate([cal_scores, test_scores]).astype(np.float64))
    r = s.rolling(window, min_periods=min_periods, closed="left")
    med = r.median()
    iqr = r.quantile(0.75) - r.quantile(0.25)
    # warm-up: expanding stats over the first values
    e = s.expanding(min_periods=2)
    med = med.fillna(e.median().shift(1))
    iqr = iqr.fillna((e.quantile(0.75) - e.quantile(0.25)).shift(1))
    sig = iqr / IQR_TO_SIGMA
    # Absolute floor on the scale (scores are in units of the [-1, 1]-scaled telemetry or detector output):
    # constant channels would otherwise give unbounded z for any change and dominate pooled calibration.
    z = ((s - med) / (sig.clip(lower=sigma_floor))).to_numpy(copy=True)
    z[~np.isfinite(z)] = 0.0
    z = np.clip(z, -z_clip, z_clip)
    n = len(cal_scores)
    return z[:n], z[n:]


def static_robust_z(cal_scores, test_scores, sigma_floor=0.01):
    """Ablation: normalise with fixed median/IQR of the calibration scores."""
    med = np.median(cal_scores)
    sig = (np.quantile(cal_scores, 0.75) - np.quantile(cal_scores, 0.25)) / IQR_TO_SIGMA
    sig = max(sig, sigma_floor)
    return (cal_scores - med) / sig, (test_scores - med) / sig
