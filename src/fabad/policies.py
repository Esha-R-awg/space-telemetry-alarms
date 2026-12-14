"""Alarm policies applied to an anomaly-score stream z (1-D). All return boolean alarm masks."""
import numpy as np


def static(z, tau):
    return z > tau


def k_of_n(z, tau_lo, k, n):
    """Alarm at t when at least k of the last n scores (t-n+1..t) exceed tau_lo (causal)."""
    hit = (z > tau_lo).astype(np.int32)
    c = np.convolve(hit, np.ones(n, dtype=np.int32))[: len(z)]
    return c >= k


def severity_gated(z, tau_hi, tau_lo, k, n):
    """Proposed: immediate alarm for extreme scores, temporal confirmation for moderate ones."""
    return static(z, tau_hi) | k_of_n(z, tau_lo, k, n)


def runs(mask):
    """Inclusive (start, end) index pairs of True runs."""
    m = np.asarray(mask, dtype=np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m, [0]]))
    st = np.flatnonzero(d == 1)
    en = np.flatnonzero(d == -1) - 1
    return list(zip(st.tolist(), en.tolist()))


# ---------------------------------------------------------------- Hundman et al. (2018) NDT
def ndt(errors_hist, errors_test, cfg):
    """Nonparametric dynamic thresholding with pruning, re-implemented from Hundman et al. (2018).

    errors_hist: smoothed errors preceding the test stream (calibration) used as initial history.
    The test stream is processed in consecutive batches; each batch is judged against a window of the
    previous `window` smoothed errors plus the batch (causal). Returns a boolean alarm mask for test.
    """
    zs = np.arange(cfg["z_min"], cfg["z_max"] + 1e-9, cfg["z_step"])
    p = cfg["prune_p"]
    W, B = cfg["window"], cfg["batch"]
    allerr = np.concatenate([errors_hist, errors_test]).astype(np.float64)
    off = len(errors_hist)
    alarm = np.zeros(len(errors_test), dtype=bool)
    for b0 in range(0, len(errors_test), B):
        b1 = min(b0 + B, len(errors_test))
        lo = max(0, off + b1 - W)
        e = allerr[lo: off + b1]
        mu, sd = e.mean(), e.std()
        if sd <= 0:
            continue
        best, best_eps = -np.inf, None
        for zz in zs:
            eps = mu + zz * sd
            below = e[e < eps]
            above = e > eps
            if not above.any() or below.size < 2:
                continue
            nseq = len(runs(above))
            dmu = (mu - below.mean()) / mu if mu > 0 else 0.0
            dsd = (sd - below.std()) / sd
            score = (dmu + dsd) / (above.sum() + nseq ** 2)
            if score > best:
                best, best_eps = score, eps
        if best_eps is None:
            continue
        above = e > best_eps
        seqs = runs(above)
        if not seqs:
            continue
        maxes = np.array([e[s:t + 1].max() for s, t in seqs])
        order = np.argsort(-maxes)
        nominal_max = e[~above].max() if (~above).any() else 0.0
        m = np.concatenate([maxes[order], [nominal_max]])
        keep_upto = -1
        for i in range(len(m) - 1):
            if m[i] > 0 and (m[i] - m[i + 1]) / m[i] >= p:
                keep_upto = i
        keep = set(order[: keep_upto + 1].tolist())
        for j, (s, t) in enumerate(seqs):
            if j in keep:
                gs, gt = lo + s - off, lo + t - off
                gs, gt = max(gs, b0 - 0), gt  # only flag inside the current batch or later
                gs = max(gs, b0)
                if gt >= gs:
                    alarm[gs: min(gt, b1 - 1) + 1] = True
    return alarm
