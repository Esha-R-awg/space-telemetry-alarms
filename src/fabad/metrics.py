"""Event-level evaluation: alarm events, detections, false alarms per 10k steps, detection delay."""
import numpy as np
from .policies import runs


MAX_ALARM_LEN = 100  # an alarm lasting longer re-notifies the operator every MAX_ALARM_LEN steps


def alarm_events(mask, merge_gap, max_len=None):
    """Alarm events: runs separated by <= merge_gap nominal steps are merged, then any event longer
    than max_len steps is split into consecutive pieces of at most max_len steps (re-notifications).

    Without the split, an always-on alarm would count as one event per channel and look almost free
    under event-level precision and false-alarm counts.
    """
    max_len = MAX_ALARM_LEN if max_len is None else max_len
    ev = runs(mask)
    if not ev:
        return []
    out = [list(ev[0])]
    for s, e in ev[1:]:
        if s - out[-1][1] - 1 <= merge_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    pieces = []
    for s, e in out:
        for a in range(s, e + 1, max_len):
            pieces.append((a, min(a + max_len - 1, e)))
    return pieces


def evaluate_channel(mask, labels, n, merge_gap, short_len):
    """Per-channel event counts. labels: list of inclusive [s, e]."""
    ev = alarm_events(mask, merge_gap)
    lab = [tuple(x) for x in labels]
    det, delays, short_tot, short_det = 0, [], 0, 0
    for s, e in lab:
        hit = np.flatnonzero(mask[s:e + 1])
        is_short = (e - s + 1) <= short_len
        short_tot += is_short
        if hit.size:
            det += 1
            delays.append(int(hit[0]))
            short_det += is_short
    tp_alarm = sum(any(a <= e and b >= s for s, e in lab) for a, b in ev)
    return dict(n_steps=n, n_labels=len(lab), n_detected=det, n_alarm_events=len(ev),
                n_tp_alarm=tp_alarm, n_fp_alarm=len(ev) - tp_alarm, delays=delays,
                n_short=short_tot, n_short_detected=short_det,
                alarm_points=int(mask.sum()), n_label_points=int(sum(e - s + 1 for s, e in lab)))


def aggregate(rows):
    """Micro-aggregate per-channel dicts into mission-level metrics."""
    tot = lambda k: float(sum(r[k] for r in rows))
    n, L, D = tot("n_steps"), tot("n_labels"), tot("n_detected")
    A, TP, FP = tot("n_alarm_events"), tot("n_tp_alarm"), tot("n_fp_alarm")
    rec = D / L if L else np.nan
    prec = TP / A if A else np.nan
    def fb(b):
        if not A or not np.isfinite(prec) or (prec + rec) == 0:
            return 0.0
        return (1 + b * b) * prec * rec / (b * b * prec + rec)
    delays = [d for r in rows for d in r["delays"]]
    S, SD = tot("n_short"), tot("n_short_detected")
    return dict(recall=rec, precision=prec, f1=fb(1.0), f05=fb(0.5),
                fa_per_10k=1e4 * FP / n, alarms_per_10k=1e4 * A / n,
                median_delay=float(np.median(delays)) if delays else np.nan,
                mean_delay=float(np.mean(delays)) if delays else np.nan,
                short_recall=SD / S if S else np.nan,
                alarm_duty=tot("alarm_points") / n,
                n_labels=int(L), n_detected=int(D), n_fp=int(FP), n_alarm_events=int(A), n_steps=int(n))


def point_adjusted_f1(mask, labels):
    """Point-adjusted F1 (for the sanity demonstration only; known to be inflated)."""
    y = np.zeros(len(mask), bool)
    for s, e in labels:
        y[s:e + 1] = True
    p = mask.copy()
    for s, e in labels:
        if p[s:e + 1].any():
            p[s:e + 1] = True
    tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
    return tp, fp, fn
