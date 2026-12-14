"""Loading NASA SMAP/MSL telemetry (Hundman et al., 2018) and integrity/leakage checks."""
import ast
import os
import numpy as np
import pandas as pd


def load_labels(root):
    df = pd.read_csv(os.path.join(root, "labeled_anomalies.csv"))
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    # The official file lists channel P-2 twice (rows 17 and 51, different label spans, one test array).
    # Keep the first row so that every channel is evaluated once; see docs/03_methodology.md.
    return df.drop_duplicates("chan_id", keep="first").reset_index(drop=True)


def load_channel(root, chan):
    tr = np.load(os.path.join(root, "train", f"{chan}.npy")).astype(np.float32)
    te = np.load(os.path.join(root, "test", f"{chan}.npy")).astype(np.float32)
    return tr, te


def channel_table(root):
    """One row per (spacecraft, channel) with lengths and integrity flags."""
    df = load_labels(root)
    rows = []
    for r in df.itertuples(index=False):
        tr, te = load_channel(root, r.chan_id)
        seqs = r.anomaly_sequences
        in_bounds = all(0 <= s <= e < te.shape[0] for s, e in seqs)
        # leakage / provenance checks
        tail_dup = bool(te.shape[0] >= 50 and tr.shape[0] >= 50 and np.allclose(tr[-50:, 0], te[:50, 0]))
        frac_train_outside = float(np.mean((tr[:, 0] < -1.0001) | (tr[:, 0] > 1.0001)))
        rows.append(dict(chan_id=r.chan_id, spacecraft=r.spacecraft, n_train=tr.shape[0],
                         n_test=te.shape[0], n_feat=tr.shape[1], num_values=r.num_values,
                         length_matches=(te.shape[0] == r.num_values), labels_in_bounds=in_bounds,
                         n_events=len(seqs), anomaly_frac=sum(e - s + 1 for s, e in seqs) / te.shape[0],
                         test_starts_with_train_tail=tail_dup, frac_train_outside_unit=frac_train_outside,
                         test_min=float(te[:, 0].min()), test_max=float(te[:, 0].max()),
                         sequences=seqs))
    return pd.DataFrame(rows)


def split_train(tr, cal_frac):
    """Chronological split of the (nominal) training series into fit and calibration parts."""
    n_cal = int(round(tr.shape[0] * cal_frac))
    return tr[:-n_cal], tr[-n_cal:]
