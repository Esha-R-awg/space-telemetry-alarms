"""Integrity and leakage checks on the SMAP/MSL files. Writes tables/data_checks.csv."""
import os, json
import numpy as np
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg
from fabad.data import channel_table

a, cfg = args_and_cfg()
t = channel_table(a.data)
os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
t.drop(columns=["sequences"]).to_csv(os.path.join(a.out, "tables", "data_checks.csv"), index=False)
lens = [e - s + 1 for seqs in t.sequences for s, e in seqs]
summ = {}
for sc, g in t.groupby("spacecraft"):
    summ[sc] = dict(channels=int(len(g)), events=int(g.n_events.sum()), test_steps=int(g.n_test.sum()),
                    train_steps=int(g.n_train.sum()), length_mismatch=int((~g.length_matches).sum()),
                    labels_out_of_bounds=int((~g.labels_in_bounds).sum()),
                    test_starts_with_train_tail=int(g.test_starts_with_train_tail.sum()),
                    channels_with_train_outside_test_range=int((g.frac_train_outside_unit > 0).sum()),
                    mean_anomaly_frac=float(g.anomaly_frac.mean()),
                    channels_anomaly_frac_over_50pct=int((g.anomaly_frac > 0.5).sum()))
summ["event_length_quantiles"] = {q: float(np.quantile(lens, q)) for q in (0.1, 0.25, 0.33, 0.5, 0.75, 0.9)}
json.dump(summ, open(os.path.join(a.out, "tables", "data_summary.json"), "w"), indent=2)
print(json.dumps(summ, indent=2))
