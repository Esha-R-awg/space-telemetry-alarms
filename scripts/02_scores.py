"""Fit each detector per channel on the fit split and score calibration + test segments.

Writes scores/<detector>_s<seed>.npz with arrays '<chan>|cal' and '<chan>|test', and timing rows.
"""
import os, time, resource
import numpy as np
import pandas as pd
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # works with PYTHONSAFEPATH
from common import args_and_cfg
from fabad.data import load_labels, load_channel, split_train
from fabad.detectors import DETECTORS

a, cfg = args_and_cfg()
labels = load_labels(a.data)
chans = labels.chan_id.tolist() if a.channels is None else a.channels.split(",")
# lstm_full (Hundman-size LSTM) is slow on CPU and runs only when asked: --detectors lstm_full
dets = cfg.get("default_detectors", list(cfg["detectors"])) if a.detectors is None else a.detectors.split(",")
os.makedirs(os.path.join(a.out, "scores"), exist_ok=True)
timing = []
for det in dets:
    seeds = cfg.get("detector_seeds", {}).get(det, cfg["seeds"] if det in cfg["seeded_detectors"] else [0])
    for seed in seeds:
        path = os.path.join(a.out, "scores", f"{det}_s{seed}.npz")
        if os.path.exists(path) and a.channels is None:
            print("skip existing", path); continue
        arrs = {}
        t_all = time.time()
        for ch in chans:
            tr, te = load_channel(a.data, ch)
            fit, cal = split_train(tr, cfg["cal_frac"])
            t0 = time.time()
            c, t = DETECTORS[det](fit, cal, te, cfg["detectors"][det], seed)
            dt = time.time() - t0
            arrs[f"{ch}|cal"] = np.asarray(c, np.float32)
            arrs[f"{ch}|test"] = np.asarray(t, np.float32)
            timing.append(dict(detector=det, seed=seed, chan_id=ch, seconds=dt,
                               steps=len(cal) + len(te), n_fit=len(fit)))
        np.savez_compressed(path, **arrs)
        print(f"{det} seed {seed}: {time.time()-t_all:.1f}s for {len(chans)} channels", flush=True)
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
tp = os.path.join(a.out, "tables", "timing_raw.csv")
os.makedirs(os.path.dirname(tp), exist_ok=True)
df = pd.DataFrame(timing)
if len(df):
    df["peak_rss_mb_process"] = peak_mb
    df.to_csv(tp, mode="a", header=not os.path.exists(tp), index=False)
print("peak RSS MB:", round(peak_mb, 1))
