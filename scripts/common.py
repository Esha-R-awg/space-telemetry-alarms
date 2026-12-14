import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))


def args_and_cfg():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "..", "configs", "default.json"))
    ap.add_argument("--data", default=None, help="folder with train/, test/, labeled_anomalies.csv")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--detectors", default=None, help="comma list; default all in config")
    ap.add_argument("--channels", default=None, help="comma list of channels (debug)")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.data is None:
        a.data = os.path.join(HERE, "..", cfg["data_root"])
    os.makedirs(a.out, exist_ok=True)
    return a, cfg
