"""Anomaly scorers. Each returns raw (unnormalised) scores for the calibration and test segments.

All scorers are fitted on the *fit* part of the training series only. Column 0 is the telemetry value;
the remaining columns are one-hot command encodings (Hundman et al., 2018).
"""
import numpy as np


def _windows(x, L):
    """Sliding windows (n-L, L) of a 1-D array predicting x[L:]."""
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x[:-1], L)  # rows i -> x[i:i+L], target x[i+L]


def _pad_front(scores, L, total):
    out = np.full(total, np.nan, dtype=np.float64)
    out[L:] = scores
    if L > 0:
        fill = np.nanmedian(scores) if np.isfinite(scores).any() else 0.0
        out[:L] = fill
    return out


def ewma(x, span):
    if span is None or span <= 1:
        return x
    a = 2.0 / (span + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    acc = x[0]
    for i, v in enumerate(x):
        acc = a * v + (1 - a) * acc
        out[i] = acc
    return out


# ---------------------------------------------------------------- value deviation (no model)
def value_dev(fit, cal, test, cfg, seed):
    med = np.median(fit[:, 0])
    return np.abs(cal[:, 0] - med), np.abs(test[:, 0] - med)


# ---------------------------------------------------------------- random (sanity check)
def random_score(fit, cal, test, cfg, seed):
    rng = np.random.default_rng(seed)
    return rng.random(cal.shape[0]), rng.random(test.shape[0])


# ---------------------------------------------------------------- Isolation Forest on windows
def iforest(fit, cal, test, cfg, seed):
    from sklearn.ensemble import IsolationForest
    from numpy.lib.stride_tricks import sliding_window_view
    w = cfg["window"]

    def feats(x):
        v = x[:, 0]
        W = sliding_window_view(v, w)
        return np.hstack([W, np.diff(W, axis=1)])

    model = IsolationForest(n_estimators=cfg["n_estimators"], random_state=seed, n_jobs=1)
    model.fit(feats(fit))
    out = []
    for seg in (cal, test):
        s = -model.score_samples(feats(seg))
        full = np.empty(seg.shape[0])
        full[w - 1:] = s
        full[:w - 1] = s[0]
        out.append(full)
    return out[0], out[1]


# ---------------------------------------------------------------- ridge autoregressive forecaster
def _ar_design(seg, L):
    W = _windows(seg[:, 0], L)
    cmds = seg[L:, 1:]
    return np.hstack([W, cmds]), seg[L:, 0]


def ridge_ar(fit, cal, test, cfg, seed):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    L = cfg["lags"]
    X, y = _ar_design(fit, L)
    model = make_pipeline(StandardScaler(), Ridge(alpha=cfg["alpha"]))
    model.fit(X, y)
    out = []
    for seg in (cal, test):
        Xs, ys = _ar_design(seg, L)
        r = np.abs(ys - model.predict(Xs))
        out.append(_pad_front(ewma(r, cfg.get("ewma_span")), L, seg.shape[0]))
    return out[0], out[1]


# ---------------------------------------------------------------- LSTM forecaster (Telemanom-style)
def lstm(fit, cal, test, cfg, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cfg.get("threads", 2))
    L = cfg["window"]

    def make(seg):
        from numpy.lib.stride_tricks import sliding_window_view
        W = sliding_window_view(seg[:-1], L, axis=0).transpose(0, 2, 1)  # (n, L, d)
        return np.ascontiguousarray(W, dtype=np.float32), seg[L:, 0].astype(np.float32)

    class Net(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.rnn = nn.LSTM(d, cfg["hidden"], num_layers=cfg["layers"], batch_first=True,
                               dropout=cfg["dropout"] if cfg["layers"] > 1 else 0.0)
            self.head = nn.Linear(cfg["hidden"], 1)

        def forward(self, x):
            h, _ = self.rnn(x)
            return self.head(h[:, -1]).squeeze(-1)

    X, y = make(fit)
    n_val = max(1, int(0.2 * len(X)))
    Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]  # chronological validation
    net = Net(X.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    lossf = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    for ep in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = lossf(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(Xva_t), yva_t).item()
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    net.eval()
    out = []
    for seg in (cal, test):
        Xs, ys = make(seg)
        with torch.no_grad():
            pred = np.concatenate([net(torch.from_numpy(Xs[i:i + 2048])).numpy() for i in range(0, len(Xs), 2048)])
        r = np.abs(ys - pred)
        out.append(_pad_front(ewma(r, cfg.get("ewma_span")), L, seg.shape[0]))
    return out[0], out[1]


DETECTORS = {"random": random_score, "value_dev": value_dev, "iforest": iforest,
             "ridge_ar": ridge_ar, "lstm": lstm,
             "lstm_full": lstm}  # same model at Hundman et al.'s size (2x80 units, 250-step window)
