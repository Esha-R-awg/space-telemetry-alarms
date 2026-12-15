# Results summary (updated 15 Dec 2026)

All numbers come from `results/tables/`. SMAP: 54 channels, 68 events; MSL: 27 channels, 36 events. Isolation Forest and LSTM average 3 seeds. "FA" = false-alarm events per 10,000 test steps.

## Main result: budget-calibrated NDT (the paper's method)

Hundman et al.'s NDT, with its strictness (pruning p, then z_min) chosen on nominal calibration data so that it meets a requested false-alarm budget, without labels (`src/fabad/ndt_budget.py`).

Recall at matched realised false-alarm rates (`matched_fa_recall.csv`; difference = NDT-B minus static, channel-bootstrap 95% CI):

| Mission | Detector | Static @2 | NDT-B @2 | Difference @2 | Static @5 | NDT-B @5 | Difference @5 |
|---|---|---|---|---|---|---|---|
| SMAP | LSTM | 0.55 | 0.74 | +0.18 [+0.07, +0.30] | 0.64 | 0.82 | +0.18 [+0.09, +0.27] |
| SMAP | Ridge AR | 0.51 | 0.69 | +0.18 [+0.10, +0.28] | 0.61 | 0.81 | +0.20 [+0.11, +0.29] |
| SMAP | iForest | 0.22 | 0.37 | +0.15 [+0.02, +0.25] | 0.32 | 0.42 | +0.09 [+0.00, +0.19] |
| MSL | LSTM | 0.35 | 0.40 | +0.04 [−0.14, +0.16] | 0.55 | 0.54 | −0.01 [−0.16, +0.14] |
| MSL | Ridge AR | 0.36 | 0.34 | −0.01 | 0.49 | 0.50 | +0.02 [−0.11, +0.15] |
| MSL | iForest | 0.24 | 0.24 | +0.01 | 0.34 | 0.39 | +0.05 [−0.09, +0.22] |

- **Supported:** on SMAP, budget-calibrated NDT beats a calibrated static threshold at the same realised false-alarm rate for all three trained detectors. Its curve passes through the original NDT operating point (LSTM: 0.75 recall at 2.30 FA), so it keeps NDT's detection power and adds rate control.
- **Not supported:** any advantage on MSL (intervals include zero), or for raw value deviation on SMAP (−0.08, interval includes zero).
- **Cost:** longer median delay at FA = 2 on SMAP (LSTM 43.9 vs 27.3 steps; Ridge 43.8 vs 24.2). Short-event recall is not lower on SMAP (LSTM 0.83 vs 0.75) but is lower on MSL (LSTM 0.39 vs 0.43; Ridge 0.29 vs 0.47) (`matched_fa_delay.csv`).

## Budget adherence (all policies)

Realised test rate above the requested budget, over 4 detectors × 2 missions × 5 budgets: 1/40 for static, severity-gated and NDT-B, 0/40 for 3-of-5. Median realised/requested: 0.51 static, 0.23 NDT-B (more conservative). Fixed (non-causal) normalisation breaks this: 12.3–13.3 FA on SMAP and 22.1–22.6 on MSL at a requested 10.

## Cross-mission reuse at B = 10

NDT-B settings reused from the other mission stayed within budget in 8/8 transfers (max 5.6 FA); static thresholds exceeded it in 1/8 (16.2 FA, value deviation MSL → SMAP) and doubled the LSTM's false alarms MSL → SMAP (3.1 → 6.8). Reused NDT-B settings were sometimes less sensitive (LSTM on MSL: recall 0.28 with SMAP's settings vs 0.42 with MSL's own). Label-tuned transfer gave the lowest recall (LSTM 0.25 on MSL, 0.40 on SMAP).

## Earlier finding, still holds

The severity-gated 3-of-5 rule adds little within a budget: only one matched-rate gain has an interval above zero (LSTM on SMAP at FA = 5: +0.04, CI +0.004 to +0.099).

## Not done, and why

- **ESA-ADB confirmation:** its data host (zenodo.org) is blocked from both the cloud workspace and the app's sandbox on your laptop. See README, "ESA-ADB next step".
- **Full-size LSTM (2×80 units, 250-step window):** configured as `lstm_full` but not run: about 4 minutes per channel on the 2-core cloud CPU, so roughly 5 hours for 81 channels. Run it on your laptop: `python scripts\02_scores.py --detectors lstm_full`, then steps 03–07.
- **Heydari 2026 and Yue 2026 full texts:** IEEE Xplore and the SPIE library are not reachable from here; read via the Amrita library before submission.
