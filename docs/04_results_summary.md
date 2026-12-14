# Results summary (completed runs, 14 Dec 2026)

All numbers come from `results/tables/`. Unless stated, they are at the primary budget B = 10 false-alarm events per 10k steps, Mode A (in-mission, label-free), averaged over 3 seeds for Isolation Forest, LSTM and Random. SMAP: 54 channels, 68 events; MSL: 27 channels, 36 events.

## Headline: the answer to RQ1 is "no, not on this benchmark"

At the same label-free budget, the severity-gated 3-of-5 policy does **not** reliably detect more anomalies than a single calibrated threshold, and it behaves almost exactly like plain 3-of-5 persistence.

| Detector | Mission | Static: recall / FA per 10k | Severity-gated: recall / FA per 10k | 3-of-5: recall / FA per 10k |
|---|---|---|---|---|
| LSTM | SMAP | 0.578 / 3.07 | 0.603 / 3.23 | 0.603 / 3.21 |
| LSTM | MSL | 0.509 / 4.21 | 0.509 / 5.15 | 0.509 / 4.30 |
| Ridge AR | SMAP | 0.397 / 0.71 | 0.456 / 1.42 | 0.382 / 1.29 |
| Ridge AR | MSL | 0.583 / 8.00 | 0.639 / 9.63 | 0.639 / 9.77 |
| Isolation Forest | SMAP | 0.309 / 4.15 | 0.314 / 4.29 | 0.314 / 4.44 |
| Isolation Forest | MSL | 0.343 / 5.15 | 0.333 / 4.97 | 0.333 / 5.02 |
| Value deviation | SMAP | 0.000 / 0.00 | 0.000 / 0.00 | 0.000 / 0.00 |
| Value deviation | MSL | 0.417 / 5.43 | 0.444 / 6.10 | 0.444 / 3.12 |

`main_inmission.csv`

Channel-bootstrap 95% intervals on the difference (severity − static, seed 0, `bootstrap_primary.csv`): the only recall gain whose interval excludes zero is Ridge AR on SMAP (+0.059, CI 0.014 to 0.123), and it came with more false alarms (+0.71 per 10k, CI −0.37 to 2.40) and lower F0.5 (−0.079). For the LSTM on MSL, F0.5 fell significantly in seeds 0 and 2 (−0.046, CI −0.116 to −0.005; −0.066, CI −0.141 to −0.016). Where recall rises, it is because the policy spends more of the budget, not because it uses it better.

**Cost (RQ2):** none to speak of. Median detection delay for the LSTM was 25.7 vs 26.5 steps on SMAP and 12.0 vs 13.2 on MSL (severity vs static); short-event recall (events ≤ 101 steps) was 0.808 vs 0.795 on SMAP and 0.622 vs 0.600 on MSL. Longer confirmation (5-of-10) raised recall slightly (SMAP 0.441 vs 0.401 for 3-of-5, averaged over the four real detectors) at a longer delay (33.4 vs 29.8 steps); the budget share for the immediate-alarm threshold (25/50/75%) made almost no difference (`ablations.csv`).

## What the runs do support

1. **Label-free calibration on nominal training data keeps the false-alarm budget on test data, and is conservative.** Across 4 detectors × 3 policies × 5 budgets × 2 missions, the realised test rate exceeded the requested budget in 2 of 120 configurations (value deviation on MSL at B = 2: 2.98 and 4.07 per 10k). The median ratio of realised to requested was 0.40 on SMAP and 0.57 on MSL (`main_inmission.csv`; Fig. 1).
2. **Causal rolling normalisation is what makes the budget hold.** With fixed normalisation from the calibration split instead, the same calibration gave realised false-alarm rates of 12.3–13.3 per 10k on SMAP and 22.1–22.6 on MSL at a requested 10 (`ablations.csv`, rows `staticnorm_*`).
3. **The calibration fails for some score types, visibly.** Bounded random scores overshoot (17.6–22.2 per 10k at a requested 10) because their pooled tail has ties at the maximum; raw value deviation on SMAP cannot meet budgets of 10 or less at all (recall 0) because nominal mode switches in the calibration data use up the budget.
4. **The classic NDT stage remains strong.** Hundman-style NDT with pruning on the LSTM residuals reached recall 0.750 at 2.30 false alarms per 10k on SMAP, above every budgeted LSTM policy at a similar rate (0.603 at 3.23), while on MSL it sat on the same curve (0.454 at 3.26 vs 0.509 at 4.2–5.2) (`ndt.csv`; Fig. 2). NDT has no budget control, so it cannot be set to a requested rate.
5. **Thresholds do not transfer between missions without recalibration (RQ3).** Reusing SMAP-calibrated thresholds on MSL made them too strict (Ridge AR recall 0.583 → 0.333, value deviation 0.417 → 0.083, LSTM static 0.509 → 0.417); reusing MSL thresholds on SMAP doubled the LSTM's realised false alarms (3.07 → 6.84) and pushed value deviation past the budget (15.8–16.2 per 10k). Choosing the policy on the other mission's labels (Mode C) picked strict, precision-first settings: LSTM recall on the target fell to 0.25 (MSL) and 0.40 (SMAP) (`crossmission.csv`; Fig. 3). This agrees with the direction reported on ESA-ADB by Heydari et al. (2026), now on a second benchmark.
6. **Point adjustment inflates scores here too.** A random detector at the B = 10 static threshold scored point-adjusted F1 0.813 on SMAP against event F1 0.207 (`sanity_pointadjust.csv`).
7. **Detectors:** at B = 10 the LSTM gave the best SMAP recall and Ridge AR the best MSL recall; Isolation Forest was weakest of the trained detectors. Compute on a 2-core cloud CPU: 2.7 s per channel to fit and score the LSTM, 0.24 s for Isolation Forest, 0.03 s for Ridge AR; peak process memory about 1.1 GB for the LSTM (`timing_raw.csv`).

## What remains open

- **ESA-ADB confirmation.** Everything above is on SMAP/MSL, which Wu & Keogh (2021) argue is flawed. ESA-ADB is on Zenodo, which this session could not reach; download it on your laptop and rerun with a loader for its format.
- **Novelty check.** Heydari et al. (2026) and Yue et al. (2026) were read from abstracts only. Read both in full (Amrita library access) before claiming anything about persistence rules or cross-mission calibration.
- **NDT at a matched budget.** NDT's pruning parameter p could be calibrated to a budget the same way; that comparison was not run and is the natural next experiment, given finding 4.
- **Model size.** The LSTM is smaller than Hundman's (2×32, 50-step window vs 2×80, 250 steps) to fit the CPU budget; a full-size run on your laptop would show whether that changes the picture.
- **Single seeds** for Ridge AR and value deviation (deterministic), and three for the others; channel-level bootstrap is the only uncertainty estimate.
- **Test-extrema scaling** of the released data and the P-2 duplicate are inherited from the dataset.

## How I would frame the paper now

The planned claim ("severity-gated confirmation beats a static threshold") is not supported, and the paper should not make it. A defensible submission is an evaluation paper: *Label-free false-alarm budgets for spacecraft telemetry alarms: what holds and what does not.* Its supported contributions are findings 1–6 above: a budget calibrated on nominal data holds on test data when scores are normalised causally; alarm-policy refinements add little within a budget; the old NDT stage is still a strong reference; and calibrated thresholds must be redone per mission. Add the ESA-ADB rerun before submission to answer the benchmark-validity objection.
