# Methodology

**Working title:** *Budget-Calibrated Nonparametric Dynamic Thresholding for Spacecraft Telemetry Alarms Under a Label-Free False-Alarm Budget*

> Update (15 Dec): the proposed method is now budget-calibrated NDT (section 5a). The severity-gated rule is kept as a compared policy; it did not beat a static threshold. The paper draft (`paper/main.tex`) is the current version of this methodology.

## 1. Research question and hypotheses

**RQ1 (primary).** When every alarm policy is held to the same false-alarm budget *B* (alarm events per 10,000 telemetry steps), calibrated without anomaly labels, does a severity-gated k-of-n policy detect more labelled anomaly events than a single calibrated threshold?

**RQ2 (cost).** What does that policy cost in detection delay and in recall of short anomalies (shortest third of events)?

**RQ3 (budget validity).** Does a budget calibrated on nominal training data hold on the test period, within each mission and when the thresholds are carried to the other mission?

**RQ4 (generality).** Do the answers hold across four detectors of different kinds (no model, Isolation Forest, linear forecaster, LSTM forecaster)?

**Evidence that would support the contribution:** at the same requested budget, the severity-gated policy has higher event recall than the static threshold with a bootstrap 95% CI on the difference above zero, its realised false-alarm rate is no worse, and the gain appears for most detectors on both missions.
**Evidence that would challenge it:** no recall gain, or a gain bought by a realised false-alarm rate above the static policy's; a large increase in delay or a loss of short anomalies; realised false alarms far from the requested budget (then the "budget" framing itself fails).

## 2. Data

NASA SMAP and MSL Curiosity telemetry from Hundman et al. (2018). The label file has 82 rows, but channel P-2 appears twice with different label spans and only one array, so the first row is kept: 81 channels and 104 labelled events (SMAP 54 channels, 68 events, 435,826 test steps; MSL 27 channels, 36 events, 73,729 test steps). Each channel is a separate stream: column 0 is the telemetry value, other columns are one-hot command flags. Files come from the GitHub mirror in imperial-qore/TranAD; `data/raw/labeled_anomalies.csv` is byte-identical (ignoring line endings) to the official khundman/telemanom file, and `data/raw/SHA256SUMS.txt` fixes every array.

**Known data problems, reported, not fixed:** values were scaled with test-set extrema by the dataset authors (in 14 of 27 MSL channels the training values fall outside the test range); 2 MSL channels have more than half of their test steps labelled anomalous; some labels are disputed (Wu & Keogh 2021).

## 3. Splits and leakage controls

| Part | Source | Used for |
|---|---|---|
| Fit | first 70% of each channel's training series | fitting detectors (LSTM uses its last 20% for early stopping, chronologically) |
| Calibration | last 30% of each training series | label-free threshold calibration (pooled across channels of a mission); all alarms here are assumed false |
| Test | each channel's test series | evaluation only |

Controls: splits are chronological; no test values or labels are used to fit detectors, normalise scores or set budgets (Modes A, B); score normalisation is causal (rolling median and IQR over the previous 500 scores, `closed='left'`); the first 50 calibration scores (normalisation warm-up) are excluded from calibration; test-label use is confined to the explicitly labelled Mode C and the oracle, both reported as such; data checks (`results/tables/data_checks.csv`) confirm label bounds and lengths for all 82 channels.

## 4. Detectors (all CPU)

| Detector | What it scores | Why included |
|---|---|---|
| Random | Uniform noise | Sanity floor; exposes metric inflation |
| Value deviation | \|x_t − median of fit data\| | No-model baseline (Sarfraz 2024 style) |
| Isolation Forest | 16-step windows of value and first differences | Classical ML baseline |
| Ridge AR forecaster | 32 lags + current command flags → x_t; EWMA(5) of \|residual\| | Lightweight linear forecaster |
| LSTM forecaster | 2×32 LSTM, 50-step window, value + commands, ≤15 epochs with early stopping; EWMA(5) of \|residual\| | Telemanom-style deep baseline, scaled down from Hundman's 2×80 units and 250-step window so 3 seeds × 81 channels run on a 2-core CPU |

Seeded detectors (Random, Isolation Forest, LSTM) run with 3 seeds.

## 5. From scores to alarms

1. **Robust z-score:** z_t = (s_t − median) / max(IQR/1.349, 0.01) over the previous 500 scores (calibration scores precede test scores). The floor of 0.01 (in units of the [-1, 1]-scaled data) stops constant channels from giving unbounded z.
2. **Policies** applied to z_t:
   - *Static:* alarm if z_t > τ.
   - *k-of-n persistence:* alarm if at least k of the last n scores exceed τ_lo (default 3 of 5).
   - *Severity-gated (proposed):* alarm if z_t > τ_hi **or** the 3-of-5 rule holds at τ_lo.
   - *NDT with pruning:* Hundman's nonparametric dynamic threshold (z ∈ [2.5, 10], window 2100, batches of 70, p = 0.13) on smoothed raw scores; label- and budget-free, reported as the established reference.
3. **Alarm events:** alarm points closer than 20 steps are merged into one event, and an event longer than 100 steps counts as one alarm per 100 steps (the operator is re-notified). Without this rule an always-on alarm counted as one event per channel; a first run let a label-tuned *random* detector reach event F0.5 ≈ 0.9 that way.
4. **Label-free budget calibration:** on the mission's pooled calibration streams, thresholds are scanned downward from the top of a grid (fixed ladder plus upper quantiles of the pooled scores) and the last τ before the alarm rate first exceeds B is kept. A downward scan is used because the alarm count is not monotone in τ. For the proposed policy the budget is split: τ_hi is calibrated alone to B/2, then τ_lo (≤ τ_hi) is the smallest value that keeps the combined rate ≤ B. Budgets B ∈ {2, 5, 10, 20, 50}; B = 10 is primary.

### 5a. Budget-calibrated NDT (proposed)

Hundman et al.'s NDT (batches of 70 steps, window 2100, z from z_min to 10, pruning with minimum percent decrease p) is run on smoothed raw errors. Its strictness is set by one ordered ladder from strict to loose: p from 0.95 down to 0 at z_min = 2.5, then z_min ∈ {2.0, 1.5, 1.0} with p = 0. On each channel's calibration stream (first 50 steps as history), NDT is evaluated at every setting; scanning from the strict end, the last setting before the pooled calibration alarm rate first exceeds B is kept and applied unchanged to the test streams. No labels are used.

### 5b. Matched-rate comparison

Each policy is calibrated at B ∈ {2, 5, 10, 20, 50}. Because realised test rates differ from requested ones, policies are compared at matched realised false-alarm rates (2 and 5 per 10k) by interpolating recall linearly in log rate along each policy's monotone operating curve, with 1,000 channel-bootstrap resamples shared by all policies (`scripts/06_operating_points.py`). This is an evaluation device, not a way to pick deployed thresholds.

## 6. Operating modes

- **A, in-mission, label-free (primary):** thresholds from the same mission's calibration data.
- **B, cross-mission, label-free:** thresholds from the other mission's calibration data, applied unchanged.
- **C, cross-mission, label-tuned:** policy and thresholds chosen to maximise event F0.5 on the *other* mission's test labels, then applied unchanged (no target labels).
- **Oracle:** tuned on the target's own labels; an upper bound only.

## 7. Metrics (event level; no point adjustment)

- Event recall: share of labelled events with ≥1 alarm point inside [start, end].
- Event precision: share of alarm events that overlap a labelled event.
- **False alarms per 10k steps:** alarm events overlapping no label ÷ test steps × 10⁴ (the budgeted quantity).
- F1 and F0.5 from event precision and recall.
- Detection delay: steps from event start to first alarm inside it (median over detected events).
- Short-event recall: recall over events no longer than the 33rd percentile of event length (101 steps).
- Point-adjusted F1 is computed only for the random-score sanity check.
- Compute: seconds per channel and process peak memory.

Aggregation is micro (pooled counts) per mission. Uncertainty: 2,000 bootstrap resamples of channels within a mission, giving 95% intervals for levels and for paired differences (policy − static) at B = 10.

## 8. Ablations and robustness checks

- k-of-n variants (2-of-3, 3-of-5, 5-of-10), with and without the severity gate.
- Budget share for τ_hi: 25%, 50%, 75%.
- Static (fixed) normalisation instead of rolling.
- All budgets 2–50 per 10k (operating curve).
- Seeds 0–2 for seeded detectors.

## 9. How to explain it to faculty (one paragraph)

Satellites send thousands of sensor readings, and operators can only afford a few alarms a day. Instead of asking "which detector has the best F1 when tuned on the answers?", I fix an alarm budget, say 10 false alarms per 10,000 readings, and set every method's thresholds using only normal training data so that it spends that budget. Then I ask which alarm rule catches the most real anomalies within it. The rule I test raises an alarm immediately for very extreme readings but waits for 3 out of 5 unusual readings for moderate ones. I measure how many anomalies it catches, how late, whether it misses short ones, whether the budget is actually respected on new data, and whether thresholds set on one spacecraft work on the other.
