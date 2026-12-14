# Topic selection for IEEE SPACE 2027 (Singapore, 5–7 July 2027; full paper due 31 Jan 2027, 3–6 pages)

## Scores (0–10; weights in brackets)

| Criterion | 1. Spacecraft anomaly alarms | 2. Pilot physiology | 3. Engine RUL abstention |
|---|---|---|---|
| Fit with CFP tracks and topics (25%) | 9.5: Track 03 Space Systems, AI/ML for SPACE special session, Topics O, Q, G | 7: Track 01 Aerospace; human factors is not a listed topic, so it would go under S or U | 8: Track 01, Topic O |
| Strength of possible contribution (25%) | 6.5 once the 2026 literature is counted (see survey) | 7 | 5: C-MAPSS is saturated, and selective/availability-aware RUL already appeared in 2026 |
| Data access now (20%) | 10: public, 166 MB, mirrored on GitHub; downloaded and checksummed in this folder | 3: PhysioNet data-use agreement must be signed by you; I cannot do this for you, and approval time is unknown | 10 |
| Can the experiments give convincing evidence on your laptop in 7 weeks? (20%) | 9: CPU only; full pipeline ran in this session | 5: 35 participants, noisy ECG/respiration, synchronisation work | 9 |
| Can you defend it to faculty/reviewers? (10%) | 9: forecasting residuals, thresholds, counting alarms | 7: needs ECG/HRV signal processing | 9 |
| **Weighted total** | **8.6** | **5.7** | **7.9** |

The scoring is my judgement, not a predicted acceptance probability.

## Decision: Topic 1, re-scoped

Topic 1 is the only one with public, ready data, a direct home in the Space Systems track and the AI/ML for SPACE session, and a CPU-sized method you can explain end to end. Topic 2 is the more original idea, but it is blocked on a data-use agreement only you can sign, and 35 participants is thin evidence. Topic 3 has the weakest novelty case.

The literature survey changed the scope of Topic 1. Cross-mission threshold transfer under an alert-workload budget was studied in 2026 on ESA-ADB (Heydari et al., IEEE Access), and label-free false-alarm-rate thresholds on SMAP/MSL were published in 2026 (Yue et al., SPIE). So the paper should not claim either idea as new. The refined question is about the **alarm-policy layer**: at a fixed, label-free false-alarm budget, does a severity-gated temporal-confirmation rule detect more anomalies than a single threshold, at what cost in delay and short-event recall, and does this hold across detectors and across the two missions?

## What could still lead to rejection

1. **Benchmark validity.** Wu & Keogh (2021) argue that NASA SMAP/MSL contains trivial and mislabelled examples and recommend abandoning it. Reviewers who know this may discount any SMAP/MSL-only result. Mitigation: say so up front, use event-level metrics and no point adjustment, include a random-score and a no-model baseline, and present ESA-ADB as the planned confirmation (data is on Zenodo, which this session could not reach).
2. **Incremental novelty.** Persistence (k-of-n) rules and threshold calibration are old ideas. The contribution must be framed as a controlled measurement under a fixed false-alarm budget, not as a new detector.
3. **Results that are null or mixed.** If the proposed policy does not beat a static threshold, the paper must report that honestly; see the results summary for what the completed runs actually show.
4. **Test-extrema scaling** of the released data (Hundman et al.'s repository) leaks test range information into every method; it must be listed as a limitation.
5. **Format.** 3–6 pages including references: the survey and ablations must be compressed hard.
