# False-Alarm-Budgeted Alarm Policies for Spacecraft Telemetry (IEEE SPACE 2027 project)

Esha R, School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore.

Question: at a fixed, label-free budget of false-alarm events per 10,000 steps, does a severity-gated
k-of-n alarm policy catch more spacecraft anomalies than a single calibrated threshold, and at what
cost in delay and short-event recall? Data: NASA SMAP and MSL telemetry (Hundman et al., KDD 2018).

## Folder layout

| Path | Contents |
|---|---|
| `docs/01_topic_selection.md` | Comparison of the three shortlisted topics and the choice |
| `docs/02_literature_survey.md` | Survey, comparison table, gap analysis (DOIs verified) |
| `docs/03_methodology.md` | Paper-ready methodology |
| `docs/04_results_summary.md` | What the completed runs show, and what stays open |
| `src/fabad/` | Library: data loading, detectors, scoring, policies, calibration, metrics |
| `scripts/` | Pipeline steps 01–05 and `run_all.py` |
| `configs/default.json` | Every parameter used in the reported runs |
| `data/raw/` | `labeled_anomalies.csv`, `SHA256SUMS.txt`; arrays are fetched by `scripts/00_get_data.py` |
| `results/tables/`, `results/figures/` | Outputs of the reported run (`results/scores/` is regenerated, not tracked) |

## Setup (Windows, PowerShell, Python 3.10+)

```powershell
cd "D:\ieee space"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# CPU-only PyTorch is smaller: pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts\00_get_data.py      # downloads the SMAP/MSL arrays (166 MB) and checks their SHA-256
```

Keep the `.venv` inside this folder so packages install on the same drive as the project.

## Run everything

```powershell
python scripts\run_all.py            # all steps, writes results\
```

or step by step:

```powershell
python scripts\01_check_data.py      # integrity / leakage checks -> results\tables\data_checks.csv
python scripts\02_scores.py          # detector scores (LSTM is the slow step)
python scripts\03_evaluate.py        # calibration, policies, modes A/B/C, NDT, ablations
python scripts\05_bootstrap.py       # channel bootstrap CIs at the primary budget
python scripts\04_figures.py         # figures
```

`02_scores.py` skips detectors whose score files already exist; delete `results\scores\` to recompute.
Use `--detectors lstm` or `--channels P-1,M-1` for partial runs, `--out` for another results folder.

## Data provenance

Arrays were taken from the GitHub mirror `imperial-qore/TranAD` (commit 7ffb98d0c18189cc3d9ab732b4cb0278200a0af0,
`data/SMAP_MSL`), because the original S3 archive was not reachable. `labeled_anomalies.csv` matches the official
`khundman/telemanom` file; `data/raw/SHA256SUMS.txt` lists a checksum for every array.
