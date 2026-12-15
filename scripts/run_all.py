"""Run the whole pipeline in order. Extra arguments (e.g. --out) are passed to every step."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for step in ["01_check_data.py", "02_scores.py", "03_evaluate.py", "05_bootstrap.py", "06_operating_points.py", "04_figures.py", "07_paper_tables.py"]:
    print(f"=== {step}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, step), *sys.argv[1:]])
    if r.returncode:
        sys.exit(r.returncode)
