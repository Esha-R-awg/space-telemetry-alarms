"""Download the NASA SMAP/MSL arrays into data/raw/ and verify them against data/raw/SHA256SUMS.txt.

Source: the GitHub mirror imperial-qore/TranAD (data/SMAP_MSL), pinned to one commit, which copies
the original Telemanom archive (Hundman et al., KDD 2018). labeled_anomalies.csv is already in the repo.
"""
import hashlib, os, sys, urllib.request

COMMIT = "7ffb98d0c18189cc3d9ab732b4cb0278200a0af0"
BASE = f"https://raw.githubusercontent.com/imperial-qore/TranAD/{COMMIT}/data/SMAP_MSL/"
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")

bad = 0
for line in open(os.path.join(RAW, "SHA256SUMS.txt")):
    digest, rel = line.split()
    dst = os.path.join(RAW, rel)
    if not (os.path.exists(dst) and hashlib.sha256(open(dst, "rb").read()).hexdigest() == digest):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        urllib.request.urlretrieve(BASE + rel, dst)
    if hashlib.sha256(open(dst, "rb").read()).hexdigest() != digest:
        print("checksum mismatch:", rel); bad += 1
print("done;", "all files verified" if not bad else f"{bad} files failed")
sys.exit(1 if bad else 0)
