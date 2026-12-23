#!/usr/bin/env python3
"""Pack a campaign's finished runs into dataset.npz for train.py: inputs, k and its statistical uncertainty, and which
set each run belongs to (train / test / probe). Only runs listed in campaign.json are used.
Run:  python training/make_dataset.py out.npz [campaign]     (campaign: pulstarbrain by default)"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import CAMPAIGNS

C = os.path.join(CAMPAIGNS, sys.argv[2] if len(sys.argv) > 2 else "pulstarbrain")
out = sys.argv[1] if len(sys.argv) > 1 else "dataset.npz"
camp = json.load(open(os.path.join(C, "campaign.json")))
names = list(camp["inputs"])
rows = []
for f in sorted(glob.glob(os.path.join(C, "results", "*.json"))):
    r = json.load(open(f)); m = camp["cases"].get(r["job"])
    if m:
        rows.append(([m[n] for n in names], r["k"], r["k_sd"], m["set"], m["probe"] or ""))
X = np.array([r[0] for r in rows]); k = np.array([r[1] for r in rows]); sd = np.array([r[2] for r in rows])
np.savez(out, X=X, k=k, k_sd=sd, set=np.array([r[3] for r in rows]), probe=np.array([r[4] for r in rows]),
         names=np.array(names), lo=np.array([camp["inputs"][n][0] for n in names]),
         hi=np.array([camp["inputs"][n][1] for n in names]))
print(f"{len(rows)} runs -> {out}")
