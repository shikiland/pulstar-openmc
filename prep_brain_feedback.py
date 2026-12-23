#!/usr/bin/env python3
"""Top-up for the PULSTAR brain (12-21): 160 more training runs aimed at the temperature effects.
Why: the final brain (2,382 runs) gets every blade within 1% and the fuel effect exactly (-2.70 pcm/K), but its
water slope is -4.25 vs OpenMC's -3.27 pcm/K: the water effect is the weakest input, so the noise in 2,048 runs
spread over the whole blade range hides it. These runs sit where the reactor actually operates (blades 30-61 cm,
near critical), sweep both temperatures, and use 2x the neutrons. Same campaign and numbering continues (2383+),
so the next training includes them."""
import json, os, sys
import numpy as np
from scipy.stats import qmc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulstar_model as P
import prep_brain as B

lo = np.array([30.0, 30.0, 30.0, 30.0, B.LO[4], B.LO[5]])
X = qmc.scale(qmc.Sobol(d=6, scramble=True, seed=1221).random(160), lo, B.HI)
camp = json.load(open(os.path.join(B.OUT, "campaign.json")))
for i, x in enumerate(X):
    n = 2383 + i
    name = f"pulstarbrain__{n:04d}__train"
    kw = dict(B.RUN, particles=B.RUN["particles"] * 2)
    P.build(blades=dict(zip(B.NAMES[:4], map(float, x[:4]))), fuel_K=float(x[4]), water_K=float(x[5]),
            seed=200000 + n, power_map=True, **kw).export_to_xml(os.path.join(B.OUT, "jobs", name))
    camp["cases"][name] = {"set": "train", "probe": None, **{k: round(float(v), 6) for k, v in zip(B.NAMES, x)},
                           "particles": kw["particles"], "topup": "feedback-1221"}
json.dump(camp, open(os.path.join(B.OUT, "campaign.json"), "w"), indent=1)
print(len(camp["cases"]), "cases")
