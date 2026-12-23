#!/usr/bin/env python3
"""Make the farm campaign "pulstarbrain": the training data for PULSTAR's fast brain (the neural network the web
simulator will ask instead of running OpenMC). Same recipe as a rehearsal on OpenMC's example PWR pin cell,
which reached 44 pcm against 38 pcm of OpenMC noise on 2,048 runs.

Six inputs, everything an operator (or a pulse) changes in the 1972 Standard Core:

  safety1, regulating,     0 - 61 cm withdrawn     each control blade on its own (0 = fully in, 61 = fully out)
  safety2, shim
  fuel_K                   294 - 700 K (21 - 427 C)   Doppler; 1 MW averages ~418 K, the rest covers transients
  water_K                  294 - 333 K (21 - 60 C)    moderator effect; the pool runs ~40 C at power

Sets (independent seeds 200000 + job number):
  train   2048 points of a scrambled Sobol sequence (fills the 6-D box evenly)
  test     256 plain random points, never trained on
  probe     78 points: six one-at-a-time sweeps (13 each) through the cold critical state (all blades at 40.8 cm,
                       from the checks) with 4x the neutrons, to check the brain's slopes against OpenMC directly
Each run: 40,000 neutrons x 300 batches (100 thrown away while the source settles) -> k to about +/-38 pcm, plus
the power in every pin and bundle (for the simulator's heat map later). About 90 s on a 24-core CPU.

Run:  python prep_brain.py
"""
import json, os, shutil, sys
import numpy as np
from scipy.stats import qmc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulstar_model as P

from paths import CAMPAIGNS
OUT = os.path.join(CAMPAIGNS, "pulstarbrain")
NAMES = ["safety1", "regulating", "safety2", "shim", "fuel_K", "water_K"]
LO = np.array([0.0, 0.0, 0.0, 0.0, 294.15, 294.15])
HI = np.array([61.0, 61.0, 61.0, 61.0, 700.0, 333.15])
NOMINAL = np.array([40.8, 40.8, 40.8, 40.8, 294.15, 294.15])     # cold, clean, just critical (checks, 12-17)
RUN = dict(particles=40000, batches=300, inactive=100)


def main():
    train = qmc.scale(qmc.Sobol(d=6, scramble=True, seed=1972).random(2048), LO, HI)
    test = qmc.scale(np.random.default_rng(1217).random((256, 6)), LO, HI)
    probes = []
    for i, n in enumerate(NAMES):
        for v in np.linspace(LO[i], HI[i], 13):
            p = NOMINAL.copy(); p[i] = v; probes.append((n, p))
    plan = ([("train", x, 1) for x in train[:512]] + [("test", x, 1) for x in test[:128]] +
            [("probe-" + n, x, 4) for n, x in probes] +
            [("train", x, 1) for x in train[512:]] + [("test", x, 1) for x in test[128:]])
    jobs = os.path.join(OUT, "jobs")
    if os.path.isdir(jobs):
        shutil.rmtree(jobs)
    os.makedirs(jobs)
    meta = {}
    for n, (kind, x, mult) in enumerate(plan, 1):
        name = f"pulstarbrain__{n:04d}__{kind}"
        kw = dict(RUN, particles=RUN["particles"] * mult)
        P.build(blades=dict(zip(NAMES[:4], map(float, x[:4]))), fuel_K=float(x[4]), water_K=float(x[5]),
                seed=200000 + n, power_map=True, **kw).export_to_xml(os.path.join(jobs, name))
        meta[name] = {"set": kind.split("-")[0], "probe": kind[6:] if kind.startswith("probe") else None,
                      **{k: round(float(v), 6) for k, v in zip(NAMES, x)}, "particles": kw["particles"]}
    json.dump({"model": "PULSTAR 1972 Standard Core (pulstar/pulstar_model.py), 4 blades + fuel/water temperature",
               "inputs": {k: [float(a), float(b)] for k, a, b in zip(NAMES, LO, HI)},
               "nominal": dict(zip(NAMES, map(float, NOMINAL))), "run": RUN,
               "assumptions": P.assumptions(), "cases": meta},
              open(os.path.join(OUT, "campaign.json"), "w"), indent=1)
    print(f"{len(meta)} jobs in {jobs}")


if __name__ == "__main__":
    main()
