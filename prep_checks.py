#!/usr/bin/env python3
"""The PULSTAR model's checks against NC State's measurements, as one farm campaign ("core": the name sorts first,
so these run before anything else). Run:  python prep_checks.py

Each job is the Standard Core in one state. What each one is for (measurements from S2/S4, see the data check):

  ref          all blades out, 21 C, very precise, with kinetics + power maps
                 -> excess reactivity; beta-effective (measured 0.0073) and neutron generation time (measured
                    26.8 us, Standard Core, 1973); peak-to-average power (measured 2.80, Standard Core); bundle map
  all_in       all four blades in -> how far below critical the core is held (the shutdown margin)
  one_in_*     one blade in, the rest out -> each blade's total worth
  s1_*         Safety #1 at seven heights -> its S-shaped worth curve (the simulator needs this shape)
  fuel_418K    fuel at 145 C, water cold -> Doppler coefficient (measured -2.88 pcm/C)
  fuel_600K    fuel at 327 C -> the Doppler curve (it is not a straight line: it goes as sqrt(T))
  water_314K   water at 41 C (fuel cold) -> moderator temperature coefficient (measured -4.12 pcm/C; the SAR's
  water_330K   water at 57 C                 historical number is about -7.0 pcm/C, so the sources disagree)
  full_power   fuel 418.2 K, water 313.7 K (the thesis' 1 MW state) -> the power defect (budget 330 pcm at 1 MW)
  sens_*       the biggest assumptions, changed one at a time: how much would each move the answers?
  bank_*       all four blades together at six heights -> the critical height, and the power shape there
  water_*K (28-30) three more water temperatures -> the moderator effect as a curve, 21 to 71 C
"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pulstar_model as P

from paths import CAMPAIGNS
OUT = os.path.join(CAMPAIGNS, "core")
STD = dict(particles=100000, batches=400, inactive=100)      # ~30 M active neutrons: k to about +/-18 pcm
HIGH = dict(particles=200000, batches=600, inactive=100)     # ~100 M: about +/-10 pcm (for small differences)

jobs = [("ref", dict(kinetics=True, power_map=True, **HIGH)),
        ("all_in", dict(blades=P.all_in(), **STD))]
for b in P.BLADES:
    jobs.append((f"one_in_{b}", dict(blades={b: 0.0}, **STD)))
for h in (7.6, 15.2, 22.9, 30.5, 38.1, 45.7, 53.3):
    jobs.append((f"s1_{h:04.1f}cm", dict(blades={"safety1": h}, **STD)))
jobs += [("fuel_418K", dict(fuel_K=418.2, **HIGH)), ("fuel_600K", dict(fuel_K=600.0, **HIGH)),
         ("water_314K", dict(water_K=314.15, **HIGH)), ("water_330K", dict(water_K=330.15, **HIGH)),
         ("full_power", dict(fuel_K=418.2, water_K=313.7, power_map=True, **HIGH)),
         ("sens_uo2_10.6", dict(uo2_density=10.6, **STD)),
         ("sens_ref_std", dict(**STD))]                     # the reference again at standard precision, other seed

if os.path.isdir(os.path.join(OUT, "jobs")):
    shutil.rmtree(os.path.join(OUT, "jobs"))
meta = {}
for n, (name, kw) in enumerate(jobs, 1):
    d = os.path.join(OUT, "jobs", f"core__{n:02d}__{name}")
    P.build(seed=500 + n, **kw).export_to_xml(d)
    meta[os.path.basename(d)] = {k: (v if not isinstance(v, dict) else v) for k, v in kw.items()}
# the thin-absorber sensitivity: the SAR's 0.18 in (0.457 cm) instead of the thesis' 0.4752 cm, Safety #1 in
keep = P.ABS_T
P.ABS_T = 0.457
n = len(jobs) + 1
d = os.path.join(OUT, "jobs", f"core__{n:02d}__sens_thin_absorber_s1_in")
P.build(blades={"safety1": 0.0}, seed=500 + n, **STD).export_to_xml(d)
meta[os.path.basename(d)] = {"blades": {"safety1": 0.0}, "absorber_cm": 0.457, **STD}
P.ABS_T = keep
# all four blades together ("banked") at six heights: where between them is the core exactly critical? and the
# power shape there, which is the state NC State measured its peak-to-average (2.80) in. (Added after the first
# results; numbered after the jobs already sent so their names stay the same.)
for h in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0):
    n += 1
    d = os.path.join(OUT, "jobs", f"core__{n:02d}__bank_{h:04.1f}cm")
    kw = dict(blades=P.bank(h), power_map=True, **STD)
    P.build(seed=500 + n, **kw).export_to_xml(d)
    meta[os.path.basename(d)] = kw
# the water effect is small next to the noise over 20 C (water_314K came out -0.9 +/- 0.7 pcm/C): three more water
# temperatures at high precision give a curve from 21 to 71 C instead of two shaky points. (Added 12-17.)
for T in (304.15, 324.15, 344.15):
    n += 1
    d = os.path.join(OUT, "jobs", f"core__{n:02d}__water_{int(T)}K")
    kw = dict(water_K=T, **HIGH)
    P.build(seed=500 + n, **kw).export_to_xml(d)
    meta[os.path.basename(d)] = kw
json.dump({"model": "pulstar_model.py, 1972 Standard Core", "urgent": True, "assumptions": P.assumptions(),
           "cases": meta}, open(os.path.join(OUT, "campaign.json"), "w"), indent=1, default=str)
print(f"{len(meta)} jobs in {OUT}/jobs")
