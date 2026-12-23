#!/usr/bin/env python3
"""Pack what the simulator's power map needs from the pulstarbrain runs:
inputs (6), each run's 625 pin powers (relative to the core average) and its 12-slice axial shape, plus where
each pin sits (x, y in cm), so a second small network can learn the power SHAPE the way the brain learned k.
Pin order = OpenMC's distribcell order of the fuel cell (same as the "pin power" tally), positions from the paths.
Run:  python sim/power_data.py   -> sim/power_data.npz, sim/pins.json"""
import glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pulstar_model as P

from paths import CAMPAIGNS
C = os.path.join(CAMPAIGNS, "pulstarbrain")
camp = json.load(open(os.path.join(C, "campaign.json")))
names = list(camp["inputs"])
X, R, A, kind = [], [], [], []
for f in sorted(glob.glob(os.path.join(C, "results", "*.json"))):
    r = json.load(open(f)); m = camp["cases"].get(r["job"]); pp = r.get("pin_power")
    if not m or not pp:
        continue
    X.append([m[n] for n in names]); R.append(pp["values"]); A.append(pp["axial_shape"]); kind.append(m["set"])
X, R, A = np.array(X), np.array(R), np.array(A)

# where each of the 625 pins is: path "...->c<bundle cell>->u..->c..->l<lat>(i,j)->u..->c.."
mats = P.make_materials(P.COLD_K, P.COLD_K)
geom, fuel_cell, bundle_cells = P.make_geometry(mats, P.all_out())
geom.determine_paths()
cells = {c.id: c for c in bundle_cells}
lats = {l.id: l for l in geom.get_all_lattices().values()}
pins = []
for path in fuel_cell.paths:
    cid = next(int(x[1:]) for x in path.split("->") if x.startswith("c") and int(x[1:]) in cells)
    lid, i, j = map(int, re.search(r"l(\d+)\((\d+),(\d+)\)", path).groups())
    lat, c = lats[lid], cells[cid]
    x = c.translation[0] + lat.lower_left[0] + (i + 0.5) * lat.pitch[0]
    y = c.translation[1] + lat.lower_left[1] + (j + 0.5) * lat.pitch[1]
    pins.append({"x": round(float(x), 4), "y": round(float(y), 4), "bundle": c.name.split()[-1]})
X_, Y_ = P.core_size()
geo = {"pins": pins, "core": [X_, Y_], "pellet_r": P.PELLET_R, "clad_r": P.CLAD_OR, "fuel_h": P.FUEL_H,
       "bundles": {c.name.split()[-1]: [float(c.translation[0]), float(c.translation[1])] for c in bundle_cells},
       "box_in": [P.BOX_IN_X, P.BOX_IN_Y] if hasattr(P, "BOX_IN_X") else None}
json.dump(geo, open(os.path.join(HERE, "pins.json"), "w"))
np.savez(os.path.join(HERE, "power_data.npz"), X=X, R=R, A=A, set=np.array(kind), names=np.array(names),
         lo=np.array([camp["inputs"][n][0] for n in names]), hi=np.array([camp["inputs"][n][1] for n in names]))
print(len(X), "runs;", len(pins), "pins; x", min(p["x"] for p in pins), max(p["x"] for p in pins),
      "y", min(p["y"] for p in pins), max(p["y"] for p in pins))
