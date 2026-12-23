#!/usr/bin/env python3
"""Calculated / experimental k for the 393 ICSBEP critical benchmarks run with OpenMC 0.16 + ENDF/B-VIII.0.
Models: github.com/mit-crpg/benchmarks (MIT licence), natural carbon split into C-12/C-13 where needed.
Writes icsbep_ce.csv, icsbep_ce.png and a per-category summary (summary.md).  Run: python icsbep_ce.py"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import CAMPAIGNS
C = os.path.join(CAMPAIGNS, "icsbep")
camp = json.load(open(os.path.join(C, "campaign.json")))
rows = []
for f in sorted(glob.glob(os.path.join(C, "results", "*.json"))):
    r = json.load(open(f)); m = camp["cases"][r["job"]]
    if m.get("expected_k") is None:
        continue
    fuel, form, spec = m["benchmark"].split("-")[:3]
    dk = (r["k"] - m["expected_k"]) * 1e5
    sd = np.hypot(r["k_sd"], m["expected_sd"]) * 1e5
    rows.append(dict(benchmark=m["benchmark"], case=m["case"], fuel=fuel.upper(), form=form, spectrum=spec,
                     k_calc=r["k"], k_calc_sd=r["k_sd"], k_exp=m["expected_k"], k_exp_sd=m["expected_sd"],
                     c_minus_e_pcm=dk, sd_pcm=sd, carbon_split=bool(m.get("changed"))))
with open(os.path.join(HERE, "icsbep_ce.csv"), "w") as f:
    keys = list(rows[0])
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")

# group: fuel + spectrum (e.g. LEU thermal), the usual way validation is reported
SPEC = {"therm": "thermal", "fast": "fast", "inter": "intermediate", "mixed": "mixed"}
groups = {}
for r in rows:
    groups.setdefault(f"{r['fuel']} {SPEC.get(r['spectrum'], r['spectrum'])}", []).append(r)
order = sorted(groups, key=lambda g: (-len(groups[g]), g))
summ = ["| Category | Cases | Mean C−E (pcm) | RMS C−E (pcm) | Within 2σ |", "|---|---|---|---|---|"]
for g in order:
    d = np.array([r["c_minus_e_pcm"] for r in groups[g]]); s = np.array([r["sd_pcm"] for r in groups[g]])
    summ.append(f"| {g} | {len(d)} | {d.mean():+.0f} | {np.sqrt((d**2).mean()):.0f} | {np.mean(np.abs(d) <= 2 * s) * 100:.0f} % |")
d = np.array([r["c_minus_e_pcm"] for r in rows]); s = np.array([r["sd_pcm"] for r in rows])
summ.append(f"| **All** | **{len(d)}** | **{d.mean():+.0f}** | **{np.sqrt((d**2).mean()):.0f}** | **{np.mean(np.abs(d) <= 2 * s) * 100:.0f} %** |")
open(os.path.join(HERE, "summary.md"), "w").write("\n".join(summ) + "\n")
print("\n".join(summ))

# figure: one strip per category, each case with its 1-sigma bar
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.4))
ink, blue, mute = "#111418", "#2457d6", "#6b7280"
for i, g in enumerate(order):
    d = np.array([r["c_minus_e_pcm"] for r in groups[g]]); s = np.array([r["sd_pcm"] for r in groups[g]])
    y = i + np.linspace(-0.28, 0.28, len(d)) if len(d) > 1 else np.array([float(i)])
    ax.errorbar(np.clip(d, -1500, 1500), y, xerr=s, fmt="o", ms=2.2, lw=0.5, color=blue, ecolor="#9db4ec", alpha=0.85)
    ax.plot([d.mean()] * 2, [i - 0.38, i + 0.38], color=ink, lw=1.4)
ax.axvline(0, color=mute, lw=0.8)
ax.set_yticks(range(len(order)), [f"{g} ({len(groups[g])})" for g in order])
ax.invert_yaxis()
ax.set_xlim(-1500, 1500)
ax.set_xlabel("C − E (pcm): calculated minus benchmark k, 1σ bars; black line: category mean")
ax.set_title(f"OpenMC 0.16 / ENDF/B-VIII.0 on {len(rows)} ICSBEP benchmark cases", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "icsbep_ce.png"), dpi=180)
print(len(rows), "cases; clipped beyond ±1500:", int(np.sum(np.abs(d) > 1500)))
