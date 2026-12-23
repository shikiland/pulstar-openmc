#!/usr/bin/env python3
"""Turn the farm's PULSTAR check runs into one comparison with NC State's measurements: results/checks.md + plots.
Run:  python analyze_checks.py   (works with partial results too)

Reactivity rho = (k - 1) / k, in pcm (1 pcm = 1e-5). Differences of rho are what a reactor operator calls
"worth" (a blade's worth = how much reactivity it takes away). Every number carries its statistical uncertainty
(OpenMC's own noise, propagated); measured values and their sources are from day-one-data-check.md.
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import CAMPAIGNS
R = os.path.join(CAMPAIGNS, "core", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
res = {}
for f in glob.glob(os.path.join(R, "*.json")):
    d = json.load(open(f))
    res[d["job"].split("__", 2)[2]] = d


def rho(name):
    """(value, sd) in pcm, or None"""
    d = res.get(name)
    if not d:
        return None
    k, s = d["k"], d["k_sd"]
    return (k - 1) / k * 1e5, s / k**2 * 1e5


def diff(a, b):
    if a is None or b is None:
        return None
    return a[0] - b[0], float(np.hypot(a[1], b[1]))


def fmt(x, unit="pcm", nd=0):
    return "(not run yet)" if x is None else f"{x[0]:+.{nd}f} ± {x[1]:.{nd}f} {unit}"


lines = ["# PULSTAR 1972 Standard Core in OpenMC: checks against NC State's measurements", "",
         f"OpenMC 0.16.0, ENDF/B-VIII.0. {len(res)} of 21 check runs finished. Model: `pulstar_model.py`.", ""]
ref = rho("ref")
lines += ["## Reactivity", "", "| Quantity | OpenMC | NC State (measured or published) |", "|---|---|---|"]
lines.append(f"| k, all blades out, 21 °C | {res['ref']['k']:.5f} ± {res['ref']['k_sd']:.5f} |"
             f" design calculation 1.0178 (S2, 1960s, not a measurement) |" if "ref" in res else "| k | (not run yet) | |")
lines.append(f"| Excess reactivity (all out) | {fmt(ref)} | limit ≤ 3970 pcm (S2); Core 8 measured ~2600 (later, "
             f"burned fuel + beryllium, not directly comparable) |")
lines.append(f"| All four blades in | {fmt(rho('all_in'))} | shutdown margin must be ≥ 400 pcm (S2) |")
worths = {}
for b in ("safety1", "safety2", "regulating", "shim"):
    w = diff(ref, rho(f"one_in_{b}"))
    worths[b] = w
    lines.append(f"| {b} blade worth (alone) | {fmt(w)} | |")
tw = diff(ref, rho("all_in"))
lines.append(f"| All four blades together | {fmt(tw)} | |")
rep = diff(rho("sens_ref_std"), ref)
lines.append(f"| Same reference, other seed, std precision | {fmt(rep)} difference | should be 0 within the ± |")

lines += ["", "## Temperature feedback", "", "| Quantity | OpenMC | Measured | Source |", "|---|---|---|---|"]
dop = diff(rho("fuel_418K"), ref)
if dop:
    dc = (dop[0] / (418.2 - 294.15), dop[1] / (418.2 - 294.15))
    lines.append(f"| Fuel (Doppler) coefficient, 21→145 °C | {fmt(dc, 'pcm/°C', 2)} | −2.88 pcm/°C (MCNP −2.95) | S4 |")
dop6 = diff(rho("fuel_600K"), ref)
if dop6:
    lines.append(f"| Fuel 21→327 °C, total | {fmt(dop6)} | (Doppler weakens as T rises: ~√T) | |")
for T, label in ((314.15, "21→41 °C"), (330.15, "21→57 °C")):
    m = diff(rho(f"water_{int(T)}K"), ref)
    if m:
        mc = (m[0] / (T - 294.15), m[1] / (T - 294.15))
        lines.append(f"| Moderator coefficient, {label} | {fmt(mc, 'pcm/°C', 2)} | −4.12 pcm/°C (S4); SAR "
                     f"historical ≈ −7.0 pcm/°C (S2): sources disagree | S4, S2 |")
wt = sorted((int(f[6:-1]), f) for f in res if f.startswith("water_") and f.endswith("K"))
if len(wt) >= 3:                       # fit rho(T) = a + b T + c T^2 through the reference and every water run
    T = np.array([294.15] + [t + 0.15 for t, _ in wt]); r = [ref] + [rho(f) for _, f in wt]
    y = np.array([x[0] for x in r]); w = 1 / np.array([x[1] for x in r])
    c2, c1, c0 = np.polyfit(T, y, 2, w=w)
    lines.append("| Moderator coefficient from a curve through all water runs | " +
                 ", ".join(f"{t - 273.15:.0f} °C: {2 * c2 * t + c1:+.2f}" for t in (294.15, 304.15, 314.15, 324.15, 344.15))
                 + " pcm/°C | −4.12 pcm/°C (S4) | the effect grows as the water warms |")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(T - 273.15, y - y[0], yerr=1 / w, fmt="o"); tt = np.linspace(T.min(), T.max(), 50)
    ax.plot(tt - 273.15, np.polyval([c2, c1, c0], tt) - y[0]); ax.grid(alpha=0.3)
    ax.set_xlabel("water temperature (°C), fuel cold"); ax.set_ylabel("reactivity change (pcm)")
    ax.set_title("Warmer water: reactivity"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "water_curve.png"), dpi=150)
fp = diff(rho("full_power"), ref)
lines.append(f"| Cold → 1 MW state (fuel 145 °C, water 40.5 °C) | {fmt(fp)} | budget: moderator 140 + power "
             f"defect 330 = 470 pcm (S2 Table 3-2) | S2 |")

lines += ["", "## Kinetics and power shape", "", "| Quantity | OpenMC | Measured | Source |", "|---|---|---|---|"]
kin = res.get("ref", {}).get("kinetics")
if kin:
    lines.append(f"| β-effective (delayed neutron fraction) | {kin['beta_eff']:.5f} ± {kin['beta_eff_sd']:.5f} |"
                 f" 0.0073 (SAR); MCNP 0.00745 ± 0.0005 | S2, S4 |")
    lines.append(f"| Neutron generation time | {kin['generation_time_s'] * 1e6:.2f} ± "
                 f"{kin['generation_time_sd'] * 1e6:.2f} µs | 26.8 µs measured 15 Mar 1973 (MCNP 30) | S2 |")
pp = res.get("ref", {}).get("pin_power")
if pp:
    lines.append(f"| Peak-to-average power (hottest of 625 pins) | {pp['peak_to_average']:.2f} | 2.80 (lucite wand, "
                 f"Standard Core) | S2 |")
bp = res.get("ref", {}).get("bundle_power")
if bp:
    top = max(bp.items(), key=lambda kv: kv[1][0])
    lines.append(f"| Hottest bundle / average | {top[1][0]:.2f} ± {top[1][1]:.2f} ({top[0]}) | (Core 8 map only, S4) | |")
    grid = np.array([[bp[f'{r}{c}'][0] for c in range(1, 6)] for r in "ABCDE"])
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(grid, cmap="viridis")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="w" if grid[i, j] < 1.2 else "k")
    ax.set_xticks(range(5), [str(c) for c in range(1, 6)]); ax.set_yticks(range(5), list("ABCDE"))
    ax.set_title("bundle power / average, all blades out")
    for x in (1.5, 3.5):
        ax.axvline(x, color="w", lw=3)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(os.path.join(OUT, "bundle_map.png"), dpi=150)
    lines.append(""); lines.append("![bundle map](bundle_map.png) (white lines: the blade channels)")

# Safety #1 S-curve
pts = [(0.0, rho("one_in_safety1")), (61.0, ref)]
for f in sorted(res):
    if f.startswith("s1_"):
        pts.append((float(f[3:-2]), rho(f)))
pts = sorted((h, r) for h, r in pts if r)
if len(pts) > 2 and worths["safety1"]:
    w = worths["safety1"][0]
    h = np.array([p[0] for p in pts]); frac = np.array([(p[1][0] - pts[0][1][0]) / w for p in pts])
    err = np.array([p[1][1] / w for p in pts])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(h, frac, yerr=err, fmt="o-")
    ax.set_xlabel("Safety #1 withdrawn (cm)"); ax.set_ylabel("fraction of its total worth released")
    ax.set_title(f"Safety #1 integral worth curve (total {w:.0f} pcm)")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(os.path.join(OUT, "s_curve.png"), dpi=150)
    lines += ["", "## Safety #1 worth curve", "",
              "| Withdrawn (cm) | Reactivity released |", "|---|---|"] + \
             [f"| {a:.1f} | {b * 100:.1f} % |" for a, b in zip(h, frac)] + ["", "![S-curve](s_curve.png)"]

# all four blades together ("banked"): where is the core exactly critical, and how peaked is the power there?
bank = sorted((float(f[5:-2]), f) for f in res if f.startswith("bank_"))
if bank:
    lines += ["", "## All four blades together: the critical height", "",
              "| Blades withdrawn (cm) | Reactivity | Hottest pin / average | Hottest spot / average (pin x 5 cm slice) |",
              "|---|---|---|---|"]
    hs, rs, p2, p3 = [], [], [], []
    for h, f in bank:
        r = rho(f); pp = res[f]["pin_power"]
        hs.append(h); rs.append(r[0]); p2.append(pp["peak_to_average"]); p3.append(pp["peak_to_average_3d"])
        lines.append(f"| {h:.1f} | {fmt(r)} | {pp['peak_to_average']:.2f} | {pp['peak_to_average_3d']:.2f} |")
    hs, rs = np.array(hs), np.array(rs)
    i = np.where((rs[:-1] < 0) & (rs[1:] >= 0))[0]
    if len(i) == 0 and rs[-1] < 0 and len(rs) > 1:       # just past the last point: extrapolate from the last two
        i = [len(rs) - 2]
    if len(i):
        i = i[0]; slope = (rs[i + 1] - rs[i]) / (hs[i + 1] - hs[i])
        hc = hs[i] - rs[i] / slope
        lines += ["", f"Exactly critical (cold, clean, all four blades level) at **{hc:.1f} cm withdrawn** "
                  f"(blades {slope:.0f} pcm per cm there). Peaking at that height: hottest pin "
                  f"{np.interp(hc, hs, p2, right=p2[-1]):.2f}, hottest spot {np.interp(hc, hs, p3, right=p3[-1]):.2f} "
                  "vs NC State's measured **2.80**. Our spot is a 5 cm slice of a pin, an average over its length, "
                  "so it reads a little lower than a point measurement."]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hs, rs, "o-"); ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("all four blades withdrawn (cm)"); ax.set_ylabel("reactivity (pcm)")
    ax.set_title("Banked blades: reactivity vs height"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "bank_curve.png"), dpi=150)
    lines += ["", "![bank curve](bank_curve.png)"]

lines += ["", "## How much the main assumptions matter", "", "| Change | Effect |", "|---|---|"]
lines.append(f"| UO2 density 10.4 → 10.6 g/cm³ | {fmt(diff(rho('sens_uo2_10.6'), rho('sens_ref_std')))} on k |")
thin = diff(ref, rho("sens_thin_absorber_s1_in"))
if thin and worths["safety1"]:
    lines.append(f"| Absorber 0.4752 → 0.457 cm (SAR) | Safety #1 worth {fmt(thin)} vs {fmt(worths['safety1'])} |")
lines += ["", "## Assumptions in the model", ""]
camp = json.load(open(os.path.join(CAMPAIGNS, "core", "campaign.json")))
lines += [f"- {a}" for a in camp["assumptions"]]
open(os.path.join(OUT, "checks.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
