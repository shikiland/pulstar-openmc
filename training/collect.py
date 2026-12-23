"""One finished OpenMC run -> one JSON record: k-effective with its uncertainty, run facts, and (when tallied) kinetics
parameters (IFP), the pin power map and bundle powers.  Run:  python collect.py RUN_DIR MACHINE_NAME START_UNIX_TIME"""
import glob, json, os, platform, sys, time
import numpy as np
import openmc
work, role, start = sys.argv[1], sys.argv[2], int(sys.argv[3])
sps = sorted(glob.glob(os.path.join(work, "statepoint.*.h5")), key=os.path.getmtime)
if not sps:
    sys.exit("no statepoint written")
with openmc.StatePoint(sps[-1]) as sp:
    k = sp.keff
    out = {
        # plain float/int: the statepoint hands back numpy types, which json cannot write
        "job": os.path.basename(work), "k": float(k.nominal_value), "k_sd": float(k.std_dev),
        "batches": int(sp.n_batches), "inactive": int(sp.n_inactive), "particles": int(sp.n_particles),
        "openmc_seconds": round(float(sp.runtime["total"]), 1), "wall_seconds": int(time.time()) - start,
        "machine": role, "threads": os.cpu_count(), "openmc": ".".join(map(str, sp.version)),
        "data": os.path.basename(os.path.dirname(os.environ.get("OPENMC_CROSS_SECTIONS", ""))),
        "seed": int(sp.seed), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
    }
    # extras, only when the run asked for them (the PULSTAR checks)
    names = {}
    if os.path.exists(os.path.join(work, "summary.h5")):
        try:
            names = {c.id: c.name for c in sp.summary.geometry.get_all_cells().values()}
        except Exception:
            names = {}
    for t in sp.tallies.values():
        if "ifp-denominator" in t.scores:
            kp = sp.get_kinetics_parameters()
            out["kinetics"] = {"beta_eff": float(kp.beta_effective.nominal_value),
                               "beta_eff_sd": float(kp.beta_effective.std_dev),
                               "generation_time_s": float(kp.generation_time.nominal_value),
                               "generation_time_sd": float(kp.generation_time.std_dev)}
        if t.name == "pin power":
            v = t.mean.ravel(); e = t.std_dev.ravel()
            nz = t.filters[1].mesh.dimension[-1] if len(t.filters) > 1 else 1
            v3, e3 = v.reshape(-1, nz), e.reshape(-1, nz)          # (pins, height slices)
            rad, rad_e = v3.sum(1), np.sqrt((e3**2).sum(1))
            out["pin_power"] = {"peak_to_average": float(rad.max() / rad.mean()), "n": int(rad.size),
                                "peak_to_average_3d": float(v3.max() / v3.mean()),
                                "axial_shape": [float(x) for x in v3.sum(0) / v3.sum(0).mean()],
                                "values": [float(x) for x in rad / rad.mean()],
                                "rel_sd": [float(x) for x in rad_e / rad.mean()]}
        if t.name == "bundle power":
            v = t.mean.ravel(); e = t.std_dev.ravel(); bins = t.filters[0].bins
            out["bundle_power"] = {names.get(int(b), str(b)).replace("bundle ", ""): [float(x / v.mean()), float(y / v.mean())]
                                   for b, x, y in zip(bins, v, e)}
print(json.dumps(out))
