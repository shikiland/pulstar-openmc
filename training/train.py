"""Reactivity surrogate: learn reactivity from OpenMC runs (any number of inputs; PULSTAR has 6: four blade
heights, fuel and coolant temperature). Uses a GPU if PyTorch finds one.
    python train.py dataset.npz OUTDIR

What it does, in order:
 1. Reads the runs: the inputs named in the data set (5 for the pin rehearsal, 6 for PULSTAR) and OpenMC's answer
    k with its statistical uncertainty. The target is reactivity in pcm, rho = (k - 1) / k * 1e5, the unit reactor
    people use (1 pcm = 0.001 % change in k).
 2. Trains a small neural network (inputs -> 64 -> 64 -> 64 -> 1) ten times from different random starts (an ensemble):
    the average is the answer, the spread says where it is unsure. Each run counts as much as OpenMC was sure of it
    (weight 1/sigma^2), and 15 % of the training runs are held back to decide when to stop (early stopping).
 3. Fits two ordinary methods on the same data, as the bar to beat: a cubic polynomial and a Gaussian process.
 4. Scores all of them ONCE on the test runs, which nothing was trained on, and on the probe sweeps (one input
    changed at a time, 4x the neutrons), and repeats with fewer training runs (the learning curve).
 5. Writes report.json, three plots, and the network's weights as JSON (small enough for a web page to run).
"""
import json, os, sys, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # the GP's "near a bound" notes: harmless here

data_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
D = np.load(data_path, allow_pickle=True)
X, k, ksd, kind = D["X"], D["k"], D["k_sd"], D["set"]
probe = D["probe"]
names = list(D["names"]); lo, hi = D["lo"], D["hi"]
rho = (k - 1) / k * 1e5                      # pcm
rsd = ksd / k**2 * 1e5                       # its uncertainty, pcm
Xs = (X - lo) / (hi - lo)                    # inputs scaled to 0..1
tr, te, pr = kind == "train", kind == "test", kind == "probe"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"runs: {tr.sum()} train, {te.sum()} test, {pr.sum()} probe | device: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}")

y_mu, y_sd = rho[tr].mean(), rho[tr].std()


def fit_mlp(idx, seed, epochs=20000, patience=1500):
    """one network on the training runs idx; returns a predict(Xs) -> pcm function and its weights"""
    g = np.random.default_rng(seed)
    idx = g.permutation(idx); nv = max(8, int(0.15 * len(idx)))
    va, tt = idx[:nv], idx[nv:]
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(len(names), 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                              torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)).to(dev)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    xt, yt, wt = T(Xs[tt]), T((rho[tt] - y_mu) / y_sd), T(1 / rsd[tt]**2)
    xv, yv, wv = T(Xs[va]), T((rho[va] - y_mu) / y_sd), T(1 / rsd[va]**2)
    wt, wv = wt / wt.mean(), wv / wv.mean()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=400, min_lr=1e-5)
    best, best_state, since = 1e30, None, 0
    for ep in range(epochs):
        opt.zero_grad()
        loss = (wt * (net(xt).squeeze(1) - yt) ** 2).mean()
        loss.backward(); opt.step()
        with torch.no_grad():
            lv = (wv * (net(xv).squeeze(1) - yv) ** 2).mean().item()
        sched.step(lv)
        if lv < best * 0.9999:
            best, since = lv, 0
            best_state = [p.detach().clone() for p in net.parameters()]
        else:
            since += 1
            if since > patience:
                break
    with torch.no_grad():
        for p, b in zip(net.parameters(), best_state):
            p.copy_(b)
    def predict(x):
        with torch.no_grad():
            return net(T(x)).squeeze(1).cpu().numpy() * y_sd + y_mu
    weights = [p.detach().cpu().numpy().tolist() for p in net.parameters()]
    return predict, weights, ep + 1


def fit_ensemble(idx, n=10, seed0=0):
    models = [fit_mlp(idx, seed0 + s) for s in range(n)]
    def predict(x):
        P = np.stack([m[0](x) for m in models])
        return P.mean(0), P.std(0)
    return predict, models


def fit_poly(idx, deg=3):
    pf = PolynomialFeatures(deg); lr = LinearRegression()
    lr.fit(pf.fit_transform(Xs[idx]), rho[idx], sample_weight=1 / rsd[idx]**2)
    return lambda x: lr.predict(pf.transform(x))


def fit_gp(idx):
    kern = ConstantKernel(1.0) * RBF(length_scale=[0.5] * len(names), length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(1e-4)
    gp = GaussianProcessRegressor(kern, normalize_y=True, alpha=(rsd[idx] / y_sd) ** 2, n_restarts_optimizer=2,
                                  random_state=0)
    gp.fit(Xs[idx], rho[idx])
    return lambda x: gp.predict(x)


def score(pred, mask):
    e = pred - rho[mask]
    return {"rmse_pcm": float(np.sqrt(np.mean(e**2))), "max_abs_pcm": float(np.max(np.abs(e))),
            "mean_pcm": float(np.mean(e)), "n": int(mask.sum())}


t0 = time.time()
idx_all = np.flatnonzero(tr)
ens, models = fit_ensemble(idx_all)
poly = fit_poly(idx_all)
gp = fit_gp(idx_all)
t_fit = time.time() - t0

mlp_te, mlp_sp = ens(Xs[te])
rep = {
    "runs": {"train": int(tr.sum()), "test": int(te.sum()), "probe": int(pr.sum())},
    "openmc_noise_pcm_rms_on_test": float(np.sqrt(np.mean(rsd[te]**2))),
    "rho_range_pcm": [float(rho.min()), float(rho.max())],
    "test": {"neural_net_ensemble": score(mlp_te, te), "cubic_polynomial": score(poly(Xs[te]), te),
             "gaussian_process": score(gp(Xs[te]), te)},
    "probe": {"neural_net_ensemble": score(ens(Xs[pr])[0], pr), "cubic_polynomial": score(poly(Xs[pr]), pr),
              "gaussian_process": score(gp(Xs[pr]), pr)},
    "ensemble_spread_pcm_median_on_test": float(np.median(mlp_sp)),
    "epochs_per_net": [m[2] for m in models], "seconds_to_fit_all": round(t_fit, 1),
    "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
}
# speed of one answer (the reason the brain exists)
xq = np.random.default_rng(0).random((1, len(names))).astype(np.float32)
t = time.perf_counter()
for _ in range(200):
    models[0][0](xq)
rep["seconds_per_answer_one_net_gpu_incl_copy"] = (time.perf_counter() - t) / 200

# slopes from the probes: what each sweep says per unit of input, OpenMC vs brain
slopes = {}
for name in np.unique(probe[pr]):
    m = pr & (probe == name)
    i = names.index(name)
    x = X[m, i]; o = np.argsort(x)
    a = np.polyfit(x[o], rho[m][o], 1)[0]
    b = np.polyfit(x[o], ens(Xs[m])[0][o], 1)[0]
    slopes[name] = {"openmc_pcm_per_unit": float(a), "brain_pcm_per_unit": float(b)}
rep["probe_slopes"] = slopes

# learning curve: test error vs how many training runs
curve = []
for n in (128, 256, 512, 1024, 2048):
    if n > len(idx_all):
        break
    sub = idx_all[:n]                       # the first n of a Sobol sequence are themselves evenly spread
    e = ens if n == len(idx_all) else fit_ensemble(sub, n=5, seed0=100)[0]
    curve.append({"n": n, "neural_net": score(e(Xs[te])[0], te)["rmse_pcm"],
                  "gaussian_process": score(fit_gp(sub)(Xs[te]), te)["rmse_pcm"],
                  "cubic_polynomial": score(fit_poly(sub)(Xs[te]), te)["rmse_pcm"]})
rep["learning_curve"] = curve
json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)

# plots
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.errorbar(rho[te], mlp_te, xerr=rsd[te], fmt="o", ms=3, alpha=0.7, label="test runs")
lim = [rho.min(), rho.max()]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("OpenMC reactivity (pcm)"); ax.set_ylabel("fast brain (pcm)")
ax.set_title(f"never-seen test runs: RMS error {rep['test']['neural_net_ensemble']['rmse_pcm']:.0f} pcm")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, "parity.png"), dpi=150)

if curve:
    fig, ax = plt.subplots(figsize=(6, 4))
    for key in ("neural_net", "gaussian_process", "cubic_polynomial"):
        ax.loglog([c["n"] for c in curve], [c[key] for c in curve], "o-", label=key.replace("_", " "))
    ax.axhline(rep["openmc_noise_pcm_rms_on_test"], color="gray", ls=":", label="OpenMC's own noise")
    ax.set_xlabel("training runs"); ax.set_ylabel("test RMS error (pcm)"); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(out, "learning.png"), dpi=150)

pn = list(np.unique(probe[pr]))
if pn:
    fig, axs = plt.subplots(1, len(pn), figsize=(4 * len(pn), 3.5))
    for ax, name in zip(np.atleast_1d(axs), pn):
        m = pr & (probe == name); i = names.index(name); o = np.argsort(X[m, i])
        ax.errorbar(X[m, i][o], rho[m][o], yerr=rsd[m][o], fmt="o", ms=3, label="OpenMC")
        xs = np.repeat(Xs[m][o][:1], 200, 0); xs[:, i] = np.linspace(0, 1, 200)
        mu, sp = ens(xs); xv = lo[i] + xs[:, i] * (hi[i] - lo[i])
        ax.plot(xv, mu, label="fast brain"); ax.fill_between(xv, mu - 2 * sp, mu + 2 * sp, alpha=0.3)
        ax.set_xlabel(name); ax.set_ylabel("pcm")
    np.atleast_1d(axs)[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(out, "probes.png"), dpi=150)

json.dump({"inputs": names, "lo": lo.tolist(), "hi": hi.tolist(), "y_mean": float(y_mu), "y_sd": float(y_sd),
           "activation": "silu", "nets": [m[1] for m in models]}, open(os.path.join(out, "weights.json"), "w"))
print(json.dumps({k: rep[k] for k in ("runs", "openmc_noise_pcm_rms_on_test", "test")}, indent=1))
print(f"done in {time.time() - t0:.0f} s")
