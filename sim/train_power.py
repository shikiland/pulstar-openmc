"""The power-shape network for the simulator. Runs on a GPU if there is one:
    python train_power.py power_data.npz out
The 625 pin powers of a run are squeezed to their main patterns first (PCA: a few "shapes" that, added in the right
amounts, rebuild any of the 2,542 maps), then a small network (6 -> 96 -> 96 -> patterns + 12 axial slices) learns
how much of each pattern every blade/temperature state has. Scored on the test runs it never saw."""
import json, os, sys
import numpy as np, torch
from sklearn.decomposition import PCA

d = np.load(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
X, R, A, kind = d["X"], d["R"], d["A"], d["set"]
lo, hi = d["lo"], d["hi"]
Xs = ((X - lo) / (hi - lo)).astype(np.float32)
tr, te = kind != "test", kind == "test"
K = 16
pca = PCA(K).fit(R[tr])
expl = pca.explained_variance_ratio_.cumsum()
Z = pca.transform(R)
Y = np.hstack([Z, A]).astype(np.float32)
mu, sd = Y[tr].mean(0), Y[tr].std(0) + 1e-9
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T = lambda a: torch.tensor(a, device=dev)
torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(6, 96), torch.nn.SiLU(), torch.nn.Linear(96, 96), torch.nn.SiLU(),
                          torch.nn.Linear(96, Y.shape[1])).to(dev)
idx = np.where(tr)[0]; g = np.random.default_rng(0).permutation(idx); va, tt = g[:300], g[300:]
xt, yt, xv, yv = T(Xs[tt]), T((Y[tt] - mu) / sd), T(Xs[va]), T((Y[va] - mu) / sd)
opt = torch.optim.Adam(net.parameters(), 3e-3)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=300, min_lr=1e-5)
best, bs, wait = 1e9, None, 0
for ep in range(15000):
    opt.zero_grad(); loss = ((net(xt) - yt) ** 2).mean(); loss.backward(); opt.step()
    with torch.no_grad():
        v = ((net(xv) - yv) ** 2).mean().item()
    sch.step(v)
    if v < best - 1e-6:
        best, bs, wait = v, [p.detach().clone() for p in net.parameters()], 0
    else:
        wait += 1
        if wait > 1200:
            break
with torch.no_grad():
    for p, b in zip(net.parameters(), bs):
        p.copy_(b)
    P = net(T(Xs)).cpu().numpy() * sd + mu
Rp = pca.inverse_transform(P[:, :K]); Ap = P[:, K:]
def sc(m):
    e = Rp[m] - R[m]
    return {"pin_rms": float(np.sqrt((e ** 2).mean())), "pin_max": float(np.abs(e).max()),
            "peak_err_rms": float(np.sqrt(((Rp[m].max(1) - R[m].max(1)) ** 2).mean())),
            "axial_rms": float(np.sqrt(((Ap[m] - A[m]) ** 2).mean())),
            "pca_floor_pin_rms": float(np.sqrt(((pca.inverse_transform(Z[m]) - R[m]) ** 2).mean()))}
rep = {"patterns": K, "variance_kept": float(expl[-1]), "epochs": ep, "test": sc(te), "train": sc(tr)}
json.dump(rep, open(os.path.join(out, "power_report.json"), "w"), indent=1)
json.dump({"inputs": [str(n) for n in d["names"]], "lo": lo.tolist(), "hi": hi.tolist(), "mu": mu.tolist(),
           "sd": sd.tolist(), "K": K, "pca_mean": pca.mean_.round(5).tolist(),
           "pca_components": pca.components_.round(6).tolist(),
           "nets": [[p.detach().cpu().numpy().round(6).tolist() for p in net.parameters()]]},
          open(os.path.join(out, "power_weights.json"), "w"))
print(json.dumps(rep, indent=1))
