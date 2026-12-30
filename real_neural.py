"""
real_neural.py -- deep-ensemble estimates on the real non-Dy spectra and
the network-vs-least-squares consistency check (prior-mismatch flag).

For each spectrum, family and absorber: network mean +- sd (deep ensemble
trained on that generator) and least squares (AR(p)-GLS, real_week2.py).
Consistency z = (net - lsq) / sqrt(sd_net^2 + se_lsq^2); |z| > 2 flags a
spectrum the network should not be trusted on.
"""
import numpy as np
import torch
import nets
from fit_real_week1 import load

torch.set_num_threads(1)
PARS = {"D": [(0, "delta"), (1, "B0"), (2, "sB")],
        "T": [(0, "d1"), (1, "B1"), (5, "B2"), (8, "f2")]}

if __name__ == "__main__":
    data = load()
    names = list(data)
    X = np.stack([data[n][1] for n in names])
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    out = []
    for fam in ("D", "T"):
        for thick in (False, True):
            g = "%s_%s" % (fam, "thick" if thick else "thin")
            members = [nets.load("models_w2/%s_m%d.pt" % (g, m)) for m in range(5)]
            mu, sd = nets.ensemble(members, nets.prep(X))["deep"]
            print("\n%s ensemble vs least squares (AR(p)-GLS, %s model)" % (g, "thick" if thick else "thin"))
            for i, n in enumerate(names):
                r = [x for x in rows if x["name"] == n and x["fam"] == fam and x["thick"] == thick][0]
                parts = []
                for j, nm in PARS[fam]:
                    z = (mu[i, j] - r["q_ar"][j]) / np.hypot(sd[i, j], r["se_ar"][j])
                    parts.append("%s %.3f±%.3f / %.3f±%.3f (z %+.1f)"
                                 % (nm, mu[i, j], sd[i, j], r["q_ar"][j], r["se_ar"][j], z))
                    out.append(dict(name=n, gen=g, par=nm, net=mu[i, j], sd=sd[i, j],
                                    lsq=r["q_ar"][j], se=r["se_ar"][j], z=z))
                print("  %-18s %s" % (n, " | ".join(parts)))
    np.save("results/real_neural.npy", out, allow_pickle=True)
