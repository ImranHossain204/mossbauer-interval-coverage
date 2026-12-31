"""
eval_neural.py -- coverage of the neural intervals (single / spread /
deep ensemble) across the misspecification matrix:
  network trained on {thin, thick}  x  test data {thin, thick}
  x  test noise {fold, indep}, per family.
Output: printed table + results/neural_rows.npy
"""
import os, sys
import numpy as np
import nets
from report_rq import TARGETS

if __name__ == "__main__":
    fams = sys.argv[1:] or ["D", "T"]
    rows = []
    for fam in fams:
        ens = {}
        for tr in ("thin", "thick"):
            g = "%s_%s" % (fam, tr)
            if not all(os.path.exists("models_w2/%s_m%d.pt" % (g, m)) for m in range(5)):
                continue
            ens[tr] = [nets.load("models_w2/%s_m%d.pt" % (g, m)) for m in range(5)]
        for tr, members in ens.items():
            for te in ("thin", "thick"):
                d = np.load("data/%s_%s.npz" % (fam, te))
                Y = d["Y_test"]
                for noise in ("fold", "indep"):
                    X = nets.prep(d["X_test" if noise == "fold" else "X_test_indep"])
                    E = nets.ensemble(members, X)
                    for meth, (mu, sg) in E.items():
                        for name, j in TARGETS[fam]:
                            e = mu[:, j] - Y[:, j]
                            z = np.abs(e / sg[:, j])
                            rows.append(dict(fam=fam, train=tr, test=te, noise=noise,
                                             method=meth, par=name,
                                             c68=np.mean(z < 1), c95=np.mean(z < 1.96),
                                             bias=e.mean(), rmse=np.sqrt(np.mean(e ** 2)),
                                             medse=np.median(sg[:, j])))
    print("%-3s %-6s %-6s %-6s %-7s %-5s %6s %6s %9s %9s %9s"
          % ("fam", "train", "test", "noise", "method", "par", "c68", "c95",
             "bias", "rmse", "med sd"))
    for r in rows:
        print("%-3s %-6s %-6s %-6s %-7s %-5s %6.2f %6.2f %9.4f %9.4f %9.4f"
              % (r["fam"], r["train"], r["test"], r["noise"], r["method"], r["par"],
                 r["c68"], r["c95"], r["bias"], r["rmse"], r["medse"]))
    np.save("results/neural_rows.npy", rows, allow_pickle=True)
