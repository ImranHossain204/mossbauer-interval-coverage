"""
calib_factors.py -- simulation-based recalibration of Jacobian intervals.

For a method and parameter, the inflation factor at level L is
    kappa_L = quantile(|z|, L) / z_L,   z = (est - truth) / se
so that est +- kappa_L z_L se covers L on the simulations. Honest check:
2-fold cross-validation (factors from one half, coverage on the other).
Uses matched-thickness, folded-noise cells (the recommended analysis).
"""
import numpy as np
from report_rq import TARGETS

ZL = {0.683: 1.0, 0.95: 1.96}


def zscores(path, method):
    d = np.load(path, allow_pickle=True)
    mi = list(d["methods"]).index(method)
    n = len(d["est"])
    return d, mi, n


if __name__ == "__main__":
    cells = ["D_thin__thin__fold", "D_thick__thick__fold",
             "T_thin__thin__fold", "T_thick__thick__fold"]
    rng = np.random.default_rng(0)
    out = {}
    print("%-22s %-11s %-4s %7s %7s | 2-fold CV coverage 68 / 95"
          % ("cell", "method", "par", "k68", "k95"))
    for cell in cells:
        fam = cell[0]
        for method in ("ar", "fold_prof"):
            d, mi, n = zscores("results/%s.npz" % cell, method)
            for name, j in TARGETS[fam]:
                z = np.abs(d["est"][:, mi, j] - d["truth"][:n, j]) / d["se"][:, mi, j]
                z = z[np.isfinite(z)]
                k68 = np.quantile(z, 0.683) / 1.0
                k95 = np.quantile(z, 0.95) / 1.96
                perm = rng.permutation(len(z)); a, b = perm[: len(z) // 2], perm[len(z) // 2:]
                cv = []
                for tr, te in ((a, b), (b, a)):
                    q68 = np.quantile(z[tr], 0.683); q95 = np.quantile(z[tr], 0.95)
                    cv.append((np.mean(z[te] < q68), np.mean(z[te] < q95)))
                cv = np.mean(cv, 0)
                out[(cell, method, name)] = (k68, k95)
                print("%-22s %-11s %-4s %7.2f %7.2f | %.2f / %.2f"
                      % (cell, method, name, k68, k95, cv[0], cv[1]))
    np.save("results/calib_factors.npy", out, allow_pickle=True)
