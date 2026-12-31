"""
report_rq.py -- coverage / bias / width tables of the eval_classical.py results
(fits started from the truth and two prior draws, used only to test the starts;
the tables of the paper come from make_tables.py).

Targets with the same physical meaning under thin and thick analysis:
  D: delta, B0, sB        T: d1, B1, B2, f2
Coverage = fraction of |est - truth| / se below 1 (68.3 %) and 1.96 (95 %).
Spectra whose estimate sits on a parameter bound are reported separately
and kept in the coverage (excluding them would flatter the method).
"""
import glob, os, sys
import numpy as np

TARGETS = {"D": [("delta", 0), ("B0", 1), ("sB", 2)],
           "T": [("d1", 0), ("B1", 1), ("B2", 5), ("f2", 8)]}


def table(path):
    d = np.load(path, allow_pickle=True)
    gen, ana, noise = os.path.basename(path)[:-4].split("__")
    fam = gen[0]
    est, se, truth, bound = d["est"], d["se"], d["truth"], d["bound"]
    n = len(est)
    rows = []
    for mi, m in enumerate(d["methods"]):
        for name, j in TARGETS[fam]:
            e = est[:, mi, j] - truth[:n, j]
            s = se[:, mi, j]
            ok = np.isfinite(s) & (s > 0)
            z = np.abs(e[ok] / s[ok])
            rows.append(dict(gen=gen, ana=ana, noise=noise, method=str(m), par=name,
                             n=int(ok.sum()), c68=np.mean(z < 1), c95=np.mean(z < 1.96),
                             bias=np.mean(e), rmse=np.sqrt(np.mean(e ** 2)),
                             medse=np.median(s[ok]), bound=np.mean(bound[:, mi])))
    extra = dict(p=np.median(d["p"]), lag1=np.mean(d["lag1"]),
                 s2_fold=np.median(d["s2_fold"]), sec=np.mean(d["sec"]), n=n)
    return rows, extra


if __name__ == "__main__":
    files = sorted(glob.glob("results/[DT]_*__*__*.npz"))
    for f in files:
        rows, ex = table(f)
        r0 = rows[0]
        print("\n== %s data, %s analysis, %s noise  (n=%d, median AR(%d), "
              "residual lag-1 %.2f, fold chi2/dof %.2f, %.1f s/spectrum)"
              % (r0["gen"], r0["ana"], r0["noise"], ex["n"], ex["p"], ex["lag1"],
                 ex["s2_fold"], ex["sec"]))
        print("   %-11s %-5s %6s %6s %9s %9s %9s %6s"
              % ("method", "par", "c68", "c95", "bias", "rmse", "med se", "bound"))
        for r in rows:
            print("   %-11s %-5s %6.2f %6.2f %9.4f %9.4f %9.4f %6.2f"
                  % (r["method"], r["par"], r["c68"], r["c95"], r["bias"],
                     r["rmse"], r["medse"], r["bound"]))
