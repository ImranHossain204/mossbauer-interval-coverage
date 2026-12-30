"""
calib_conditional.py -- simulation-based recalibration of the two-sextet
Jacobian intervals, conditioned on the ESTIMATED second-site fraction.

Calibration set : results/T_calib_<abs>__<abs>__fold.npz (fresh spectra)
Test set        : results/T_<abs>__<abs>__fold.npz (never used for fitting kappa)
Method          : fold covariance, profiled scale ("fold_prof")

For each bin of f2_hat and each parameter, kappa_L = quantile(|z|, L) / z_L.
Compared with (i) no recalibration and (ii) one global kappa per parameter:
test coverage overall, per bin of the TRUE f2, and median interval width.
"""
import sys
import numpy as np

PARS = [(0, "d1"), (1, "B1"), (5, "B2"), (8, "f2")]
EDGES = np.array([0.0, 0.15, 0.25, 0.35, 1.0])
LEVELS = ((0.683, 1.0), (0.95, 1.96))
METHOD = "fold_prof"


def load(path):
    d = np.load(path, allow_pickle=True)
    mi = list(d["methods"]).index(METHOD)
    n = len(d["est"])
    return d["est"][:, mi], d["se"][:, mi], d["truth"][:n]


def bin_of(f2hat):
    return np.clip(np.searchsorted(EDGES, f2hat, side="right") - 1, 0, len(EDGES) - 2)


def kappas(est, se, tru, rng=None):
    """kappa[level][param j] = array over bins, plus global."""
    b = bin_of(est[:, 8])
    out = {}
    for L, zl in LEVELS:
        for j, _ in PARS:
            z = np.abs(est[:, j] - tru[:, j]) / se[:, j]
            ok = np.isfinite(z)
            kb = np.array([np.quantile(z[ok & (b == k)], L) / zl if np.sum(ok & (b == k)) > 20
                           else np.quantile(z[ok], L) / zl for k in range(len(EDGES) - 1)])
            out[(L, j)] = (kb, np.quantile(z[ok], L) / zl)
    return out


def evaluate(est, se, tru, K, mode):
    b = bin_of(est[:, 8])
    btrue = bin_of(tru[:, 8])
    res = {}
    for L, zl in LEVELS:
        for j, _ in PARS:
            kb, kg = K[(L, j)]
            fac = {"none": np.ones(len(est)), "global": np.full(len(est), kg), "binned": kb[b]}[mode]
            half = fac * zl * se[:, j]
            cov = np.abs(est[:, j] - tru[:, j]) <= half
            res[(L, j)] = (np.mean(cov), [np.mean(cov[btrue == k]) for k in range(len(EDGES) - 1)],
                           np.median(2 * half))
    return res


if __name__ == "__main__":
    ab = sys.argv[1] if len(sys.argv) > 1 else "thin"
    est_c, se_c, tru_c = load("results/T_calib_%s__%s__fold.npz" % (ab, ab))
    est_t, se_t, tru_t = load("results/T_%s__%s__fold.npz" % (ab, ab))
    K = kappas(est_c, se_c, tru_c)
    # bootstrap spread of the binned kappas
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(200):
        i = rng.integers(0, len(est_c), len(est_c))
        boots.append(kappas(est_c[i], se_c[i], tru_c[i]))
    nb = np.bincount(bin_of(est_c[:, 8]), minlength=len(EDGES) - 1)
    print("T-%s: calibration n=%d, test n=%d; f2_hat bins %s, calibration counts %s"
          % (ab, len(est_c), len(est_t), EDGES.tolist(), nb.tolist()))
    print("\nkappa (binned by f2_hat; bootstrap 16-84 %% in brackets) and global")
    for L, zl in LEVELS:
        for j, nm in PARS:
            kb, kg = K[(L, j)]
            lo = np.percentile([bt[(L, j)][0] for bt in boots], 16, axis=0)
            hi = np.percentile([bt[(L, j)][0] for bt in boots], 84, axis=0)
            print("  %2d%% %-3s  %s   global %.2f" % (round(L * 100), nm,
                  "  ".join("%.2f[%.2f-%.2f]" % (a, b_, c) for a, b_, c in zip(kb, lo, hi)), kg))
    print("\ntest coverage overall | per TRUE-f2 bin | median full width")
    for mode in ("none", "global", "binned"):
        R = evaluate(est_t, se_t, tru_t, K, mode)
        print(" ", mode)
        for L, zl in LEVELS:
            for j, nm in PARS:
                c, cb, w = R[(L, j)]
                print("    %2d%% %-3s %.2f | %s | %.4f" % (round(L * 100), nm, c,
                      " ".join("%.2f" % x for x in cb), w))
    nt = np.bincount(bin_of(tru_t[:, 8]), minlength=len(EDGES) - 1)
    print("test counts per true-f2 bin:", nt.tolist())
    np.save("results/calib_conditional_%s.npy" % ab, {k: (v[0], v[1]) for k, v in K.items()},
            allow_pickle=True)
