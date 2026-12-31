"""
prior_starts.py -- the coverage and calibration fits of the paper (sections
3.3-3.5, figures 2, 3a and 4, table 4, supplementary tables S4 and S6-S10).

Each spectrum is regenerated from its recorded seed and fitted from six random
draws from the prior; the true values are never used as a start. The AR(p) and
fold-covariance fits then start from the OLS solution (eval_classical.analyse).

Usage: python prior_starts.py [set ...] [--n N]      (all sets by default)
Output: results/prior_starts__<generator>__<analysis>[__indep].npz with est, se, bound
(columns ols, ar, fold_known, fold_prof), truth, B and chi2 (fold covariance).
"""
import sys
import time
import numpy as np
from multiprocessing import Pool

import make_datasets as MD
import gen_calib as GC
import eval_classical as EC

METHODS = ["ols", "ar", "fold_known", "fold_prof"]
TEST = 2 * 10 ** 6
# name: (family, thick generator, thick analysis, first seed, number, calibration set)
SETS = {
    "D_thin__thin": ("D", False, False, 1 * 10 ** 7 + TEST, 300, False),
    "D_thick__thin": ("D", True, False, 2 * 10 ** 7 + TEST, 300, False),
    "D_thick__thick": ("D", True, True, 2 * 10 ** 7 + TEST, 200, False),
    "T_thin__thin": ("T", False, False, 3 * 10 ** 7 + TEST, 300, False),
    "T_thick__thick": ("T", True, True, 4 * 10 ** 7 + TEST, 200, False),
    "T_calib_thin__thin": ("T", False, False, 9 * 10 ** 7, 1500, True),
    "T_calib_thick__thick": ("T", True, True, 9 * 10 ** 7 + 10 ** 6, 800, True),
    # the other choice of absorber thickness (section 3.4)
    "T_thin__thick": ("T", False, True, 3 * 10 ** 7 + TEST, 200, False),
    "T_thick__thin": ("T", True, False, 4 * 10 ** 7 + TEST, 300, False),
    "D_thin__thick": ("D", False, True, 1 * 10 ** 7 + TEST, 200, False),
    # independent noise of the same variance (section 3.3)
    "D_thin__thin__indep": ("D", False, False, 1 * 10 ** 7 + TEST, 300, False),
    "T_thin__thin__indep": ("T", False, False, 3 * 10 ** 7 + TEST, 300, False),
    "T_thick__thick__indep": ("T", True, True, 4 * 10 ** 7 + TEST, 200, False),
    "D_thick__thick__indep": ("D", True, True, 2 * 10 ** 7 + TEST, 200, False),
}


def one(args):
    fam, gen_thick, ana_thick, seed, calib, indep = args
    if calib:
        y, q, B = GC.one((fam, gen_thick, seed))
    else:
        y, yi, q, B, _ = MD.one((fam, gen_thick, seed, indep))
        y = yi if indep else y
    rng = np.random.default_rng([777, seed])
    o, ex = EC.analyse(y.astype(float), B, q, fam, gen_thick, ana_thick, rng,
                       use_truth=False, n_random=6)
    c = [EC.canon(fam, o[m][0], o[m][1]) for m in METHODS]
    return (np.array([x[0] for x in c]), np.array([x[1] for x in c]),
            np.array([o[m][2] for m in METHODS]), q, B, ex["chi2_fold"])


def run(name, n=None, processes=2):
    fam, g, a, base, n0, calib = SETS[name]
    jobs = [(fam, g, a, base + i, calib, name.endswith("indep")) for i in range(n or n0)]
    with Pool(processes) as pool:
        r = pool.map(one, jobs, chunksize=4)
    return {k: np.array([x[i] for x in r]) for i, k in
            enumerate(("est", "se", "bound", "truth", "B", "chi2"))}


if __name__ == "__main__":
    args = sys.argv[1:]
    n = None
    if "--n" in args:
        i = args.index("--n"); n = int(args[i + 1]); del args[i:i + 2]
    for name in args or SETS:
        t0 = time.time()
        d = run(name, n)
        np.savez("results/prior_starts__%s.npz" % name, methods=METHODS, **d)
        print(name, len(d["est"]), "%.0f s" % (time.time() - t0), flush=True)
