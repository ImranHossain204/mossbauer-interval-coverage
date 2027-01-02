"""
site_order.py -- which site is "site 2" in the two-site fits (section 3.3,
supplementary section S3), and two controls of the fits.

The solver limits the weight of its second component to 0.005-0.60 and lets the two
fields cross. Results are reported with the lower field as site 2, so a solution
whose fields have crossed is relabelled and its weight becomes 1 - f (eval_classical.canon).

native  : repeats the fits of prior_starts.py for the two-site sets and keeps the
          solution as the solver returned it.
ordered : fits the test spectra again with the fields ordered by construction
          (B2 = B1 - D, D >= 0) and the weight of the lower field free between 0.005
          and 0.995, from the same six draws.
diag    : distribution model and two-site thin set, weighted least squares with the
          variances of the fold covariance alone (no off-diagonal terms), from the
          same OLS solution and with estimated scale.

Usage: python site_order.py native ordered diag
Output: results/native__<set>.npz, results/ordered__<set>.npz, results/diag__<set>.npz
"""
import sys
import time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares

import eval_classical as EC
import gen_calib as GC
import gls
import make_datasets as MD
import models as M
import prior_starts as PS
import simulator as S

V = S.V


def spectrum(name, i):
    fam, g, a, base, n, calib = PS.SETS[name]
    seed = base + i
    if calib:
        y, q, B = GC.one((fam, g, seed))
    else:
        y, _, q, B, _ = MD.one((fam, g, seed, False))
    rng = np.random.default_rng([777, seed])
    return fam, a, y.astype(float), q, B, rng


def fold_weights(q, y, fam, thick, B):
    th, a, t = M.unpack(fam, q, thick)
    F = M.counts(V, fam, th, a, M.linear_part(q, V, y, fam, thick, B), t)
    return F, gls.fold_whitener(F, B=B)


def native(job):
    name, i = job
    fam, thick, y, truth, B, rng = spectrum(name, i)
    starts = []
    for _ in range(6):
        tr = S.draw(rng, fam, thick); starts.append(EC.full_start(tr["th"], tr["t"], fam, y))
    q, ss0, _ = M.fit(V, y, fam, thick, B, starts)
    W = fold_weights(q, y, fam, thick, B)[1]
    qf, ss, r = M.fit(V, y, fam, thick, B, [q], W=W)
    s2 = ss / (len(y) - len(q) - 3)
    return q, qf, np.sqrt(np.diag(EC.jac_cov(r, s2))), truth, ss0, ss


def to_native(p):
    q = np.array(p, float); q[5] = p[1] - p[5]
    return q


def ordered(job):
    name, i = job
    fam, thick, y, truth, B, rng = spectrum(name, i)
    lo, hi = M.bounds(fam, thick)
    lo[5], hi[5], hi[8] = 0.0, hi[1] - lo[5], 0.995
    starts = []
    for _ in range(6):
        tr = S.draw(rng, fam, thick)
        p = EC.full_start(tr["th"], tr["t"], fam, y); p[5] = p[1] - p[5]; starts.append(p)

    def best(starts, W=None):
        out = None
        for p0 in starts:
            p0 = np.clip(p0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
            r = least_squares(lambda p: M.residual(to_native(p), V, y, fam, thick, B, W), p0,
                              bounds=(lo, hi), x_scale="jac", max_nfev=600)
            if out is None or r.cost < out.cost:
                out = r
        return out
    r0 = best(starts)
    W = fold_weights(to_native(r0.x), y, fam, thick, B)[1]
    r = best([r0.x], W)
    C = EC.jac_cov(r, 2 * r.cost / (len(y) - len(lo) - 3))
    T = np.eye(len(lo)); T[5, 1], T[5, 5] = 1.0, -1.0
    return to_native(r.x), np.sqrt(np.diag(T @ C @ T.T)), truth, 2 * r0.cost, 2 * r.cost


def diag(job):
    name, i = job
    fam, thick, y, truth, B, rng = spectrum(name, i)
    starts = []
    for _ in range(6):
        tr = S.draw(rng, fam, thick); starts.append(EC.full_start(tr["th"], tr["t"], fam, y))
    q, _, _ = M.fit(V, y, fam, thick, B, starts)
    F = fold_weights(q, y, fam, thick, B)[0]
    sd = np.sqrt(np.diag(gls.fold_cov(F))) * 100.0 / B
    qd, ss, r = M.fit(V, y, fam, thick, B, [q], W=lambda x: x / sd)
    return (*EC.canon(fam, qd, np.sqrt(np.diag(EC.jac_cov(r, ss / (len(y) - len(q) - 3))))), truth)


RUNS = {
    "native": (native, ("ols", "est", "se", "truth", "ss_ols", "ss"),
               ["T_thin__thin", "T_thick__thick", "T_calib_thin__thin", "T_calib_thick__thick",
                "T_thin__thick", "T_thick__thin"]),
    "ordered": (ordered, ("est", "se", "truth", "ss_ols", "ss"), ["T_thin__thin", "T_thick__thick"]),
    "diag": (diag, ("est", "se", "truth"), ["D_thin__thin", "D_thick__thick", "T_thin__thin"]),
}

if __name__ == "__main__":
    for mode in sys.argv[1:] or RUNS:
        f, keys, sets = RUNS[mode]
        for name in sets:
            t0 = time.time()
            with Pool(2) as pool:
                r = pool.map(f, [(name, i) for i in range(PS.SETS[name][4])], chunksize=4)
            np.savez("results/%s__%s.npz" % (mode, name),
                     **{k: np.array([x[j] for x in r]) for j, k in enumerate(keys)})
            print(mode, name, len(r), "%.0f s" % (time.time() - t0), flush=True)
