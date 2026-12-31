"""
eval_profile.py -- profile-likelihood intervals of the two-site parameters on
simulated spectra (section 3.3).

The first n test spectra of the two-site thin set are fitted as in the main test:
six prior draws, OLS, then the fold covariance with estimated scale. Each target
parameter is then moved outward from the estimate, all others refitted, until
Delta chi2 > 4.5 or the fitting bound. Steps start at half a standard error (or a
minimum) and grow by a fifth, so a scan always ends at a crossing or at the bound.
If a scan finds a lower minimum, the free fit is repeated from there, the scale
and the standard errors are computed again and all scans are repeated.

Site 2 is the site with the lower field at the optimum. A side without a crossing
is open: the interval then reaches to the bound.

Usage: python eval_profile.py [n]      (paper: 150)
Output: results/profile_prior__T_thin__thin.npz
"""
import sys
import time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares

import eval_classical as EC
import gls
import make_datasets as MD
import models as M
import prior_starts as PS
import simulator as S

V = S.V
FAM, PARS = "T", [1, 5, 8]
MIN_STEP = {1: 0.01, 5: 0.03, 8: 0.005}
LEVELS = (1.0, 3.84)


def constrained(q_start, j, val, y, B, W, lo, hi):
    free = [i for i in range(len(q_start)) if i != j]

    def res(qf):
        q = q_start.copy(); q[free] = qf; q[j] = val
        return M.residual(q, V, y, FAM, False, B, W)
    x0 = np.clip(q_start[free], lo[free] + 1e-9, hi[free] - 1e-9)
    r = least_squares(res, x0, bounds=(lo[free], hi[free]), x_scale="jac", max_nfev=400)
    q = q_start.copy(); q[free] = r.x; q[j] = val
    return 2 * r.cost, q


def scan(q_hat, ss, s2, se, j, y, B, W, lo, hi):
    """Points (value, SS), solutions, and whether each side ended at the bound."""
    pts, sol, ended = [(q_hat[j], ss)], [q_hat], [False, False]
    for side, sgn in enumerate((-1, 1)):
        step, val, prev = max(0.5 * min(se, 1.0 if j != 8 else 0.1), MIN_STEP[j]), q_hat[j], q_hat
        while True:
            val = val + sgn * step; step *= 1.2
            stop = val <= lo[j] or val >= hi[j]
            if stop:
                val = lo[j] + 1e-6 if sgn < 0 else hi[j] - 1e-6
            a, b = constrained(prev, j, val, y, B, W, lo, hi), constrained(q_hat, j, val, y, B, W, lo, hi)
            s, prev = a if a[0] <= b[0] else b
            pts.append((val, s)); sol.append(prev)
            if (s - ss) / s2 > 4.5:
                break
            if stop:
                ended[side] = True; break
    o = np.argsort([p[0] for p in pts])
    return np.array(pts)[o], np.array(sol)[o], ended


def limits(pts, ss, s2, level, lo, hi):
    v, d = pts[:, 0], (pts[:, 1] - ss) / s2
    i0 = int(np.argmin(d)); a, b, oa, ob = lo, hi, True, True
    for i in range(i0, 0, -1):
        if d[i - 1] >= level:
            a, oa = np.interp(level, [d[i], d[i - 1]], [v[i], v[i - 1]]), False; break
    for i in range(i0, len(v) - 1):
        if d[i + 1] >= level:
            b, ob = np.interp(level, [d[i], d[i + 1]], [v[i], v[i + 1]]), False; break
    return a, b, oa, ob


def one(seed):
    y, _, truth, B, _ = MD.one((FAM, False, seed, False)); y = y.astype(float)
    lo, hi = M.bounds(FAM, False)
    rng = np.random.default_rng([777, seed]); starts = []
    for _ in range(6):
        tr = S.draw(rng, FAM, False); starts.append(EC.full_start(tr["th"], tr["t"], FAM, y))
    q, _, _ = M.fit(V, y, FAM, False, B, starts)
    th, a, t = M.unpack(FAM, q, False)
    W = gls.fold_whitener(M.counts(V, FAM, th, a, M.linear_part(q, V, y, FAM, False, B), t), B=B)
    q, ss, r = M.fit(V, y, FAM, False, B, [q], W=W)
    first = EC.canon(FAM, q, q)[0]
    for restart in range(5):
        q, ss, r = M.fit(V, y, FAM, False, B, [q], W=W)
        # the lower-field site is site 2, whichever label it has in the fit
        swap = q[1] < q[5]
        idx = {1: 5, 5: 1, 8: 8} if swap else {1: 1, 5: 5, 8: 8}
        s2 = ss / (512 - len(lo) - 3); se = np.sqrt(np.diag(EC.jac_cov(r, s2)))
        out, better = [], None
        for j in PARS:
            k = idx[j]; pts, sol, ended = scan(q, ss, s2, se[k], k, y, B, W, lo, hi)
            m = int(np.argmin(pts[:, 1]))
            if (ss - pts[m, 1]) / s2 > 0.01 and (better is None or pts[m, 1] < better[0]):
                better = (pts[m, 1], sol[m])
            row = []
            for level in LEVELS:
                a_, b_, oa, ob = limits(pts, ss, s2, level, lo[k], hi[k])
                if j == 8 and swap:
                    a_, b_, oa, ob = 1 - b_, 1 - a_, ob, oa
                inside = (pts[:, 1] - ss) / s2 <= level
                row.append([a_, b_, oa, ob, np.any((sol[inside, 1] < sol[inside, 5]) != swap)])
            out.append(row)
        if better is None:
            break
        q = better[1]
    e, s = EC.canon(FAM, q, se)
    return e, s, np.array(out, float), truth, restart, first


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    base = PS.SETS["T_thin__thin"][3]; t0 = time.time()
    with Pool(2) as pool:
        r = pool.map(one, [base + i for i in range(n)], chunksize=2)
    keys = ("est", "se", "limits", "truth", "restarts", "first")
    np.savez("results/profile_prior__T_thin__thin.npz", pars=PARS, levels=LEVELS,
             columns=["lower", "upper", "open_lower", "open_upper", "sites_cross"],
             **{k: np.array([x[i] for x in r]) for i, k in enumerate(keys)})
    print(n, "%.0f s" % (time.time() - t0))
