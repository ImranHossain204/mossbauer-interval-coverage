"""
raw_exchange.py -- raw-count and folded fits of the same simulated acquisitions
(table 3, supplementary tables S2 and S3).

The acquisitions are those of raw_benchmark.py (same seeds). Four fits:
  raw_poisson  : 1,024 raw counts, Poisson likelihood (deviance)
  raw_weighted : 1,024 raw counts, least squares with weights 1/max(count, 1)
  exact_mean   : folded spectrum, exact expectation A lambda, fold covariance
  fold         : folded spectrum, model at the folded velocities, fold covariance
All start from the same six prior draws and the OLS solution, and each is then
restarted from the solutions of the others. The standard errors of the Poisson
fit come from its expected information matrix; the other three use the Jacobian
at known scale. The AR(p) and OLS columns of the tables are in rawbench__*.npz.

Usage: python raw_exchange.py <Dthin|Dthick|Tthin> <n>    (paper: 200, 120, 200)
Output: results/raw_exchange__<cell>.npz (est, se, truth, methods)
"""
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative

import models as M
import gls
import simulator as S
import fold as FD
import raw_benchmark as RB
from eval_classical import full_start, jac_cov

V, VR = S.V, FD.raw_velocities()
METHODS = ["raw_poisson", "raw_weighted", "exact_mean", "fold"]


def acquisitions(cell, n):
    """The simulated counts and starting values, in the order of raw_benchmark.py."""
    fam, thick = cell[0], cell.endswith("thick")
    rng = np.random.default_rng(13579 + len(cell))
    jobs, truth = [], []
    for i in range(n):
        tr = S.draw(rng, fam, thick)
        r = rng.poisson(np.clip(0.5 * S.expected(tr, VR), 0, None)).astype(float)
        y = 100 * (FD.fold(r) / tr["B"] - 1)
        truth.append(S.target(tr))
        starts = []
        for _ in range(6):
            d = S.draw(rng, fam, thick)
            starts.append(full_start(d["th"], d["t"], fam, y))
        jobs.append((i, fam, thick, r, starts, tr["B"]))
    return jobs, np.array(truth)


def deviance_root(p, k, r, fam, thick, sc):
    mu = np.maximum(RB.raw_cols(p[:k], fam, thick) @ (p[k:] * sc), 1e-9)
    d = 2 * (mu - r + np.where(r > 0, r * np.log(np.maximum(r, 1e-300) / mu), 0))
    return np.sign(mu - r) * np.sqrt(np.maximum(d, 0))


def poisson_se(q, r, fam, thick, lo, hi):
    """Standard errors from the expected information, background profiled out."""
    A = RB.raw_cols(q, fam, thick)
    mu = np.maximum(r, 1.0)
    for _ in range(4):
        w = 1 / np.sqrt(mu)
        c = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)[0]
        mu = np.maximum(A @ c, 1.0)
    w = 1 / np.sqrt(mu)

    def res(q_):
        A_ = RB.raw_cols(q_, fam, thick) * w[:, None]
        return A_ @ np.linalg.lstsq(A_, r * w, rcond=None)[0] - r * w
    J = approx_derivative(res, np.clip(q, lo, hi), method="2-point", bounds=(lo, hi))
    return np.sqrt(np.abs(np.diag(np.linalg.pinv(J.T @ J))))


def one(a):
    i, fam, thick, r, starts, B = a
    lo, hi = M.bounds(fam, thick)
    F = FD.fold(r)
    y = 100 * (F / B - 1)
    q_ols, _, _ = M.fit(V, y, fam, thick, B, starts)
    c = M.linear_part(q_ols, V, y, fam, thick, B)
    th, amp, t = M.unpack(fam, q_ols, thick)
    mu0 = M.counts(V, fam, th, amp, c, t)
    Wy, Wc = gls.fold_whitener(mu0, B=B), gls.fold_whitener(mu0)
    w = 1 / np.sqrt(np.maximum(r, 1.0))
    sols = []
    for stage in (0, 1):
        st = [q_ols] + list(starts) if stage == 0 else sols
        fq, _, rf = M.fit(V, y, fam, thick, B, st, W=Wy)
        rA = RB.lsq(RB.res_Amu, st, (F, Wc, fam, thick), lo, hi)
        rR = RB.lsq(RB.res_raw, st, (r, w, fam, thick), lo, hi)
        sols = [fq, rA.x, rR.x, q_ols]
    best, k, sc = None, len(lo), np.array([B, B * 1e-3, B * 1e-4])
    for q0 in sols:
        q0 = np.clip(q0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        c0 = np.linalg.lstsq(RB.raw_cols(q0, fam, thick) * w[:, None], r * w, rcond=None)[0]
        s = least_squares(deviance_root, np.r_[q0, c0 / sc], x_scale="jac", max_nfev=400,
                          bounds=(np.r_[lo, np.full(3, -np.inf)], np.r_[hi, np.full(3, np.inf)]),
                          args=(k, r, fam, thick, sc))
        if best is None or s.cost < best.cost:
            best = s
    qp = best.x[:k]
    se = [poisson_se(qp, r, fam, thick, lo, hi)]
    se += [np.sqrt(np.abs(np.diag(jac_cov(x, 1.0))))[:k] for x in (rR, rA, rf)]
    return i, np.array([qp, rR.x, rA.x, fq]), np.array(se)


if __name__ == "__main__":
    cell, n = sys.argv[1], int(sys.argv[2])
    t0 = time.time()
    jobs, truth = acquisitions(cell, n)
    with Pool(os.cpu_count()) as pool:
        res = sorted(pool.imap_unordered(one, jobs), key=lambda x: x[0])
    np.savez("results/raw_exchange__%s.npz" % cell, methods=METHODS, truth=truth,
             est=np.array([x[1] for x in res]), se=np.array([x[2] for x in res]))
    print(cell, n, "%.0f s" % (time.time() - t0))
