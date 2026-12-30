"""
eval_profile.py -- profile-likelihood intervals for the weakly identified
two-sextet parameters (RQ2): do they fix the Jacobian undercoverage?

Usage: python3 eval_profile.py <gen> <analysis> [n]
Noise: exact fold covariance (from the OLS curve), profiled scale, as the
"fold_prof" method of eval_classical.py. For each target parameter the
profile Delta chi2(val) = (SS(val) - SS_min) / s2 is traced outward from
the estimate in steps of 0.5 Jacobian SE (at least a minimum step) until
Delta chi2 > 4.5 or the bound; each constrained fit starts from the
previous grid point and from the unconstrained optimum. If a constrained
fit beats SS_min, SS_min is updated (a better optimum was found).
Output: results/profile__<gen>__<analysis>.npz
"""
import os, sys, time
import numpy as np
from scipy.optimize import least_squares

import models as M
import gls
import simulator as S
from eval_classical import full_start, map_start, jac_cov

V = S.V
PARS = {"T": [1, 5, 8], "D": [1, 2]}
MIN_STEP = {1: 0.01, 2: 0.01, 5: 0.03, 8: 0.005}


def constrained(q_start, j, val, y, fam, thick, B, W, lo, hi):
    free = [i for i in range(len(q_start)) if i != j]

    def res(qf):
        q = q_start.copy(); q[free] = qf; q[j] = val
        return M.residual(q, V, y, fam, thick, B, W)
    x0 = np.clip(q_start[free], lo[free] + 1e-9, hi[free] - 1e-9)
    r = least_squares(res, x0, bounds=(lo[free], hi[free]), x_scale="jac", max_nfev=400)
    q = q_start.copy(); q[free] = r.x; q[j] = val
    return 2 * r.cost, q


def profile(q_hat, ss_min, s2, se, j, y, fam, thick, B, W, lo, hi):
    step = max(0.5 * se, MIN_STEP[j])
    pts = [(q_hat[j], ss_min)]
    for sgn in (-1, 1):
        q_prev = q_hat.copy()
        for k in range(1, 40):
            val = q_hat[j] + sgn * k * step
            if val <= lo[j] or val >= hi[j]:
                break
            s_a, q_a = constrained(q_prev, j, val, y, fam, thick, B, W, lo, hi)
            s_b, q_b = constrained(q_hat, j, val, y, fam, thick, B, W, lo, hi)
            s, q_prev = (s_a, q_a) if s_a <= s_b else (s_b, q_b)
            pts.append((val, s))
            if (s - ss_min) / s2 > 4.5:
                break
    pts.sort()
    return np.array(pts)


def interval(pts, ss_min, s2, level):
    v, d = pts[:, 0], (pts[:, 1] - ss_min) / s2
    i0 = int(np.argmin(d))
    lo_v = v[0]; hi_v = v[-1]           # open if never crosses
    lo_open = hi_open = True
    for i in range(i0, 0, -1):
        if d[i - 1] >= level:
            lo_v = np.interp(level, [d[i], d[i - 1]], [v[i], v[i - 1]]); lo_open = False; break
    for i in range(i0, len(v) - 1):
        if d[i + 1] >= level:
            hi_v = np.interp(level, [d[i], d[i + 1]], [v[i], v[i + 1]]); hi_open = False; break
    return lo_v, hi_v, lo_open or hi_open


if __name__ == "__main__":
    gen, ana = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    fam, gen_thick, thick = gen[0], gen.endswith("thick"), ana == "thick"
    d = np.load(os.path.join("data", gen + ".npz"))
    X, Y, Bs = d["X_test"][:n].astype(float), d["Y_test"][:n], d["B_test"][:n]
    lo, hi = M.bounds(fam, thick)
    rng = np.random.default_rng(12345)
    out = dict(est=[], truth=Y, lo68=[], hi68=[], lo95=[], hi95=[], open68=[],
               open95=[], se=[], improved=[])
    t_all = time.time()
    for i in range(n):
        y, B = X[i], Bs[i]
        th, t = map_start(Y[i], fam, gen_thick, thick)
        starts = [full_start(th, t, fam, y)]
        for _ in range(2):
            tr = S.draw(rng, fam, thick)
            starts.append(full_start(tr["th"], tr["t"], fam, y))
        q, ss, _ = M.fit(V, y, fam, thick, B, starts)
        c = M.linear_part(q, V, y, fam, thick, B)
        th_, a_, t_ = M.unpack(fam, q, thick)
        W = gls.fold_whitener(M.counts(V, fam, th_, a_, c, t_), B=B)
        qf, ssf, rf = M.fit(V, y, fam, thick, B, [q], W=W)
        s2 = ssf / (len(y) - len(lo) - 3)
        se = np.sqrt(np.diag(jac_cov(rf, s2)))
        row = {k: [] for k in ("lo68", "hi68", "lo95", "hi95", "open68", "open95")}
        improved = False
        for j in PARS[fam]:
            pts = profile(qf, ssf, s2, se[j], j, y, fam, thick, B, W, lo, hi)
            if pts[:, 1].min() < ssf - 1e-9:
                improved = True
            m = pts[:, 1].min()
            a68, b68, o68 = interval(pts, m, s2, 1.0)
            a95, b95, o95 = interval(pts, m, s2, 3.84)
            for k, v_ in zip(row, (a68, b68, a95, b95, o68, o95)):
                row[k].append(v_)
        for k in row:
            out[k].append(row[k])
        out["est"].append(qf); out["se"].append(se); out["improved"].append(improved)
        if (i + 1) % 10 == 0:
            print("profile %s %s %d/%d %.0f s" % (gen, ana, i + 1, n, time.time() - t_all))
            sys.stdout.flush()
            np.savez(os.path.join("results", "profile__%s__%s.npz" % (gen, ana)),
                     pars=PARS[fam], **{k: np.array(v) for k, v in out.items()})
    np.savez(os.path.join("results", "profile__%s__%s.npz" % (gen, ana)),
             pars=PARS[fam], **{k: np.array(v) for k, v in out.items()})
