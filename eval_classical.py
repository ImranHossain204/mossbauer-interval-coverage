"""
eval_classical.py -- least-squares estimates and Jacobian intervals on the
synthetic test sets, under three noise assumptions. analyse() is the fit used
everywhere. Run as a script it starts from the truth, which the paper uses only
to test the starting values (supplementary sections S3 and S4); the published
coverage comes from prior_starts.py, which never uses the truth.

Usage: python3 eval_classical.py <gen> <analysis: thin|thick> <noise: fold|indep> [n]

For each test spectrum:
  starts : truth mapped to the analysis model + 2 prior draws
  OLS    : s^2 = SS / (n - k - 3),  cov = s^2 (J^T J)^-1
  AR     : AR(p) by BIC on the OLS residual, refit, profiled scale
  FOLD   : exact fold covariance from the fitted OLS curve, refit;
           cov with known scale (oracle) and with profiled scale
Output: results/<gen>__<analysis>__<noise>.npz
"""
import os, sys, time
import numpy as np

import models as M
import gls
import fold as FD
import simulator as S

V = S.V
N_LIN = 3


def map_start(truth_q, fam, gen_thick, ana_thick):
    k = len(M.NAMES[fam])
    th = np.array(truth_q[:k], float)
    gi = [j for j, n in enumerate(M.NAMES[fam]) if n in ("gamma", "g1", "g2")]
    if gen_thick and not ana_thick:
        th[gi] = th[gi] + 0.15
    if ana_thick and not gen_thick:
        th[gi] = np.maximum(th[gi] - 0.15, 0.10)
    t = 2.0 if ana_thick else None
    return th, t


def full_start(th, t, fam, y):
    """Add amplitude a from the observed depth."""
    depth = max(-np.min(y) / 100.0, 0.003)
    a = min(depth / max(M.shape(V, fam, th, t).max(), 1e-3), 0.45)
    return np.r_[th, a] if t is None else np.r_[th, a, t]


def jac_cov(res, scale2):
    J = res.jac
    try:
        C = np.linalg.inv(J.T @ J) * scale2
    except np.linalg.LinAlgError:
        C = np.full((J.shape[1], J.shape[1]), np.nan)
    return C


def at_bound(q, lo, hi):
    return bool(np.any(np.isclose(q, lo, rtol=0, atol=1e-6 * (hi - lo)) |
                       np.isclose(q, hi, rtol=0, atol=1e-6 * (hi - lo))))


def canon(fam, q, se):
    """Site 1 = higher field, for estimates and their SEs together."""
    q, se = np.array(q, float), np.array(se, float)
    if fam == "T" and q[1] < q[5]:
        for v_ in (q, se):
            a_, b_ = v_[0:4].copy(), v_[4:8].copy()
            v_[0:4], v_[4:8] = b_, a_
        q[8] = 1.0 - q[8]
    return q, se


def analyse(y, B, truth_q, fam, gen_thick, ana_thick, rng, use_truth=True, n_random=2):
    lo, hi = M.bounds(fam, ana_thick)
    th, t = map_start(truth_q, fam, gen_thick, ana_thick)
    starts = [full_start(th, t, fam, y)] if use_truth else []
    for _ in range(n_random):
        tr = S.draw(rng, fam, ana_thick)
        starts.append(full_start(tr["th"], tr["t"], fam, y))
    n, kq = len(y), len(lo)
    out = {}
    # OLS
    q, ss, r = M.fit(V, y, fam, ana_thick, B, starts)
    resid = M.residual(q, V, y, fam, ana_thick, B)
    s2 = ss / (n - kq - N_LIN)
    out["ols"] = (q, np.sqrt(np.diag(jac_cov(r, s2))), at_bound(q, lo, hi))
    lag = gls.lag1(resid)
    # AR(p)-GLS
    p, bic, phi, rho, W = gls.select_ar(resid)
    qa, ssa, ra = M.fit(V, y, fam, ana_thick, B, [q], W=W)
    s2a = ssa / (n - kq - N_LIN)
    out["ar"] = (qa, np.sqrt(np.diag(jac_cov(ra, s2a))), at_bound(qa, lo, hi))
    # exact fold covariance (plug-in from the OLS curve)
    c = M.linear_part(q, V, y, fam, ana_thick, B)
    th_, a_, t_ = M.unpack(fam, q, ana_thick)
    F_fit = M.counts(V, fam, th_, a_, c, t_)
    Wf = gls.fold_whitener(F_fit, B=B)
    qf, ssf, rf = M.fit(V, y, fam, ana_thick, B, [q], W=Wf)
    out["fold_known"] = (qf, np.sqrt(np.diag(jac_cov(rf, 1.0))), at_bound(qf, lo, hi))
    s2f = ssf / (n - kq - N_LIN)
    out["fold_prof"] = (qf, np.sqrt(np.diag(jac_cov(rf, s2f))), at_bound(qf, lo, hi))
    extra = dict(p=p, lag1=lag, chi2_fold=ssf, s2_ols=s2, s2_fold=s2f)
    return out, extra


if __name__ == "__main__":
    gen, ana, noise = sys.argv[1], sys.argv[2], sys.argv[3]
    nmax = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    fam, gen_thick, ana_thick = gen[0], gen.endswith("thick"), ana == "thick"
    d = np.load(os.path.join("data", gen + ".npz"))
    X = d["X_test" if noise == "fold" else "X_test_indep"][:nmax]
    Y, Bs = d["Y_test"][:nmax], d["B_test"][:nmax]
    rng = np.random.default_rng(12345)
    os.makedirs("results", exist_ok=True)
    tag = os.environ.get("MOSS_TAG", "")
    notruth = os.environ.get("MOSS_NOTRUTH") == "1"
    out_path = os.path.join("results", "%s%s__%s__%s.npz" % (tag, gen, ana, noise))
    rec = {k: [] for k in ("est", "se", "bound", "p", "lag1", "chi2_fold",
                           "s2_ols", "s2_fold", "sec")}
    methods = ["ols", "ar", "fold_known", "fold_prof"]
    t_all = time.time()
    for i in range(len(X)):
        t0 = time.time()
        o, ex = analyse(X[i].astype(float), Bs[i], Y[i], fam, gen_thick, ana_thick, rng,
                        use_truth=not notruth, n_random=6 if notruth else 2)
        cq = [canon(fam, o[m][0], o[m][1]) for m in methods]
        rec["est"].append([c[0] for c in cq])
        rec["se"].append([c[1] for c in cq])
        rec["bound"].append([o[m][2] for m in methods])
        for k in ("p", "lag1", "chi2_fold", "s2_ols", "s2_fold"):
            rec[k].append(ex[k])
        rec["sec"].append(time.time() - t0)
        if (i + 1) % 25 == 0:
            print("%s %s %s: %d/%d  %.0f s" % (gen, ana, noise, i + 1, len(X),
                                               time.time() - t_all))
            sys.stdout.flush()
            np.savez(out_path, methods=methods, truth=Y[:i + 1],
                     **{k: np.array(v) for k, v in rec.items()})
    np.savez(out_path, methods=methods, truth=Y,
             **{k: np.array(v) for k, v in rec.items()})
