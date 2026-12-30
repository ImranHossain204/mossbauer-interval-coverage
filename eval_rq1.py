"""
eval_rq1.py -- RQ1: does a network start reach the global least-squares
minimum more cheaply than random multi-start?

Usage: python3 eval_rq1.py <gen> [n] [K]
Matched analysis (thin data -> thin model, thick -> thick), folded noise,
AR(p)-GLS not needed here (the optimum location question is the same
under OLS). For each test spectrum:
  - K random starts from the prior (simulator.draw), each run to convergence
  - one start at the deep-ensemble mean of the five networks
  - one start at the truth (reference only)
Reference optimum = lowest cost of all. Success: delta chi2 =
(SS - SS_best) / s2_best < 0.1. Records SS and function evaluations.
Output: results/rq1__<gen>.npz
"""
import os, sys, time
import numpy as np

import models as M
import nets
import simulator as S
from eval_classical import full_start, map_start

V = S.V


def run(y, B, fam, thick, q0):
    lo, hi = M.bounds(fam, thick)
    q0 = np.clip(q0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
    from scipy.optimize import least_squares
    r = least_squares(M.residual, q0, bounds=(lo, hi), x_scale="jac",
                      args=(V, y, fam, thick, B), max_nfev=600)
    # trf does not count the finite-difference Jacobian calls in nfev
    return 2 * r.cost, r.nfev + r.njev * len(q0), r.x


if __name__ == "__main__":
    gen = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    fam, thick = gen[0], gen.endswith("thick")
    d = np.load(os.path.join("data", gen + ".npz"))
    X, Y, Bs = d["X_test"][:n].astype(float), d["Y_test"][:n], d["B_test"][:n]
    members = [nets.load(os.path.join("models_w2", "%s_m%d.pt" % (gen, m)))
               for m in range(5)]
    mu = nets.ensemble(members, nets.prep(X))["deep"][0]
    k = len(M.NAMES[fam])
    rng = np.random.default_rng(777)
    rec = dict(ss_rand=[], nfev_rand=[], ss_nn=[], nfev_nn=[], ss_truth=[], s2=[])
    t_all = time.time()
    for i in range(n):
        y, B = X[i], Bs[i]
        ss_r, nf_r = [], []
        for _ in range(K):
            tr = S.draw(rng, fam, thick)
            s, nf, _ = run(y, B, fam, thick, full_start(tr["th"], tr["t"], fam, y))
            ss_r.append(s); nf_r.append(nf)
        th_nn = mu[i, :k]; t_nn = mu[i, k] if thick else None
        s_nn, nf_nn, _ = run(y, B, fam, thick, full_start(th_nn, t_nn, fam, y))
        th_t, t_t = map_start(Y[i], fam, thick, thick)
        s_t, _, _ = run(y, B, fam, thick, full_start(th_t, t_t, fam, y))
        best = min(min(ss_r), s_nn, s_t)
        rec["ss_rand"].append(ss_r); rec["nfev_rand"].append(nf_r)
        rec["ss_nn"].append(s_nn); rec["nfev_nn"].append(nf_nn)
        rec["ss_truth"].append(s_t)
        rec["s2"].append(best / (len(y) - len(M.bounds(fam, thick)[0]) - 3))
        if (i + 1) % 20 == 0:
            print("rq1 %s %d/%d %.0f s" % (gen, i + 1, n, time.time() - t_all)); sys.stdout.flush()
            np.savez(os.path.join("results", "rq1__%s.npz" % gen),
                     **{a: np.array(b) for a, b in rec.items()})
    np.savez(os.path.join("results", "rq1__%s.npz" % gen),
             **{a: np.array(b) for a, b in rec.items()})
