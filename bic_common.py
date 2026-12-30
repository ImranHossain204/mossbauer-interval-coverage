"""
bic_common.py -- thin-vs-thick model selection with an identical likelihood.

Usage: python3 bic_common.py <gen: D_thick|D_thin> [n]

For each saved test spectrum (folded noise):
  1. thin and thick OLS fits, best of 6 prior draws each (no truth seeding)
  2. ONE covariance for both: the exact fold covariance evaluated at the
     thick model's OLS curve, scale known (Poisson)
  3. both models refitted under that covariance
  4. -2 ln L = chi2_w + log det(Sigma) + n ln(2 pi); the log-det term is the
     same for both models, so
        dBIC = BIC_thin - BIC_thick = chi2_w(thin) - chi2_w(thick) - ln(n)
     (thick has one extra parameter, t; both have 3 linear background terms)
Same observations, same covariance, same likelihood, parameter counts
k_thin = 5 + 1 + 3, k_thick = k_thin + 1.
Output: results/bic_common__<gen>.npz (dbic, truth t, baseline B).
"""
import os, sys
import numpy as np
import models as M
import gls
import simulator as S
from eval_classical import full_start

V = S.V


def best_fit(y, B, fam, thick, rng, W=None, starts=None):
    if starts is None:
        starts = []
        for _ in range(6):
            tr = S.draw(rng, fam, thick)
            starts.append(full_start(tr["th"], tr["t"], fam, y))
    return M.fit(V, y, fam, thick, B, starts, W=W)


if __name__ == "__main__":
    gen = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    fam = gen[0]
    d = np.load("data/%s.npz" % gen)
    X, Y, Bs = d["X_test"][:n].astype(float), d["Y_test"][:n], d["B_test"][:n]
    rng = np.random.default_rng(2468)
    out = dict(dbic=[], chi2_thin=[], chi2_thick=[])
    for i in range(n):
        y, B = X[i], Bs[i]
        q_thin, _, _ = best_fit(y, B, fam, False, rng)
        q_thick, _, _ = best_fit(y, B, fam, True, rng)
        c = M.linear_part(q_thick, V, y, fam, True, B)
        th, a, t = M.unpack(fam, q_thick, True)
        W = gls.fold_whitener(M.counts(V, fam, th, a, c, t), B=B)
        _, c2_thin, _ = M.fit(V, y, fam, False, B, [q_thin], W=W)
        _, c2_thick, _ = M.fit(V, y, fam, True, B, [q_thick], W=W)
        out["chi2_thin"].append(c2_thin); out["chi2_thick"].append(c2_thick)
        out["dbic"].append(c2_thin - c2_thick - np.log(len(y)))
        if (i + 1) % 25 == 0:
            print(gen, i + 1, flush=True)
    dbic = np.array(out["dbic"])
    np.savez("results/bic_common__%s.npz" % gen, t=Y[:, -1] if gen.endswith("thick") else np.zeros(n),
             B=Bs, **{k: np.array(v) for k, v in out.items()})
    print("%s: P(dBIC>0) %.2f  P(dBIC>6) %.2f  median %.1f" % (gen, np.mean(dbic > 0), np.mean(dbic > 6), np.median(dbic)))
