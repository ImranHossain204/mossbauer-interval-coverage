"""
real_week2.py -- classical analysis of the real non-Dy spectra with the
pipeline of the paper (table 5, supplementary table S11).

Spectra: LaFeO3 600, 800, 1000 (archived; = archived "1200"), raw
"LFO 1200.txt" folded here, La0.875Y0.125, La0.75Y0.25.
For family D and T, absorber thin and thick:
  - best of several starts (OLS), then
  - common AR(p) covariance (selected on the thick-model OLS residual of
    the same family, held fixed for thin and thick, as in the companion Physica B manuscript) and
    AR(p)-GLS refit; Jacobian SE with profiled scale; exact profiled
    log-likelihood -> BIC
  - exact fold covariance (profiled scale) refit, Jacobian SE, chi2/dof
Output: results/real_week2.npy (list of dicts) and a printed table.
"""
import numpy as np
import models as M
import gls
import simulator as S
from fit_real_week1 import load
from eval_classical import canon, full_start, jac_cov

N_LIN = 3


def starts(fam, thick, y, rng, k=6):
    out = []
    for _ in range(k):
        tr = S.draw(rng, fam, thick)
        out.append(full_start(tr["th"], tr["t"], fam, y))
    return out


if __name__ == "__main__":
    data = load()
    rng = np.random.default_rng(2026)
    rows = []
    for name, (v, y, B) in data.items():
        for fam in ("D", "T"):
            fits = {}
            for thick in (True, False):           # thick first: its residual sets the AR
                q, ss, _ = M.fit(v, y, fam, thick, B, starts(fam, thick, y, rng))
                fits[thick] = q
            r_thick = M.residual(fits[True], v, y, fam, True, B)
            p, bic_ar, phi, rho, W = gls.select_ar(r_thick)
            for thick in (False, True):
                lo, hi = M.bounds(fam, thick)
                k = len(lo) + N_LIN
                qa, ssa, ra = M.fit(v, y, fam, thick, B, [fits[thick]], W=W)
                # exact likelihood at the optimum, scale profiled; ssa is the weighted
                # sum of squares with the background solved under the same covariance
                n = len(y)
                ll = -0.5 * (n * np.log(2 * np.pi * ssa / n) + n + W.logdet)
                se_a = np.sqrt(np.diag(jac_cov(ra, ssa / (n - k))))
                ca = M.linear_part(qa, v, y, fam, thick, B, W=W)
                res = y + 100.0 - M.design(v, fam, qa, thick, B) @ ca        # data - fit, percent
                assert abs(np.sum(W(res) ** 2) / ssa - 1) < 1e-8
                qc, sc = canon(fam, qa, se_a)
                c = M.linear_part(fits[thick], v, y, fam, thick, B)
                th_, a_, t_ = M.unpack(fam, fits[thick], thick)
                Wf = gls.fold_whitener(M.counts(v, fam, th_, a_, c, t_), B=B)
                qf, ssf, rf = M.fit(v, y, fam, thick, B, [fits[thick]], W=Wf)
                qfc, sfc = canon(fam, qf, np.sqrt(np.diag(jac_cov(rf, ssf / (len(y) - k)))))
                rows.append(dict(name=name, fam=fam, thick=thick, p=p,
                                 q_ar=qc, se_ar=sc, q_ar_raw=qa, c_ar=ca, res_ar=res, ss_ar=ssa,
                                 bic_ar=-2 * ll + (k + p) * np.log(len(y)),
                                 q_fold=qfc, se_fold=sfc,
                                 chi2dof_fold=ssf / (len(y) - k)))
        print(name, "done", flush=True)
    np.save("results/real_week2.npy", rows, allow_pickle=True)

    names = {"D": ["delta", "B0", "sB"], "T": ["d1", "B1", "B2", "f2"]}
    idx = {"D": [0, 1, 2], "T": [0, 1, 5, 8]}
    for fam in ("D", "T"):
        print("\nfamily", fam, "(AR(p)-GLS estimates +- Jacobian SE; dBIC = BIC_thin - BIC_thick)")
        for name in data:
            rr = {r["thick"]: r for r in rows if r["name"] == name and r["fam"] == fam}
            dbic = rr[False]["bic_ar"] - rr[True]["bic_ar"]
            for thick in (False, True):
                r = rr[thick]
                tt = (" t=%.2f" % r["q_ar"][len(M.NAMES[fam]) + 1]) if thick else ""
                print("  %-18s %-5s AR(%d) %s%s  fold chi2/dof %.2f%s"
                      % (name, "thick" if thick else "thin", r["p"],
                         " ".join("%s %.3f±%.3f" % (n_, r["q_ar"][j], r["se_ar"][j])
                                  for n_, j in zip(names[fam], idx[fam])),
                         tt, r["chi2dof_fold"],
                         ("   dBIC %+.1f" % dbic) if thick else ""))
