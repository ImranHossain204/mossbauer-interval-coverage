"""
real_thickness.py -- is t identifiable in the real spectra, and how much does
the fixed source width matter?

(1) Source-width sensitivity: thick distribution model refitted for all six
    spectra with source FWHM 0.10, 0.12, 0.15, 0.20 mm/s (AR(p)-GLS,
    covariance from the thick OLS residual at 0.12, held fixed).
(2) Joint t - sigma_B profile for LaFeO3 800 C and La0.75Y0.25FeO3: t fixed on
    a grid, everything else refitted; Delta chi2 (AR-whitened, scale fixed
    at the optimum) and the conditional sigma_B.
Output: results/real_thickness.npy and printed tables.
"""
import numpy as np
from scipy.optimize import least_squares
import models as M
import gls
import simulator as S
from fit_real_week1 import load
from eval_classical import full_start

FAM = "D"


def fit_thick(v, y, B, W, starts):
    return M.fit(v, y, FAM, True, B, starts, W=W)


if __name__ == "__main__":
    data = load()
    rng = np.random.default_rng(97531)
    out = {"source": {}, "profile": {}}
    M.set_source_width(0.12)
    base = {}
    for name, (v, y, B) in data.items():
        starts = []
        for _ in range(6):
            tr = S.draw(rng, FAM, True)
            starts.append(full_start(tr["th"], tr["t"], FAM, y))
        q, ss, _ = M.fit(v, y, FAM, True, B, starts)
        p, _, _, _, W = gls.select_ar(M.residual(q, v, y, FAM, True, B))
        base[name] = (q, W, starts)
    print("source FWHM sensitivity (thick distribution model, AR(p)-GLS)")
    print("%-18s " % "spectrum" + " ".join("%22s" % ("G_src=%.2f" % g) for g in (0.10, 0.12, 0.15, 0.20)))
    for name, (v, y, B) in data.items():
        q0, W, starts = base[name]
        row = []
        for g in (0.10, 0.12, 0.15, 0.20):
            M.set_source_width(g)
            q, ss, _ = fit_thick(v, y, B, W, [q0] + starts[:3])
            row.append((g, q[1], q[2], q[6], ss))
        M.set_source_width(0.12)
        out["source"][name] = row
        ss012 = row[1][4]
        print("%-18s " % name + " ".join("sB %.2f t %.1f dX2 %+5.1f" % (r[2], r[3], r[4] - ss012) for r in row))
    print("\njoint t - sigma_B profile")
    for name in ("LaFeO3_800", "La0.75Y0.25FeO3"):
        v, y, B = data[name]
        q0, W, starts = base[name]
        qb, ssb, rb = fit_thick(v, y, B, W, [q0])
        s2 = ssb / (len(y) - len(qb) - 3)
        lo, hi = M.bounds(FAM, True)
        free = list(range(len(qb) - 1))
        rows = []
        for tval in [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]:
            def res(qf):
                q = np.r_[qf, tval]
                return M.residual(q, v, y, FAM, True, B, W)
            best = None
            for st in (qb[:-1], q0[:-1]):
                r = least_squares(res, np.clip(st, lo[:-1] + 1e-9, hi[:-1] - 1e-9),
                                  bounds=(lo[:-1], hi[:-1]), x_scale="jac", max_nfev=600)
                if best is None or r.cost < best.cost:
                    best = r
            rows.append((tval, best.x[2], (2 * best.cost - ssb) / s2, best.x[5]))
        out["profile"][name] = rows
        print("%s (best t %.2f, sigma_B %.3f)" % (name, qb[6], qb[2]))
        for tv, sb, d2, a in rows:
            print("   t %5.2f  sigma_B %.3f  dchi2 %6.2f  a %.3f" % (tv, sb, d2, a))
    np.save("results/real_thickness.npy", out, allow_pickle=True)
