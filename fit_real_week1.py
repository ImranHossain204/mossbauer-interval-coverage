"""
fit_real_week1.py -- fit the paper's model families to the non-Dy spectra
to (i) check models.py / gls.py on real data and (ii) set simulation
priors. Dy spectra are not fitted here (they are analysed in the companion Physica B manuscript).

Spectra: LaFeO3 600, 800, 1000 (archived; the archived "1200" file is the
same counts re-folded, see provenance_check.py), the raw "LFO 1200.txt"
folded here, and the two Y controls.

For each family (D, T) and absorber (thin, thick): OLS fit (multi-start),
then AR(p)-GLS: order by BIC on the OLS residual, refit with that
covariance held fixed (one iteration, as a first pass).
"""
import os, sys, time
import numpy as np

import models as M
import gls
import fold as FD
from read_real import read_spectrum
from priors import SOURCES
from paths import spec

P = dict(SOURCES)


def load():
    out = {}
    for n in ["LaFeO3_600", "LaFeO3_800", "LaFeO3_1000",
              "La0.875Y0.125FeO3", "La0.75Y0.25FeO3"]:
        f = os.path.join(P[n], "ex.txt")
        v, y, _ = read_spectrum(f)
        B = float(open(f, encoding="latin-1").read().split()[12])
        out[n] = (v, y, B)
    raw = np.loadtxt(spec("LaFeO3_1200", "LFO 1200.txt"))
    F = FD.fold(raw, 512.11)
    B = float(np.percentile(F, 97))
    out["LFO1200_raw"] = (FD.k_to_v(np.arange(512)), 100 * (F / B - 1), B)
    return out


def starts(fam, thick):
    S = []
    for a in (0.08, 0.2):
        if fam == "D":
            for sB in (0.5, 1.2):
                th = [0.37, 51.5, sB, -0.03, 0.30 if not thick else 0.2]
                S.append(th + [a] + ([6.0] if thick else []))
        else:
            for B2, f2 in ((49.5, 0.15), (47.0, 0.3)):
                th = [0.37, 52.0, -0.03, 0.30 if not thick else 0.2,
                      0.35, B2, -0.03, 0.45 if not thick else 0.35, f2]
                S.append(th + [a] + ([6.0] if thick else []))
    if thick:
        S = [s[:-2] + [s[-2] * 0.4, s[-1]] for s in S]   # thick: smaller a
    return [np.array(s) for s in S]


if __name__ == "__main__":
    data = load()
    rows = []
    for name, (v, y, B) in data.items():
        for fam in ("D", "T"):
            for thick in (False, True):
                t0 = time.time()
                q, ss, _ = M.fit(v, y, fam, thick, B, starts(fam, thick))
                r = M.residual(q, v, y, fam, thick, B)
                p, bic, phi, rho, W = gls.select_ar(r)
                qg, _, _ = M.fit(v, y, fam, thick, B, [q], W=W)
                rg = M.residual(qg, v, y, fam, thick, B)       # unwhitened
                llg = W.loglik(M.residual(qg, v, y, fam, thick, B, W=None))
                q, qg = M.canonical(fam, q), M.canonical(fam, qg)
                rows.append(dict(name=name, fam=fam, thick=thick, q=q, qg=qg,
                                 ss=ss, p=p, lag1=gls.lag1(r), llg=llg,
                                 sec=time.time() - t0))
                names = M.NAMES[fam] + ["a"] + (["t"] if thick else [])
                print("%-18s %s %-5s  SS %.4f  AR(%d) lag1 %.2f  %4.0fs"
                      % (name, fam, "thick" if thick else "thin", ss, p,
                         gls.lag1(r), time.time() - t0))
                print("    OLS: " + " ".join("%s=%.3f" % (k, x) for k, x in zip(names, q)))
                print("    GLS: " + " ".join("%s=%.3f" % (k, x) for k, x in zip(names, qg)))
                sys.stdout.flush()
    np.save("week1_real_fits.npy", rows, allow_pickle=True)
