"""
edge_check.py -- which rule did the archive use for the first folded channel, and
does it matter? (section 2.1, supplementary section S1)

  python edge_check.py archive      archived minus recomputed counts in channel 0
  python edge_check.py coverage [set ...]  the test sets of the paper, folded by both rules
                                    from the same raw counts and fitted from the same
                                    starts; the periodic fold also without channel 0
Output: results/edge_archive.npz, results/edge__<set>.npz (est, se, truth; columns
clamp, periodic, omitted; fold covariance with estimated scale; ols and ols_se
hold the OLS fits for clamp and periodic)
"""
import sys
import numpy as np
from multiprocessing import Pool

import eval_classical as EC
import fold as FD
import gls
import models as M
import prior_starts as PS
import simulator as S
from paths import spec

PAIRS = {"LaFeO3_600": "LF0 600.txt", "LaFeO3_800": "LEO 800.txt",
         "La0.875Dy0.125FeO3": "La0.875Dy0.125FeO3.txt", "La0.75Dy0.25FeO3": "La0.75Dy0.25FeO3.txt",
         "La0.625Dy0.375FeO3": "La0.625Dy0.375FCO3.txt", "La0.5Dy0.5FeO3": "La0.5Dy0.5FCO3.txt",
         "La0.875Y0.125FeO3": "La0.875Y0.125FCO3.txt", "La0.75Y0.25FeO3": "La0.75Y0.25FCO3.txt"}


def archive():
    from read_real import read_spectrum
    rows = []
    for name, f in PAIRS.items():
        r = np.loadtxt(spec(name, f)); ex = spec(name, "ex.txt")
        y = read_spectrum(ex)[1]; B = float(open(ex, encoding="latin-1").read().split()[12])
        d = []
        for FD.EDGE in ("clamp", "periodic"):
            d.append(B * (1 + y / 100) - FD.fold(r, 512.11))
        sd = np.sqrt(0.5242 * B)
        rows.append([d[0][0], d[1][0], np.abs(d[1][1:]).max(), 5e-6 * B, d[1].std() / sd])
        print("%-20s channel 0: clamp %+8.2f, periodic %+7.2f; other channels at most %.2f; half a rounding step %.2f; "
              "SD of all differences %.4f Poisson SD" % ((name,) + tuple(rows[-1])))
    FD.EDGE = "clamp"
    np.savez("results/edge_archive.npz", names=list(PAIRS), rows=np.array(rows),
             columns=["clamp_ch0", "periodic_ch0", "periodic_max_other", "half_rounding", "sd_periodic"])


def one(a):
    fam, thick, seed = a
    rng = np.random.default_rng(seed)
    tr = S.draw(rng, fam, thick)
    r = rng.poisson(np.clip(0.5 * S.expected(tr, FD.raw_velocities()), 0, None)).astype(float)
    B, est, se, ols, ols_se = tr["B"], [], [], [], []
    k = len(M.bounds(fam, thick)[0]) + 3
    for FD.EDGE in ("clamp", "periodic"):
        y = (100 * (FD.fold(r) / B - 1)).astype(np.float32).astype(float)
        o, _ = EC.analyse(y, B, S.target(tr), fam, thick, thick, np.random.default_rng([777, seed]), use_truth=False, n_random=6)
        q, s = EC.canon(fam, *o["fold_prof"][:2]); est.append(q); se.append(s)
        q, s = EC.canon(fam, *o["ols"][:2]); ols.append(q); ols_se.append(s)
    q0 = o["fold_prof"][0]
    th, amp, t = M.unpack(fam, q0, thick)
    C = gls.fold_cov(M.counts(S.V, fam, th, amp, M.linear_part(q0, S.V, y, fam, thick, B), t)) * (100 / B) ** 2
    C[0, 0] *= 1e10                                  # channel 0 carries no weight
    q, ss, res = M.fit(S.V, y, fam, thick, B, [q0], W=gls.Whitener(C, True))
    q, s = EC.canon(fam, q, np.sqrt(np.diag(EC.jac_cov(res, ss / (511 - k))))); est.append(q); se.append(s)
    FD.EDGE = "clamp"
    return np.array(est), np.array(se), np.array(ols), np.array(ols_se), S.target(tr)


if __name__ == "__main__":
    if "archive" in sys.argv:
        archive()
    if "coverage" in sys.argv:
        sets = ("T_thin__thin", "D_thin__thin", "T_thick__thick", "D_thick__thick")
        for name in [a for a in sys.argv[1:] if a in sets] or sets:
            fam, thick, _, base, n, _ = PS.SETS[name]
            with Pool(2) as pool:
                r = pool.map(one, [(fam, thick, base + i) for i in range(n)], chunksize=4)
            np.savez("results/edge__%s.npz" % name, methods=["clamp", "periodic", "omitted"],
                     **{k: np.array([x[i] for x in r]) for i, k in enumerate(("est", "se", "ols", "ols_se", "truth"))})
            print(name, n, flush=True)
