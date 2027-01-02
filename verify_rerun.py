"""
verify_rerun.py -- independent re-run of the headline numbers with fresh
seeds and freshly simulated spectra (no saved datasets, no saved results).

Usage: python3 verify_rerun.py <cell> [n]
  cell: Dthin_thin | Dthick_thin | Dthick_thick | Tthin_thin
Prints coverage (68/95), bias for each target and method, plus the
thin-vs-thick dBIC detection rate when run for Dthick_thick (it fits both). Here
each model is weighted with the covariance of its own OLS curve, which differs from
the common covariance of bic_common.py and low_counts.py, so this rate is not used in
the paper.
MOSS_NOTRUTH=1 fits the same spectra from six prior draws instead of the truth
and two draws. That makes no difference for the distribution model (see
tables/numbers_in_text.txt), so it is needed for the two-site cell only.
"""
import os
import sys
import numpy as np
import simulator as S
import models as M
from eval_classical import analyse, canon
from report_rq import TARGETS

cell = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
gen, ana = cell.split("_")
fam, gthick, athick = gen[0], gen.endswith("thick"), ana == "thick"
rng = np.random.default_rng(int.from_bytes(cell.encode(), "little") % (2 ** 32) + 7)
methods = ["ols", "ar", "fold_known", "fold_prof"]
notruth = os.environ.get("MOSS_NOTRUTH") == "1"
rng_starts = np.random.default_rng([777, n])
E = {m: [] for m in methods}; SE = {m: [] for m in methods}; T = []; dbic = []
for i in range(n):
    tr = S.draw(rng, fam, gthick)
    y = S.simulate(rng, tr)
    q = S.target(tr); T.append(q)
    if notruth:
        for _ in range(2):                   # keeps the spectra of the default mode
            S.draw(rng, fam, athick)
        o, ex = analyse(y, tr["B"], q, fam, gthick, athick, rng_starts, use_truth=False, n_random=6)
    else:
        o, ex = analyse(y, tr["B"], q, fam, gthick, athick, rng)
    for m in methods:
        a, b = canon(fam, o[m][0], o[m][1]); E[m].append(a); SE[m].append(b)
    if cell == "Dthick_thick":
        o2, ex2 = analyse(y, tr["B"], q, fam, gthick, False, rng)
        dbic.append(ex2["chi2_fold"] - ex["chi2_fold"] - np.log(512))
    if (i + 1) % 50 == 0:
        print(cell, i + 1, flush=True)
T = np.array(T)
for m in methods:
    e, s = np.array(E[m]), np.array(SE[m])
    line = []
    for nm, j in TARGETS[fam]:
        z = np.abs(e[:, j] - T[:, j]) / s[:, j]
        line.append("%s %.2f/%.2f b%+.4f" % (nm, np.mean(z < 1), np.mean(z < 1.96), np.mean(e[:, j] - T[:, j])))
    print("%-12s %-10s %s" % (cell, m, " | ".join(line)))
if dbic:
    dbic = np.array(dbic)
    print("Dthick: P(dBIC>0) %.2f  P(>6) %.2f" % (np.mean(dbic > 0), np.mean(dbic > 6)))
