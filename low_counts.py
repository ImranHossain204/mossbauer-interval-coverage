"""
low_counts.py -- the test spectra again at a lower count level (section 3.6).

Each spectrum keeps the parameters of the main test set (first 200 seeds of
prior_starts.py): hyperfine parameters, thickness, amplitude and baseline shape. Only
the baseline level changes. Its logarithm is mapped linearly from the range
2.5e5-3.5e6 to 5e4-2.5e5, so that the order of the spectra by count level is kept. The
counts are drawn afresh. All fits start from six random draws, as in the main test.

Distribution sets are fitted with the thin and the thick model, and the two are
compared as in bic_common.py: one fold covariance for both, evaluated at the curve of
the thick OLS fit, with its scale known.

Usage: python low_counts.py D_thick D_thin T_thin
Output: results/low_counts__<generator>.npz (est, se, chi2: columns as in prior_starts.py)
"""
import sys
import time
import numpy as np
from multiprocessing import Pool

import eval_classical as EC
import gls
import models as M
import prior_starts as PS
import simulator as S

V = S.V
N = 200
HIGH, LOW = np.log10([2.5e5, 3.5e6]), np.log10([5e4, 2.5e5])


def one(job):
    gen, i = job
    fam, thick = gen[0], gen.endswith("thick")
    seed = PS.SETS["%s__%s" % (gen, "thick" if thick else "thin")][3] + i
    tr = S.draw(np.random.default_rng(seed), fam, thick)
    u = (np.log10(tr["B"]) - HIGH[0]) / (HIGH[1] - HIGH[0])
    B = 10 ** (LOW[0] + u * (LOW[1] - LOW[0]))
    low = dict(tr, B=B, c=tr["c"] * B / tr["B"])
    y = S.simulate(np.random.default_rng([555, seed]), low)
    truth = S.target(low)
    row = dict(truth=truth, B=B, B_main=tr["B"])
    q = {}
    for ana in ((False, True) if fam == "D" else (thick,)):
        o, ex = EC.analyse(y, B, truth, fam, thick, ana, np.random.default_rng([777, seed]),
                           use_truth=False, n_random=6)
        c = [EC.canon(fam, o[m][0], o[m][1]) for m in PS.METHODS]
        tag = "thick" if ana else "thin"
        row["est_" + tag] = np.array([x[0] for x in c]); row["se_" + tag] = np.array([x[1] for x in c])
        q[tag] = o["ols"][0]
    if fam == "D":
        c = M.linear_part(q["thick"], V, y, fam, True, B)
        th, a, t = M.unpack(fam, q["thick"], True)
        W = gls.fold_whitener(M.counts(V, fam, th, a, c, t), B=B)
        row["chi2_thin"] = M.fit(V, y, fam, False, B, [q["thin"]], W=W)[1]
        row["chi2_thick"] = M.fit(V, y, fam, True, B, [q["thick"]], W=W)[1]
        row["dbic"] = row["chi2_thin"] - row["chi2_thick"] - np.log(len(y))
    return row


if __name__ == "__main__":
    for gen in sys.argv[1:] or ("D_thick", "D_thin", "T_thin"):
        t0 = time.time()
        with Pool(2) as pool:
            r = pool.map(one, [(gen, i) for i in range(N)], chunksize=4)
        np.savez("results/low_counts__%s.npz" % gen, methods=PS.METHODS,
                 **{k: np.array([x[k] for x in r]) for k in r[0]})
        msg = ""
        if "dbic" in r[0]:
            d = np.array([x["dbic"] for x in r]); msg = "dBIC > 0: %d, > 6: %d" % ((d > 0).sum(), (d > 6).sum())
        print(gen, len(r), "%.0f s" % (time.time() - t0), msg, flush=True)
