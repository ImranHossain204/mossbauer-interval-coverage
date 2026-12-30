"""
report_rq1.py -- success probability and cost: network start vs random
multi-start (results/rq1__<gen>.npz).
Success: (SS - SS_best) / s2 < 0.1. Cost = residual evaluations including
finite-difference Jacobians (older D_thin file: nfev only).
"""
import glob, os
import numpy as np

if __name__ == "__main__":
    for f in sorted(glob.glob("results/rq1__*.npz")):
        d = np.load(f)
        ssr, nfr = d["ss_rand"], d["nfev_rand"]
        best = np.minimum(np.minimum(ssr.min(1), d["ss_nn"]), d["ss_truth"])
        s2 = d["s2"]
        ok_r = (ssr - best[:, None]) / s2[:, None] < 0.1
        ok_nn = (d["ss_nn"] - best) / s2 < 0.1
        ok_any = ok_r.any(1)
        K = ssr.shape[1]
        p1 = ok_r.mean()
        print("%s (n=%d, K=%d)" % (os.path.basename(f)[5:-4], len(best), K))
        print("  single random start success %.2f, mean nfev %.0f" % (p1, nfr.mean()))
        for k in (2, 4, 8):
            if k <= K:
                print("  best of %d random starts      %.2f, nfev %.0f" % (k, ok_r[:, :k].any(1).mean(), nfr[:, :k].sum(1).mean()))
        print("  network start                 %.2f, mean nfev %.0f" % (ok_nn.mean(), d["nfev_nn"].mean()))
        print("  K random starts missed the optimum found by the network: %.2f" % np.mean(~ok_any & ok_nn))
