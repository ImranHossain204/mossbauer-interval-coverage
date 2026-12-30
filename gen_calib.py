"""
gen_calib.py -- separate calibration sets (fresh seeds, never used for
testing) in the eval_classical.py input format.

Usage: python3 gen_calib.py <T_calib_thin|T_calib_thick> <n>
Writes data/<name>.npz with X_test, Y_test, B_test (folded noise).
"""
import sys
import numpy as np
from multiprocessing import Pool
import simulator as S


def one(args):
    fam, thick, seed = args
    rng = np.random.default_rng(seed)
    tr = S.draw(rng, fam, thick)
    return S.simulate(rng, tr, "fold").astype(np.float32), S.target(tr), tr["B"]


if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2])
    fam, thick = name[0], name.endswith("thick")
    base = 9 * 10 ** 7 + (10 ** 6 if thick else 0)
    with Pool(2) as p:
        res = p.map(one, [(fam, thick, base + i) for i in range(n)], chunksize=100)
    np.savez_compressed("data/%s.npz" % name, X_test=np.stack([r[0] for r in res]),
                        Y_test=np.stack([r[1] for r in res]),
                        B_test=np.array([r[2] for r in res]))
    print(name, n)
