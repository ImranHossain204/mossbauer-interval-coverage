"""
make_datasets.py -- training / validation / test sets for the ML paper.

Four generators: D-thin, D-thick, T-thin, T-thick (simulator.py priors),
all with folded noise. The test set is also stored with "indep" noise
(same truths, independent noise of equal variance) for the noise axis of
the misspecification matrix.

Output: data/<gen>.npz with
  X_train, Y_train, X_val, Y_val, X_test, X_test_indep, Y_test,
  B_* (header baselines), C_* (background coefficients, counts)
Y columns: family parameters, a, (t for thick).
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

import simulator as S

N = dict(train=24000, val=2000, test=600)
GENS = [("D", False), ("D", True), ("T", False), ("T", True)]


def one(args):
    fam, thick, seed, both = args
    rng = np.random.default_rng(seed)
    tr = S.draw(rng, fam, thick)
    y = S.simulate(rng, tr, "fold").astype(np.float32)
    yi = S.simulate(rng, tr, "indep").astype(np.float32) if both else None
    return y, yi, S.target(tr), tr["B"], tr["c"]


def build(fam, thick, base_seed, pool):
    out = {}
    for split, n in N.items():
        seeds = base_seed + {"train": 0, "val": 10 ** 6, "test": 2 * 10 ** 6}[split] + np.arange(n)
        res = pool.map(one, [(fam, thick, int(s), split == "test") for s in seeds],
                       chunksize=200)
        out["X_" + split] = np.stack([r[0] for r in res])
        out["Y_" + split] = np.stack([r[2] for r in res])
        out["B_" + split] = np.array([r[3] for r in res])
        out["C_" + split] = np.stack([r[4] for r in res])
        if split == "test":
            out["X_test_indep"] = np.stack([r[1] for r in res])
    return out


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    with Pool(2) as pool:
        only = sys.argv[1:]
        for g, (fam, thick) in enumerate(GENS):
            name = fam + ("_thick" if thick else "_thin")
            if only and name not in only:
                continue
            d = build(fam, thick, 10 ** 7 * (g + 1), pool)
            np.savez_compressed(os.path.join("data", name + ".npz"), **d)
            print(name, {k: v.shape for k, v in d.items() if k.startswith("X")})
            sys.stdout.flush()
