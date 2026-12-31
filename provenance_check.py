"""
provenance_check.py -- are any two archived folded spectra the same
measurement?

Folding conserves counts, so two folds of the same raw counts have the same
total. Re-folding the same raw counts at a different fold point only
re-weights the linear interpolation; the difference is then pure
re-interpolation noise with standard deviation

    sd = |w_a - w_b| * sqrt(2 lam) * sqrt(2)

(lam = raw counts per channel, two halves) and negative lag-1 correlation.
Independent measurements at the same count level would instead differ by about
sqrt((g_a + g_b) F), where g = w^2 + (1 - w)^2 is the interior variance factor of
each fold (0.524 at FP 512.11, 0.731 at 512.34). This benchmark is approximate,
because it assumes equal means and ignores the two end channels.
"""
import os
import numpy as np
from read_real import read_spectrum
from priors import SOURCES


def header(path):
    t = open(path, encoding="latin-1").read().split()
    return float(t[12]), float(t[14])          # baseline B, fold point FP


if __name__ == "__main__":
    S = {}
    for name, p in SOURCES:
        f = os.path.join(p, "ex.txt")
        v, y, _ = read_spectrum(f)
        B, fp = header(f)
        S[name] = (B * (1 + y / 100), B, fp)
    names = list(S)
    print("total folded counts")
    for n in names:
        print("  %-20s %14.0f   B %10.0f   FP %.2f" % (n, S[n][0].sum(), S[n][1], S[n][2]))
    print("\npairs with |relative total difference| < 1e-4:")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            Fa, Fb = S[a][0], S[b][0]
            rel = abs(Fa.sum() - Fb.sum()) / Fa.sum()
            if rel < 1e-4:
                d = Fa - Fb
                lam = Fa.mean() / 2
                wa = (S[a][2] - 1 - 511.5) % 1.0
                wb = (S[b][2] - 1 - 511.5) % 1.0
                pred = abs(wa - wb) * np.sqrt(2 * lam) * np.sqrt(2)
                indep = np.sqrt(sum(w ** 2 + (1 - w) ** 2 for w in (wa, wb)) * Fa.mean())
                print("  %s vs %s: rel %.1e, diff sd %.0f (re-fold of same counts "
                      "predicts %.0f; independent measurements ~%.0f), lag-1 %.2f"
                      % (a, b, rel, d.std(), pred, indep,
                         np.corrcoef(d[:-1], d[1:])[0, 1]))
