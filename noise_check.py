"""
noise_check.py -- are the raw counts Poisson?

The two halves of each raw 1,024-channel spectrum see the same velocities
(mirror images about the fold point), so their difference is pure counting
noise plus a small interpolation error. Dispersion index
    var(a - b_interp) / E[var]  with  E[var] = lam * (1 + (1-w)^2 + w^2)
should be ~1 for Poisson counts. Channels within 3 of the ends are dropped.
"""
import numpy as np
from paths import spec
RAW = {
 "LaFeO3_600": (spec("LaFeO3_600", "LF0 600.txt"), 512.11),
 "LaFeO3_800": (spec("LaFeO3_800", "LEO 800.txt"), 512.11),
 "Dy0.125": (spec("La0.875Dy0.125FeO3", "La0.875Dy0.125FeO3.txt"), 512.11),
 "Dy0.25": (spec("La0.75Dy0.25FeO3", "La0.75Dy0.25FeO3.txt"), 512.11),
 "Dy0.375": (spec("La0.625Dy0.375FeO3", "La0.625Dy0.375FCO3.txt"), 512.11),
 "Dy0.5": (spec("La0.5Dy0.5FeO3", "La0.5Dy0.5FCO3.txt"), 512.11),
 "Y0.125": (spec("La0.875Y0.125FeO3", "La0.875Y0.125FCO3.txt"), 512.11),
 "Y0.25": (spec("La0.75Y0.25FeO3", "La0.75Y0.25FCO3.txt"), 512.11),
}

def dispersion(raw, fp):
    c = fp - 1.0
    i = np.arange(4, 508)                 # first-half channels
    x = 2 * c - i                         # mirrored position in second half
    j = np.floor(x).astype(int); w = x - j
    b = (1 - w) * raw[j] + w * raw[j + 1]
    a = raw[i]
    d = a - b
    # remove slow mismatch (e.g. tiny baseline asymmetry) with a cubic
    t = np.linspace(-1, 1, len(d))
    d = d - np.polyval(np.polyfit(t, d, 3), t)
    ev = 0.5 * (a + b) * (1 + (1 - w) ** 2 + w ** 2)
    return np.mean(d ** 2 / ev), np.corrcoef(d[:-1], d[1:])[0, 1]

if __name__ == "__main__":
    print("%-12s %10s %8s" % ("sample", "dispersion", "lag-1"))
    for k, (p, fp) in RAW.items():
        raw = np.loadtxt(p)
        D, r1 = dispersion(raw, fp)
        print("%-12s %10.3f %8.3f" % (k, D, r1))
