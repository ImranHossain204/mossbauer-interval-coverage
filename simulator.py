"""
simulator.py -- realistic synthetic spectra for the ML paper.

Priors are set from the week-1 fits of the parent and Y spectra
(fit_real_week1.py) and from the Dy range of the companion Physica B manuscript (mean field 50.9-51.8 T,
field SD 0.6-1.1 T), widened. Baseline curvature from the same fits:
c2/c0 = -0.7e-6 ... +1.1e-5 per (mm/s)^2 (the generator of Phases 1-8 used
3e-5 ... 4e-4, i.e. 3-40x too large).

Noise:
  "fold"  : raw Poisson on 1,024 channels -> fold (the real pipeline)
  "indep" : independent Gaussian with the same per-channel variance as the
            fold (isolates the effect of the correlation)
"""
import numpy as np

import models as M
import fold as FD

V = FD.k_to_v(np.arange(FD.N_FOLD))

PRIOR = dict(
    delta=(0.33, 0.41), eps=(-0.06, 0.0),
    B0=(50.5, 52.8), sB=(0.15, 1.3),
    B1=(51.6, 52.9), dB=(0.8, 4.0), f2=(0.05, 0.5),
    dd2=(-0.03, 0.06), e2=(-0.06, 0.02),
    g_thin=(0.22, 0.36), g2_thin=(0.26, 0.50),
    g_thick=(0.10, 0.24), g2_thick=(0.12, 0.40),
    t=(0.5, 7.0),
    depth=(0.010, 0.035),
    log10B=(np.log10(float(__import__('os').environ.get('MOSS_BMIN', '2.5e5'))),
            np.log10(float(__import__('os').environ.get('MOSS_BMAX', '3.5e6')))),
    c1=(-5e-5, 1e-5), c2=(-5e-6, 1.5e-5),
)


def U(rng, k):
    lo, hi = PRIOR[k]
    return rng.uniform(lo, hi)


def draw(rng, fam, thick):
    gk, g2k = ("g_thick", "g2_thick") if thick else ("g_thin", "g2_thin")
    d = U(rng, "delta")
    if fam == "D":
        th = np.array([d, U(rng, "B0"), U(rng, "sB"), U(rng, "eps"), U(rng, gk)])
    elif fam == "T":
        B1 = U(rng, "B1")
        th = np.array([d, B1, U(rng, "eps"), U(rng, gk),
                       d + U(rng, "dd2"), B1 - U(rng, "dB"), U(rng, "e2"),
                       U(rng, g2k), U(rng, "f2")])
    else:
        raise ValueError(fam)
    t = U(rng, "t") if thick else None
    smax = M.shape(V, fam, th, t).max()
    a = min(U(rng, "depth") / smax, 0.45)
    B = 10 ** U(rng, "log10B")
    c = B * np.array([1.0, U(rng, "c1"), U(rng, "c2")])
    return dict(fam=fam, thick=thick, th=th, a=a, t=t, c=c, B=B)


def expected(truth, v=V):
    return M.counts(v, truth["fam"], truth["th"], truth["a"], truth["c"],
                    truth["t"])


def simulate(rng, truth, noise="fold"):
    """Percent absorption y = 100 (F/B - 1) on the folded velocity axis."""
    fn = lambda v: expected(truth, v)
    if noise == "fold":
        F = FD.simulate_fn(fn, rng)
    elif noise == "indep":
        lam = 0.5 * fn(FD.raw_velocities())
        Fe = FD.fold(lam)
        A = FD.fold_matrix()
        var = (A ** 2) @ lam
        F = Fe + rng.normal(size=len(Fe)) * np.sqrt(var)
    else:
        raise ValueError(noise)
    return 100.0 * (F / truth["B"] - 1.0)


def target(truth):
    q = list(truth["th"]) + [truth["a"]]
    if truth["thick"]:
        q.append(truth["t"])
    return np.array(q)


if __name__ == "__main__":
    import time
    import gls
    rng = np.random.default_rng(3)
    for fam in ("D", "T"):
        for thick in (False, True):
            errs, l1, ts = [], [], []
            for i in range(6):
                tr = draw(rng, fam, thick)
                y = simulate(rng, tr)
                q0 = target(tr)
                t0 = time.time()
                q, ss, _ = M.fit(V, y, fam, thick, tr["B"],
                                 [q0 * (1 + 0.01 * rng.normal(size=len(q0)))])
                ts.append(time.time() - t0)
                r = M.residual(q, V, y, fam, thick, tr["B"])
                l1.append(gls.lag1(r))
                errs.append(M.canonical(fam, q)[:len(tr["th"])] - tr["th"])
            e = np.array(errs)
            print("%s %-5s lag-1 %.2f  fit %.1fs  |err| median: %s"
                  % (fam, "thick" if thick else "thin", np.mean(l1), np.mean(ts),
                     " ".join("%s %.3f" % (n, x) for n, x in
                              zip(M.NAMES[fam], np.median(np.abs(e), 0)))))
