"""
noise_check.py -- are the raw counts Poisson, and what noise does the fold make?
(sections 2.2 and 3.1, figure 1)

The two halves of each raw 1,024-channel spectrum see the same velocities
(mirror images about the fold point), so their difference is pure counting
noise plus a small interpolation error. The dispersion index
    var(a - b_interp) / E[var]  with  E[var] = lam * (1 + (1-w)^2 + w^2)
is 1 for Poisson counts. Channels within 3 of the ends are dropped.

Usage: python noise_check.py
Output: results/noise_parts.npz and a printed summary:
  acf_sim  autocorrelation (lags 0-6) of 200 simulated folds at flat counts
  orders   AR order chosen by BIC for each of them
  acf_real autocorrelation of the thick distribution-model residuals, six spectra
  disp     dispersion index of the nine raw files, lowest-gradient quarter
  sim      the same index for 2,000 simulated Poisson records
  d3       LaFeO3 800 C residuals: raw, fold covariance removed, AR(p) removed
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

from paths import spec

RAW = {
    "600 °C": spec("LaFeO3_600", "LF0 600.txt"),
    "800 °C": spec("LaFeO3_800", "LEO 800.txt"),
    "1200 °C": spec("LaFeO3_1200", "LFO 1200.txt"),
    "Dy 0.125": spec("La0.875Dy0.125FeO3", "La0.875Dy0.125FeO3.txt"),
    "Dy 0.25": spec("La0.75Dy0.25FeO3", "La0.75Dy0.25FeO3.txt"),
    "Dy 0.375": spec("La0.625Dy0.375FeO3", "La0.625Dy0.375FCO3.txt"),
    "Dy 0.50": spec("La0.5Dy0.5FeO3", "La0.5Dy0.5FCO3.txt"),
    "Y 0.125": spec("La0.875Y0.125FeO3", "La0.875Y0.125FCO3.txt"),
    "Y 0.25": spec("La0.75Y0.25FeO3", "La0.75Y0.25FCO3.txt"),
}
FP = 512.11


def dispersion(raw, quarter=0, fp=FP):
    """Dispersion index in one quarter of the channels, ordered by signal gradient
    (0 = flattest, 3 = steepest)."""
    c = fp - 1.0
    i = np.arange(4, 508)                 # first-half channels
    x = 2 * c - i                         # mirrored position in the second half
    j = np.floor(x).astype(int); w = x - j
    a = raw[i]
    b = (1 - w) * raw[j] + w * raw[j + 1]
    d = a - b
    t = np.linspace(-1, 1, len(d))        # slow mismatch removed with a cubic
    d = d - np.polyval(np.polyfit(t, d, 3), t)
    ev = 0.5 * (a + b) * (1 + (1 - w) ** 2 + w ** 2)
    g = np.abs(np.gradient(uniform_filter1d(raw, 7)))[i] / np.sqrt(ev)
    lo, hi = np.quantile(g, [quarter / 4, (quarter + 1) / 4])
    m = (g >= lo if quarter else np.ones(len(g), bool)) & (g <= hi)
    return float(np.mean((d ** 2 / ev)[m]))


def raw_dispersions(quarter=0):
    return {k: dispersion(np.loadtxt(p), quarter) for k, p in RAW.items()}


if __name__ == "__main__":
    import fold as FD
    import gls
    import models as M
    import simulator as S
    from fit_real_week1 import load

    acf = lambda s: (lambda g: g / g[0])(gls.acov(s, 6))
    rng = np.random.default_rng(1)
    F = np.full(512, 2e6)
    acf_sim, orders = [], []
    for _ in range(200):
        e = FD.simulate(F, rng) - F
        acf_sim.append(acf(e)); orders.append(gls.select_ar(e)[0])
    data = load()
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    q = {r["name"]: r["q_ar"] for r in rows if r["fam"] == "D" and r["thick"]}
    acf_real = [acf(M.residual(q[n], v, y, "D", True, B)) for n, (v, y, B) in data.items()]
    disp = raw_dispersions()
    rng = np.random.default_rng(5)
    sim = []
    for _ in range(2000):
        tr = S.draw(rng, "D", bool(rng.integers(2)))
        lam = 0.5 * S.expected(tr, FD.raw_velocities())
        sim.append(dispersion(rng.poisson(np.clip(lam, 0, None)).astype(float)))
    v, y, B = data["LaFeO3_800"]
    qq = q["LaFeO3_800"]
    res = M.residual(qq, v, y, "D", True, B)
    p, _, _, _, Wa = gls.select_ar(res)
    th, a, t = M.unpack("D", qq, True)
    Wf = gls.fold_whitener(M.counts(v, "D", th, a, M.linear_part(qq, v, y, "D", True, B), t), B=B)
    d3 = [acf(res), acf(Wf(res)), acf(Wa(res - res.mean()))]
    np.savez("results/noise_parts.npz", acf_sim=np.array(acf_sim), orders=np.array(orders),
             acf_real=np.array(acf_real), names_real=np.array(list(data)),
             disp=np.array(list(disp.values())), names_disp=np.array(list(disp)),
             sim=np.array(sim), d3=np.array(d3), p800=p)
    print("dispersion, lowest-gradient quarter:", {k: round(x, 2) for k, x in disp.items()})
    print("dispersion, steepest quarter:       ", {k: round(x, 2) for k, x in raw_dispersions(3).items()})
    print("simulated Poisson records, central 95 %%: %.2f-%.2f" % tuple(np.percentile(sim, [2.5, 97.5])))
    print("lag-1 correlation of simulated folds: %.3f +- %.3f" % (np.mean(acf_sim, 0)[1], np.std(acf_sim, 0)[1]))
    print("AR orders of simulated folds:", np.bincount(orders).tolist())
