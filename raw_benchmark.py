"""
raw_benchmark.py -- does fitting the folded spectrum lose anything compared
with fitting the raw two-sweep counts directly?

Usage: python3 raw_benchmark.py <cell: Dthin|Tthin|Dthick> [n]

Each synthetic acquisition: truth from the simulator prior, raw expectation
lam = 0.5 * model(raw-channel velocities), raw Poisson counts r, folded F = A r.
Five analyses of the same acquisition (matched line-shape model):
  raw      : fit r on 1,024 channels, model evaluated at raw velocities,
             weights 1/max(r, 1) (Neyman chi2), Jacobian SE, known scale
  fold_Amu : fit F with the exact folded mean A lam(theta) (includes the
             fold's interpolation smoothing) and fold covariance, known scale
  fold     : fit F with the model at folded-channel velocities (the usual
             practice) and fold covariance, known scale
  ar       : AR(p)-GLS on F, profiled scale
  ols      : OLS on F
The paper takes the ar and ols columns from here. The other three are single runs;
their published values come from raw_exchange.py, which also exchanges the solutions
between the methods and adds the Poisson likelihood.
Starts: 6 prior draws (no truth). Output: results/rawbench__<cell>.npz
"""
import sys
import numpy as np
from scipy.optimize import least_squares
import models as M
import gls
import simulator as S
import fold as FD
from eval_classical import full_start, jac_cov

V = S.V
VR = FD.raw_velocities()
A = FD.fold_matrix()
N_LIN = 3


def raw_cols(q, fam, thick):
    th, a, t = M.unpack(fam, q, thick)
    m = 1.0 - a * M.shape(VR, fam, th, t)
    return 0.5 * np.column_stack([m, VR * m, VR ** 2 * m])     # counts per unit c


def res_raw(q, r, w, fam, thick):
    Mc = raw_cols(q, fam, thick) * w[:, None]
    c, *_ = np.linalg.lstsq(Mc, r * w, rcond=None)
    return Mc @ c - r * w


def res_Amu(q, F, Wf, fam, thick):
    Mc = A @ raw_cols(q, fam, thick)
    WM = np.column_stack([Wf(Mc[:, j]) for j in range(N_LIN)])
    WF = Wf(F)
    c, *_ = np.linalg.lstsq(WM, WF, rcond=None)
    return WM @ c - WF


def lsq(fun, starts, args, lo, hi):
    best = None
    for q0 in starts:
        q0 = np.clip(q0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        r = least_squares(fun, q0, bounds=(lo, hi), x_scale="jac", args=args, max_nfev=600)
        if best is None or r.cost < best.cost:
            best = r
    return best


if __name__ == "__main__":
    cell = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    fam, thick = cell[0], cell.endswith("thick")
    lo, hi = M.bounds(fam, thick)
    rng = np.random.default_rng(13579 + len(cell))
    methods = ["raw", "fold_Amu", "fold", "ar", "ols"]
    E = {m: [] for m in methods}; SE = {m: [] for m in methods}; T = []
    for i in range(n):
        tr = S.draw(rng, fam, thick)
        lam = 0.5 * S.expected(tr, VR)
        r = rng.poisson(np.clip(lam, 0, None)).astype(float)
        F = FD.fold(r)
        B = tr["B"]
        y = 100.0 * (F / B - 1.0)
        T.append(S.target(tr))
        starts = []
        for _ in range(6):
            d_ = S.draw(rng, fam, thick)
            starts.append(full_start(d_["th"], d_["t"], fam, y))
        # OLS on the folded spectrum (also supplies the plug-in covariance)
        q_ols, ss, ro = M.fit(V, y, fam, thick, B, starts)
        k = len(lo) + N_LIN
        E["ols"].append(q_ols); SE["ols"].append(np.sqrt(np.diag(jac_cov(ro, ss / (len(y) - k)))))
        resid = M.residual(q_ols, V, y, fam, thick, B)
        p, _, _, _, Wa = gls.select_ar(resid)
        qa, ssa, ra = M.fit(V, y, fam, thick, B, [q_ols], W=Wa)
        E["ar"].append(qa); SE["ar"].append(np.sqrt(np.diag(jac_cov(ra, ssa / (len(y) - k)))))
        c = M.linear_part(q_ols, V, y, fam, thick, B)
        th_, a_, t_ = M.unpack(fam, q_ols, thick)
        Wy = gls.fold_whitener(M.counts(V, fam, th_, a_, c, t_), B=B)
        qf, _, rf = M.fit(V, y, fam, thick, B, [q_ols], W=Wy)
        E["fold"].append(qf); SE["fold"].append(np.sqrt(np.diag(jac_cov(rf, 1.0))))
        # exact folded mean, fold covariance in counts
        Wc = gls.fold_whitener(M.counts(V, fam, th_, a_, c, t_))
        rA = lsq(res_Amu, [q_ols] + starts[:2], (F, Wc, fam, thick), lo, hi)
        E["fold_Amu"].append(rA.x); SE["fold_Amu"].append(np.sqrt(np.diag(jac_cov(rA, 1.0))))
        # raw two-sweep fit
        w = 1.0 / np.sqrt(np.maximum(r, 1.0))
        rR = lsq(res_raw, [q_ols] + starts[:2], (r, w, fam, thick), lo, hi)
        E["raw"].append(rR.x); SE["raw"].append(np.sqrt(np.diag(jac_cov(rR, 1.0))))
        if (i + 1) % 25 == 0:
            print(cell, i + 1, flush=True)
    T = np.array(T)
    np.savez("results/rawbench__%s.npz" % cell, methods=methods, truth=T,
             est=np.stack([np.array(E[m]) for m in methods], 1),
             se=np.stack([np.array(SE[m]) for m in methods], 1))
    from report_rq import TARGETS
    from eval_classical import canon
    for mi, m in enumerate(methods):
        line = []
        for nm, j in TARGETS[fam]:
            est = np.array([canon(fam, a, b)[0] for a, b in zip(E[m], SE[m])])
            se = np.array([canon(fam, a, b)[1] for a, b in zip(E[m], SE[m])])
            z = np.abs(est[:, j] - T[:, j]) / se[:, j]
            line.append("%s %.2f/%.2f b%+.4f rmse %.4f" % (nm, np.mean(z < 1), np.mean(z < 1.96),
                        np.mean(est[:, j] - T[:, j]), np.sqrt(np.mean((est[:, j] - T[:, j]) ** 2))))
        print("%-6s %-8s %s" % (cell, m, " | ".join(line)))
