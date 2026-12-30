"""
neural_shift.py -- (a) single-factor prior shifts, (b) an empirically
calibrated network-vs-least-squares disagreement score, (c) a prior-matched
classical baseline. Two-sextet model, thin absorber, folded noise.

Sets (fresh seeds; least squares = fold covariance, profiled scale, best of
4 prior draws, no truth seeding; network = 5-member deep ensemble):
  calib  : 300 in-prior spectra -> threshold of the score (95th percentile)
  inprior: 300 in-prior spectra -> false-flag rate
  f2     : f2 ~ U(0.40, 0.60) only           (training 0.05-0.5)
  dB     : B1 - B2 ~ U(3.0, 5.0) only        (training 0.8-4.0)
  B1     : B1 ~ U(51.0, 51.6) only           (training 51.6-52.9)
  all    : all three shifts together (as in the earlier test)
Score s = max over (B1, B2, f2) of |net - lsq| / sqrt(sd_net^2 + se_lsq^2).
It is not a standard-normal z (both estimates use the same data), hence the
empirical threshold.
Prior-matched baseline: least squares bounded to the training-prior box,
on the in-prior set.
Output: results/neural_shift.npz and a printed summary.
"""
import copy
import numpy as np
import torch
import nets
import simulator as S
import models as M
from eval_classical import analyse, canon

torch.set_num_threads(1)
P = [(1, "B1"), (5, "B2"), (8, "f2")]
BASE = copy.deepcopy(S.PRIOR)
SHIFTS = {"calib": {}, "inprior": {}, "f2": {"f2": (0.40, 0.60)}, "dB": {"dB": (3.0, 5.0)},
          "B1": {"B1": (51.0, 51.6)}, "all": {"f2": (0.40, 0.60), "dB": (3.0, 5.0), "B1": (51.0, 51.6)}}
N = {"calib": 300, "inprior": 300, "f2": 200, "dB": 200, "B1": 200, "all": 200}
MEMBERS = [nets.load("models_w2/T_thin_m%d.pt" % m) for m in range(5)]


def make(name, rng):
    S.PRIOR.clear(); S.PRIOR.update(copy.deepcopy(BASE)); S.PRIOR.update(SHIFTS[name])
    X, Y, Bs = [], [], []
    for _ in range(N[name]):
        tr = S.draw(rng, "T", False)
        X.append(S.simulate(rng, tr)); Y.append(S.target(tr)); Bs.append(tr["B"])
    S.PRIOR.clear(); S.PRIOR.update(copy.deepcopy(BASE))
    return np.array(X), np.array(Y), np.array(Bs)


def lsq(X, Y, Bs, rng):
    E, SE = [], []
    for i in range(len(X)):
        o, _ = analyse(X[i].astype(float), Bs[i], Y[i], "T", False, False, rng,
                       use_truth=False, n_random=4)
        q, s = canon("T", *o["fold_prof"][:2]); E.append(q); SE.append(s)
    return np.array(E), np.array(SE)


def score(mu, sd, est, se):
    return np.max([np.abs(mu[:, j] - est[:, j]) / np.hypot(sd[:, j], se[:, j]) for j, _ in P], axis=0)


def summ(Y, mu, sd, est, se, m=None):
    m = np.ones(len(Y), bool) if m is None else m
    out = []
    for j, nm in P:
        en, el = mu[m, j] - Y[m, j], est[m, j] - Y[m, j]
        out.append("%s net %.3f(%.2f) lsq %.3f(%.2f)" % (
            nm, np.sqrt(np.mean(en ** 2)), np.mean(np.abs(en) < sd[m, j]),
            np.sqrt(np.mean(el ** 2)), np.mean(np.abs(el) < se[m, j])))
    return " | ".join(out)


if __name__ == "__main__":
    rng = np.random.default_rng(8642)
    R = {}
    for name in SHIFTS:
        X, Y, Bs = make(name, rng)
        mu, sd = nets.ensemble(MEMBERS, nets.prep(X))["deep"]
        est, se = lsq(X, Y, Bs, rng)
        R[name] = dict(Y=Y, mu=mu, sd=sd, est=est, se=se, s=score(mu, sd, est, se), X=X, B=Bs)
        print(name, "done", flush=True)
    tau = np.quantile(R["calib"]["s"], 0.95)
    print("\nthreshold (95th pct of in-prior score): %.2f" % tau)
    for name in ["inprior", "f2", "dB", "B1", "all"]:
        r = R[name]; fl = r["s"] > tau
        print("\n%-8s n=%d  flagged %.2f" % (name, len(fl), fl.mean()))
        print("   all      : " + summ(r["Y"], r["mu"], r["sd"], r["est"], r["se"]))
        if fl.sum() >= 5:
            print("   flagged  : " + summ(r["Y"], r["mu"], r["sd"], r["est"], r["se"], fl))
        if (~fl).sum() >= 5:
            print("   unflagged: " + summ(r["Y"], r["mu"], r["sd"], r["est"], r["se"], ~fl))
    # prior-matched classical baseline on the in-prior set
    box_lo = np.array([0.33, 51.6, -0.06, 0.22, 0.30, 47.6, -0.06, 0.26, 0.05, 1e-4])
    box_hi = np.array([0.41, 52.9, 0.0, 0.36, 0.47, 52.1, 0.02, 0.50, 0.5, 0.5])
    orig = M.bounds
    M.bounds = lambda fam, thick: (box_lo.copy(), box_hi.copy())
    r = R["inprior"]
    eb, sb = lsq(r["X"], r["Y"], r["B"], rng)
    M.bounds = orig
    print("\nprior-matched (box-bounded) least squares, in-prior set:")
    for j, nm in P:
        print("   %s RMSE  network %.3f | box-bounded LSQ %.3f | unbounded LSQ %.3f" % (
            nm, np.sqrt(np.mean((r["mu"][:, j] - r["Y"][:, j]) ** 2)),
            np.sqrt(np.mean((eb[:, j] - r["Y"][:, j]) ** 2)),
            np.sqrt(np.mean((r["est"][:, j] - r["Y"][:, j]) ** 2))))
    np.savez("results/neural_shift.npz", tau=tau, box_est=eb, box_se=sb,
             **{"%s_%s" % (n, k): v for n, r in R.items() for k, v in r.items() if k != "X"})
