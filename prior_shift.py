"""
prior_shift.py -- is the network's accuracy advantage on two-sextet
parameters just prior shrinkage?

(1) Conditional: on the in-prior T_thin test set, RMSE by bins of the true
    f2 and B1 - B2 (network deep ensemble vs least squares, fold covariance).
(2) Shifted prior: 300 T_thin spectra with
        B1 ~ U(51.0, 51.8)   (training 51.6-52.9)
        B1 - B2 ~ U(3.0, 5.0) (training 0.8-4.0)
        f2 ~ U(0.40, 0.60)    (training 0.05-0.5; LSQ bound 0.6)
    i.e. mostly outside the training prior; same noise, counts, widths.
    Least squares is prior-free (bounds widened where needed).
"""
import numpy as np
import nets
import simulator as S
import models as M
from eval_classical import analyse, canon

FAM = "T"
P = [(1, "B1"), (5, "B2"), (8, "f2")]


def net_pred(X):
    members = [nets.load("models_w2/T_thin_m%d.pt" % m) for m in range(5)]
    return nets.ensemble(members, nets.prep(X))["deep"]


def lsq(X, Y, Bs, rng):
    est, se = [], []
    for i in range(len(X)):
        o, _ = analyse(X[i].astype(float), Bs[i], Y[i], FAM, False, False, rng)
        q, s = canon(FAM, *o["fold_prof"][:2])
        est.append(q); se.append(s)
    return np.array(est), np.array(se)


def table(tag, Y, mu, sd, est, se, mask=None):
    m = np.ones(len(Y), bool) if mask is None else mask
    out = []
    for j, nm in P:
        en = mu[m, j] - Y[m, j]; el = est[m, j] - Y[m, j]
        cn = np.mean(np.abs(en) < sd[m, j]); cl = np.mean(np.abs(el) < se[m, j])
        out.append("%s net %.3f (c68 %.2f) lsq %.3f (c68 %.2f)"
                   % (nm, np.sqrt(np.mean(en ** 2)), cn, np.sqrt(np.mean(el ** 2)), cl))
    print("%-28s n=%3d | %s" % (tag, m.sum(), " | ".join(out)))


if __name__ == "__main__":
    rng = np.random.default_rng(4242)
    # (1) conditional, in-prior
    d = np.load("data/T_thin.npz")
    r = np.load("results/T_thin__thin__fold.npz")
    n = len(r["est"])
    Y = d["Y_test"][:n]
    mu, sd = net_pred(d["X_test"][:n])
    mi = list(r["methods"]).index("fold_prof")
    est, se = r["est"][:, mi], r["se"][:, mi]
    print("(1) in-prior test set, by true f2 and B1-B2")
    for lo, hi in ((0.05, 0.2), (0.2, 0.35), (0.35, 0.5)):
        table("f2 %.2f-%.2f" % (lo, hi), Y, mu, sd, est, se, (Y[:, 8] >= lo) & (Y[:, 8] < hi))
    dB = Y[:, 1] - Y[:, 5]
    for lo, hi in ((0.8, 1.6), (1.6, 2.8), (2.8, 4.0)):
        table("B1-B2 %.1f-%.1f" % (lo, hi), Y, mu, sd, est, se, (dB >= lo) & (dB < hi))

    # (2) shifted prior
    S.PRIOR.update(B1=(51.0, 51.8), dB=(3.0, 5.0), f2=(0.40, 0.60))
    Xs, Ys, Bss = [], [], []
    for i in range(300):
        tr = S.draw(rng, FAM, False)
        Xs.append(S.simulate(rng, tr)); Ys.append(S.target(tr)); Bss.append(tr["B"])
    Xs, Ys, Bss = np.array(Xs), np.array(Ys), np.array(Bss)
    np.savez("data/T_thin_shift.npz", X=Xs, Y=Ys, B=Bss)
    mu_s, sd_s = net_pred(Xs)
    est_s, se_s = lsq(Xs, Ys, Bss, rng)
    print("\n(2) shifted prior (mostly outside training range)")
    table("all", Ys, mu_s, sd_s, est_s, se_s)
    np.savez("results/prior_shift.npz", Y=Ys, mu=mu_s, sd=sd_s, est=est_s, se=se_s)
