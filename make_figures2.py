"""
make_figures2.py -- revised figures after review round 1 (11 Nov).
Fig 1 adds whitened-residual autocorrelation; Fig 3 uses the common-covariance
BIC with bin counts and adds the real-data t-sigma_B profiles; Fig 4 adds the
prior-matched baseline and neural coverage under single-factor shifts; Fig 5
adds network intervals; Fig 6 is new (f2-conditioned recalibration).
"""
import numpy as np
import matplotlib.pyplot as plt
import models as M
import gls
from fit_real_week1 import load
from make_figures import (BLUE, ORANGE, AQUA, GRAY, INK, INK2, save, fold_noise_parts)
from calib_conditional import load as cload, kappas, bin_of, EDGES

PURPLE = "#8b5cf6"


def fig_noise():
    acf_sim, orders, acf_real, disp = fold_noise_parts()
    data = load()
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    v, y, B = data["LaFeO3_800"]
    r = [x for x in rows if x["name"] == "LaFeO3_800" and x["fam"] == "D" and x["thick"]][0]
    q = r["q_ar"]
    res = M.residual(q, v, y, "D", True, B)
    p, _, _, _, Wa = gls.select_ar(res)
    c = M.linear_part(q, v, y, "D", True, B)
    th, a, t = M.unpack("D", q, True)
    Wf = gls.fold_whitener(M.counts(v, "D", th, a, c, t), B=B)
    series = [("unwhitened", res, GRAY), ("fold covariance", Wf(res), BLUE), ("AR(%d)" % p, Wa(res - res.mean()), ORANGE)]

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8), gridspec_kw=dict(wspace=0.35, hspace=0.75))
    ax = ax.ravel()
    lags = np.arange(7)
    ax[0].plot(lags, np.r_[1, 0.454, np.zeros(5)], color=GRAY, lw=1.5, ls="--",
               label="fold, interior channel, flat counts", zorder=1)
    ax[0].errorbar(lags, acf_sim.mean(0), yerr=acf_sim.std(0), color=BLUE, marker="o", ms=4,
                   lw=1.5, capsize=2, label="simulated fold noise")
    for k, a_ in enumerate(acf_real):
        ax[0].plot(lags + 0.12, a_, color=ORANGE, marker="s", ms=3, lw=0.8, alpha=0.8,
                   label="real residuals (6 spectra)" if k == 0 else None)
    ax[0].axhline(0, color=GRAY, lw=0.5)
    ax[0].set(xlabel="lag (channels)", ylabel="autocorrelation", title="(a) residual autocorrelation")
    ax[0].legend(fontsize=6, loc="upper right")

    cnt = np.bincount(orders, minlength=9)[:9]
    ax[1].bar(np.arange(9), cnt / cnt.sum(), color=BLUE, width=0.7)
    for pp in (3, 4, 5):
        ax[1].annotate("", xy=(pp, 0.02), xytext=(pp, -0.14), xycoords=("data", "axes fraction"),
                       arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
    ax[1].text(4, -0.34, "orders selected for the Dy spectra", color=ORANGE, ha="center", fontsize=6.5,
               transform=ax[1].get_xaxis_transform())
    ax[1].set(xlabel="AR order selected by BIC", ylabel="fraction of 200 draws",
              title="(b) AR order on pure fold noise")
    ax[1].set_xticks(range(9))

    names = list(disp); vals = np.array(list(disp.values()))
    ax[2].axhspan(1 - 0.13, 1 + 0.13, color=GRAY, alpha=0.15, lw=0)
    ax[2].axhline(1, color=GRAY, lw=0.8, ls="--")
    ax[2].plot(np.arange(len(vals)), vals, "o", color=BLUE, ms=5)
    ax[2].set_xticks(np.arange(len(vals)), names, rotation=60, ha="right", fontsize=6.5)
    ax[2].set(ylabel="dispersion index", ylim=(0.6, 1.4), title="(c) raw counts vs Poisson")

    for k, (lab, s, col) in enumerate(series):
        g = gls.acov(s, 6); g = g / g[0]
        ax[3].plot(lags + (k - 1) * 0.1, g, marker="o", ms=3.5, lw=1.2, color=col, label=lab)
    ax[3].axhline(0, color=GRAY, lw=0.5)
    ax[3].axhspan(-2 / np.sqrt(len(y)), 2 / np.sqrt(len(y)), color=GRAY, alpha=0.15, lw=0)
    ax[3].set(xlabel="lag (channels)", ylabel="autocorrelation",
              title="(d) LaFeO$_3$ 800 °C: whitened residuals")
    ax[3].legend(fontsize=6, loc="upper right")
    save(fig, "fig1_noise")


def fig_thickness():
    d = np.load("data/D_thick.npz")
    a = np.load("results/D_thick__thin__fold.npz", allow_pickle=True)
    b = np.load("results/D_thick__thick__fold.npz", allow_pickle=True)
    n = len(b["est"])
    t = d["Y_test"][:n, 6]
    mi_a = list(a["methods"]).index("fold_prof"); mi_b = list(b["methods"]).index("fold_prof")
    err_thin = a["est"][:n, mi_a, 2] - a["truth"][:n, 2]
    err_thick = b["est"][:n, mi_b, 2] - b["truth"][:n, 2]
    bc = np.load("results/bic_common__D_thick.npz")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), gridspec_kw=dict(wspace=0.35, hspace=0.6))
    ax = ax.ravel()
    ax[0].scatter(t, err_thin, s=6, color=ORANGE, alpha=0.6, lw=0, label="thin analysis")
    ax[0].scatter(t, err_thick, s=6, color=BLUE, alpha=0.6, lw=0, label="thick analysis")
    edges = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.0]); mid = 0.5 * (edges[1:] + edges[:-1])
    for e, col in ((err_thin, ORANGE), (err_thick, BLUE)):
        ax[0].plot(mid, [np.mean(e[(t >= lo) & (t < hi)]) for lo, hi in zip(edges[:-1], edges[1:])],
                   color=col, lw=2)
    ax[0].axhline(0, color=GRAY, lw=0.6)
    ax[0].set(xlabel="true effective thickness t", ylabel="σ$_B$ estimate − truth (T)",
              title="(a) σ$_B$ error, 200 thick-absorber spectra")
    ax[0].legend(fontsize=7, loc="upper left")
    e2 = np.array([0.5, 2.0, 4.0, 7.0]); m2 = 0.5 * (e2[1:] + e2[:-1])
    for lo_b, hi_b, col, lab, off in ((0, 8e5, BLUE, "baseline < 8×10$^5$", -0.1),
                                      (8e5, 1e9, ORANGE, "baseline ≥ 8×10$^5$", 0.1)):
        m = (bc["B"] >= lo_b) & (bc["B"] < hi_b)
        for (lo, hi), xm in zip(zip(e2[:-1], e2[1:]), m2):
            sel = m & (bc["t"] >= lo) & (bc["t"] < hi)
            k = bc["dbic"][sel] > 0
            p = k.mean(); se = np.sqrt(p * (1 - p) / max(len(k), 1))
            ax[1].errorbar(xm + off, p, yerr=se, fmt="o", color=col, ms=4, capsize=2,
                           label=lab if lo == 0.5 else None)
            ax[1].text(xm + off * 2.2, p + se + 0.04 + (0.06 if off > 0 else 0), "n=%d" % len(k),
                       ha="center", fontsize=5.5, color=col)
    for xe in e2:
        ax[1].axvline(xe, color=GRAY, lw=0.5, ls=":")
    ax[1].set(xlabel="true effective thickness t (bins 0.5–2, 2–4, 4–7)", ylabel="P(BIC prefers thick)",
              ylim=(0, 1.15), title="(b) detection, identical likelihood")
    ax[1].legend(fontsize=6.5, loc="lower right")
    prof = np.load("results/real_thickness.npy", allow_pickle=True).item()["profile"]
    for name, col, lab in (("LaFeO3_800", BLUE, "LaFeO$_3$ 800 °C"), ("La0.75Y0.25FeO3", ORANGE, "Y 0.25")):
        rr = np.array(prof[name])
        keep = rr[:, 0] >= 0.25
        ax[2].plot(rr[keep, 0], rr[keep, 2], "o-", color=col, ms=3.5, label=lab)
        ax[3].plot(rr[keep, 0], rr[keep, 1], "o-", color=col, ms=3.5, label=lab)
    ax[2].axhline(1, color=GRAY, lw=0.6, ls="--"); ax[2].axhline(3.84, color=GRAY, lw=0.6, ls=":")
    ax[2].set(xlabel="t (fixed)", ylabel="Δχ² (AR-whitened)", ylim=(0, 20),
              title="(c) real spectra: profile in t")
    ax[2].legend(fontsize=6.5)
    ax[3].set(xlabel="t (fixed)", ylabel="σ$_B$ at fixed t (T)", title="(d) σ$_B$ along the t profile")
    save(fig, "fig3_thickness")


def fig_neural():
    s = np.load("results/neural_shift.npz")
    P = [(1, "B$_1$"), (5, "B$_2$"), (8, "f$_2$")]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.5))
    Y = s["inprior_Y"]
    x = np.arange(3)
    vals = []
    for src, key in (("network", "inprior_mu"), ("box", "box_est"), ("lsq", "inprior_est")):
        vals.append([np.sqrt(np.mean((s[key][:, j] - Y[:, j]) ** 2)) / np.std(Y[:, j]) for j, _ in P])
    for k, (lab, col) in enumerate((("deep ensemble", BLUE), ("LSQ, prior box", AQUA), ("LSQ", ORANGE))):
        ax[0].bar(x + (k - 1) * 0.27, vals[k], 0.25, color=col, label=lab)
    ax[0].set_xticks(x, [p[1] for p in P]); ax[0].set(ylabel="RMSE / prior sd", title="(a) in prior, n=300")
    ax[0].legend(fontsize=5.5, loc="upper left")
    sets = ["inprior", "f2", "dB", "B1", "all"]
    labs = ["in\nprior", "f$_2$\nshift", "ΔB\nshift", "B$_1$\nshift", "all"]
    for k, (j, nm) in enumerate(P):
        cn = [np.mean(np.abs(s["%s_mu" % st][:, j] - s["%s_Y" % st][:, j]) < s["%s_sd" % st][:, j]) for st in sets]
        cl = [np.mean(np.abs(s["%s_est" % st][:, j] - s["%s_Y" % st][:, j]) < s["%s_se" % st][:, j]) for st in sets]
        ax[k + 1].plot(range(5), cn, "o-", color=BLUE, ms=4, label="deep ensemble")
        ax[k + 1].plot(range(5), cl, "s-", color=ORANGE, ms=4, label="LSQ (fold)")
        ax[k + 1].axhline(0.683, color=INK2, lw=0.7, ls="--")
        ax[k + 1].set_xticks(range(5), labs, fontsize=5.5)
        ax[k + 1].set(ylim=(0, 1), title="(%s) %s" % ("bcd"[k], nm))
        if k == 0:
            ax[k + 1].set_ylabel("68 % coverage")
    ax[1].legend(fontsize=5.5, loc="lower left")
    save(fig, "fig4_neural")


def fig_real():
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    neu = np.load("results/real_neural.npy", allow_pickle=True)
    names = ["LaFeO3_600", "LaFeO3_800", "LaFeO3_1000", "LFO1200_raw", "La0.875Y0.125FeO3", "La0.75Y0.25FeO3"]
    labels = ["LaFeO$_3$\n600 °C", "LaFeO$_3$\n800 °C", "LaFeO$_3$\n'1000 °C'", "LaFeO$_3$\n'1200 °C' raw",
              "Y 0.125", "Y 0.25"]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    for i, nm in enumerate(names):
        rr = {r["thick"]: r for r in rows if r["name"] == nm and r["fam"] == "D"}
        for thick, col, off in ((False, ORANGE, -0.17), (True, BLUE, 0.13)):
            r = rr[thick]
            ax.errorbar(i + off, r["q_ar"][2], yerr=r["se_ar"][2], fmt="o", color=col, ms=5, capsize=2, lw=1,
                        label=("least squares, %s" % ("thick" if thick else "thin")) if i == 0 else None)
            g = "D_%s" % ("thick" if thick else "thin")
            nn = [x for x in neu if x["name"] == nm and x["gen"] == g and x["par"] == "sB"][0]
            ax.errorbar(i + off + 0.09, nn["net"], yerr=nn["sd"], fmt="D", ms=4, mfc="white", mec=col, color=col,
                        capsize=2, lw=0.8, label=("deep ensemble, %s" % ("thick" if thick else "thin")) if i == 0 else None)
        dbic = rr[False]["bic_ar"] - rr[True]["bic_ar"]
        ax.text(i, 0.04, "ΔBIC %+.0f" % dbic, ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(np.arange(len(names)), labels, fontsize=6.5)
    ax.set(ylabel="σ$_B$ (T)", ylim=(0, 1.3))
    ax.legend(fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save(fig, "fig5_real")


def fig_calibration():
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), gridspec_kw=dict(wspace=0.4, hspace=0.65))
    xl = ["<0.15", "0.15–\n0.25", "0.25–\n0.35", ">0.35"]
    for row, ab in enumerate(("thin", "thick")):
        ec, sc, tc = cload("results/T_calib_%s__%s__fold.npz" % (ab, ab))
        e, s_, t_ = cload("results/T_%s__%s__fold.npz" % (ab, ab))
        K = kappas(ec, sc, tc)
        bt = bin_of(t_[:, 8]); be = bin_of(e[:, 8])
        for col, (j, nm) in enumerate(((5, "B$_2$"), (8, "f$_2$"))):
            kb, kg = K[(0.95, j)]
            for mode, colr, mk, off in (("none", GRAY, "^", -0.2), ("global", ORANGE, "s", 0.0), ("binned", BLUE, "o", 0.2)):
                fac = {"none": np.ones(len(e)), "global": np.full(len(e), kg), "binned": kb[be]}[mode]
                cov = np.abs(e[:, j] - t_[:, j]) <= fac * 1.96 * s_[:, j]
                p = np.array([cov[bt == k].mean() for k in range(4)])
                nk = np.array([(bt == k).sum() for k in range(4)])
                ax[row, col].errorbar(np.arange(4) + off, p, yerr=np.sqrt(p * (1 - p) / nk), fmt=mk, color=colr,
                                      ms=4, capsize=2, label={"none": "no factor", "global": "one factor",
                                                                "binned": "factor by f̂$_2$"}[mode])
            ax[row, col].axhline(0.95, color=INK2, lw=0.7, ls="--")
            ax[row, col].set_xticks(range(4), xl, fontsize=6)
            ax[row, col].set(ylim=(0.5, 1.02), title="%s, %s: 95 %% coverage" % (ab, nm))
            if row == 1:
                ax[row, col].set_xlabel("true f$_2$ bin", fontsize=7)
        kb, kg = K[(0.95, 5)]
        wg = [np.median(2 * kg * 1.96 * s_[bt == k, 5]) for k in range(4)]
        wb = [np.median(2 * kb[be[bt == k]] * 1.96 * s_[bt == k, 5]) for k in range(4)]
        ax[row, 2].plot(range(4), wg, "s-", color=ORANGE, ms=4, label="one factor")
        ax[row, 2].plot(range(4), wb, "o-", color=BLUE, ms=4, label="factor by f̂$_2$")
        ax[row, 2].set_xticks(range(4), xl, fontsize=6)
        ax[row, 2].set(ylabel="median width (T)", title="%s, B$_2$: 95 %% width" % ab)
        if row == 1:
            ax[row, 2].set_xlabel("true f$_2$ bin", fontsize=7)
    ax[0, 0].legend(fontsize=5.5, loc="lower right")
    ax[0, 2].legend(fontsize=5.5)
    save(fig, "fig6_calibration")


if __name__ == "__main__":
    for f in (fig_noise, fig_thickness, fig_neural, fig_real, fig_calibration):
        f(); print(f.__name__, "ok", flush=True)
