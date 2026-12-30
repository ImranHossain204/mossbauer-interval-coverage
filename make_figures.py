"""
make_figures.py -- paper figures (static, journal style) from results/.
Palette: validated categorical slots 1-3 (blue, orange, aqua) for the
three noise models / estimators; gray for references.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import models as M
import gls
import fold as FD
from fit_real_week1 import load
from report_rq import TARGETS

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
os.makedirs("figs", exist_ok=True)


def save(fig, name):
    fig.savefig("figures/%s.png" % name, bbox_inches="tight")
    fig.savefig("figures/%s.pdf" % name, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------ Fig 1 noise
def dispersion_low_gradient():
    """Mirror-half dispersion index in the lowest-gradient quarter of channels
    (as in noise_check.py / README)."""
    from noise_check import RAW
    from scipy.ndimage import uniform_filter1d
    lab = {"LaFeO3_600": "LaFeO$_3$ 600", "LaFeO3_800": "LaFeO$_3$ 800", "Dy0.125": "Dy 0.125",
           "Dy0.25": "Dy 0.25", "Dy0.375": "Dy 0.375", "Dy0.5": "Dy 0.5",
           "Y0.125": "Y 0.125", "Y0.25": "Y 0.25"}
    out = {}
    for k, (p, fp) in RAW.items():
        raw = np.loadtxt(p); c = fp - 1
        i = np.arange(4, 508); x = 2 * c - i
        j = np.floor(x).astype(int); w = x - j
        a = raw[i]; lin = (1 - w) * raw[j] + w * raw[j + 1]
        d = a - lin; t = np.linspace(-1, 1, len(d)); d = d - np.polyval(np.polyfit(t, d, 3), t)
        ev = 0.5 * (a + lin) * (1 + (1 - w) ** 2 + w ** 2)
        g = np.abs(np.gradient(uniform_filter1d(raw, 7)))[i] / np.sqrt(ev)
        m = g <= np.quantile(g, 0.25)
        out[lab[k]] = np.mean((d ** 2 / ev)[m])
    return out


def fold_noise_parts():
    rng = np.random.default_rng(1)
    F = np.full(512, 2e6)
    acf_sim, orders = [], []
    for _ in range(200):
        e = FD.simulate(F, rng) - F
        g = gls.acov(e, 6); acf_sim.append(g / g[0])
        orders.append(gls.select_ar(e)[0])
    acf_sim = np.array(acf_sim)
    data = load()
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    acf_real = []
    for n, (v, y, B) in data.items():
        r = [x for x in rows if x["name"] == n and x["fam"] == "D" and x["thick"]][0]
        res = M.residual(r["q_ar"], v, y, "D", True, B)
        g = gls.acov(res, 6); acf_real.append(g / g[0])
    acf_real = np.array(acf_real)
    disp = dispersion_low_gradient()
    return acf_sim, orders, acf_real, disp


def fig_noise():
    rng = np.random.default_rng(1)
    F = np.full(512, 2e6)
    acf_sim, orders = [], []
    for _ in range(200):
        e = FD.simulate(F, rng) - F
        g = gls.acov(e, 6); acf_sim.append(g / g[0])
        orders.append(gls.select_ar(e)[0])
    acf_sim = np.array(acf_sim)
    data = load()
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    acf_real = []
    for n, (v, y, B) in data.items():
        r = [x for x in rows if x["name"] == n and x["fam"] == "D" and x["thick"]][0]
        res = M.residual(r["q_ar"], v, y, "D", True, B)
        g = gls.acov(res, 6); acf_real.append(g / g[0])
    acf_real = np.array(acf_real)
    disp = dispersion_low_gradient()

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.45))
    lags = np.arange(7)
    theory = np.r_[1, 0.454, np.zeros(5)]
    ax[0].plot(lags, theory, color=GRAY, lw=1.5, ls="--", label="fold theory (MA(1))", zorder=1)
    ax[0].errorbar(lags, acf_sim.mean(0), yerr=acf_sim.std(0), color=BLUE, marker="o", ms=4,
                   lw=1.5, capsize=2, label="simulated fold noise")
    for k, a in enumerate(acf_real):
        ax[0].plot(lags + 0.12, a, color=ORANGE, marker="s", ms=3, lw=0.8, alpha=0.8,
                   label="real residuals (6 spectra)" if k == 0 else None)
    ax[0].axhline(0, color=GRAY, lw=0.5)
    ax[0].set(xlabel="lag (channels)", ylabel="autocorrelation", title="(a) autocorrelation")
    ax[0].legend(fontsize=6.5, loc="upper right")

    cnt = np.bincount(orders, minlength=9)[:9]
    ax[1].bar(np.arange(9), cnt / cnt.sum(), color=BLUE, width=0.7)
    for p in (3, 4, 5):
        ax[1].annotate("", xy=(p, 0.02), xytext=(p, -0.12), xycoords=("data", "axes fraction"),
                       arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1))
    ax[1].text(4, -0.30, "orders selected for the Dy spectra", color=ORANGE, ha="center", fontsize=6.5,
               transform=ax[1].get_xaxis_transform())
    ax[1].set(xlabel="AR order selected by BIC", ylabel="fraction of draws",
              title="(b) AR order, pure fold noise")
    ax[1].set_xticks(range(9))

    names = list(disp); vals = np.array(list(disp.values()))
    ax[2].axhspan(1 - 0.13, 1 + 0.13, color=GRAY, alpha=0.15, lw=0)
    ax[2].axhline(1, color=GRAY, lw=0.8, ls="--")
    ax[2].plot(np.arange(len(vals)), vals, "o", color=BLUE, ms=5)
    ax[2].set_xticks(np.arange(len(vals)), names, rotation=60, ha="right", fontsize=6.5)
    ax[2].set(ylabel="dispersion index", ylim=(0.6, 1.4), title="(c) raw counts vs Poisson")
    save(fig, "fig1_noise")


# --------------------------------------------------------- Fig 2 coverage
def fig_coverage():
    cells = [("D_thin__thin__fold", "D thin"), ("D_thick__thick__fold", "D thick"),
             ("T_thin__thin__fold", "T thin"), ("T_thick__thick__fold", "T thick")]
    meths = [("ols", "OLS", GRAY), ("ar", "AR(p)-GLS", BLUE), ("fold_prof", "fold covariance", ORANGE)]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True, gridspec_kw=dict(hspace=0.15))
    xt, xl, x = [], [], 0
    grp, glab = [], []
    for cell, lab in cells:
        start = x
        d = np.load("results/%s.npz" % cell, allow_pickle=True)
        fam = cell[0]; n = len(d["est"])
        for name, j in TARGETS[fam]:
            for k, (m, mlab, col) in enumerate(meths):
                mi = list(d["methods"]).index(m)
                z = np.abs(d["est"][:, mi, j] - d["truth"][:n, j]) / d["se"][:, mi, j]
                for ax, lev in zip(axes, (1.0, 1.96)):
                    c = np.mean(z < lev)
                    se = np.sqrt(c * (1 - c) / n)
                    ax.errorbar(x + (k - 1) * 0.22, c, yerr=se, fmt="o", ms=3.5, color=col,
                                lw=0.8, label=mlab if (x == 0 and lev == 1.0) else None)
            xt.append(x); xl.append(name.replace("sB", "σ$_B$").replace("delta", "δ")
                                    .replace("B0", "B$_0$").replace("d1", "δ$_1$")
                                    .replace("B1", "B$_1$").replace("B2", "B$_2$").replace("f2", "f$_2$"))
            x += 1
        grp.append((start + x - 1) / 2); glab.append(lab)
        x += 0.6
    for ax, lev, nom in zip(axes, ("68 %", "95 %"), (0.683, 0.95)):
        ax.axhline(nom, color=INK2, lw=0.8, ls="--")
        ax.set_ylabel("coverage of %s\ninterval" % lev)
    axes[0].set_ylim(0.3, 0.9); axes[1].set_ylim(0.65, 1.0)
    axes[0].legend(ncol=3, fontsize=7, loc="lower left")
    axes[1].set_xticks(xt, xl, fontsize=7)
    for gx, gl in zip(grp, glab):
        axes[1].text(gx, -0.16, gl, ha="center", va="top", fontsize=7.5, color=INK,
                     transform=axes[1].get_xaxis_transform())
    save(fig, "fig2_coverage")


# -------------------------------------------------------- Fig 3 thickness
def fig_thickness():
    d = np.load("data/D_thick.npz")
    a = np.load("results/D_thick__thin__fold.npz", allow_pickle=True)
    b = np.load("results/D_thick__thick__fold.npz", allow_pickle=True)
    n = len(b["est"])
    t = d["Y_test"][:n, 6]; Bc = d["B_test"][:n]
    mi_a = list(a["methods"]).index("fold_prof"); mi_b = list(b["methods"]).index("fold_prof")
    err_thin = a["est"][:n, mi_a, 2] - a["truth"][:n, 2]
    err_thick = b["est"][:n, mi_b, 2] - b["truth"][:n, 2]
    dbic = a["chi2_fold"][:n] - b["chi2_fold"][:n] - np.log(512)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.35))
    ax[0].scatter(t, err_thin, s=6, color=ORANGE, alpha=0.6, lw=0, label="thin analysis")
    ax[0].scatter(t, err_thick, s=6, color=BLUE, alpha=0.6, lw=0, label="thick analysis")
    edges = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.0]); mid = 0.5 * (edges[1:] + edges[:-1])
    for e, col in ((err_thin, ORANGE), (err_thick, BLUE)):
        mb = [np.mean(e[(t >= lo) & (t < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
        ax[0].plot(mid, mb, color=col, lw=2)
    ax[0].axhline(0, color=GRAY, lw=0.6)
    ax[0].set(xlabel="true effective thickness t", ylabel="σ$_B$ estimate − truth (T)",
              title="(a) field-distribution width, thick data")
    ax[0].legend(fontsize=7, loc="upper left")
    e2 = np.array([0.5, 2.0, 4.0, 7.0]); m2 = 0.5 * (e2[1:] + e2[:-1])
    for lo_b, hi_b, col, lab, off in ((2.5e5, 8e5, BLUE, "baseline < 8×10$^5$ counts", -0.08),
                                      (8e5, 3.5e6, ORANGE, "baseline > 8×10$^5$ counts", 0.08)):
        m = (Bc >= lo_b) & (Bc < hi_b)
        p, se = [], []
        for lo, hi in zip(e2[:-1], e2[1:]):
            k = dbic[m & (t >= lo) & (t < hi)] > 0
            p.append(k.mean()); se.append(np.sqrt(k.mean() * (1 - k.mean()) / max(len(k), 1)))
        ax[1].errorbar(m2 + off, p, yerr=se, fmt="o-", color=col, lw=1.5, ms=4, capsize=2, label=lab)
    ax[1].set(xlabel="true effective thickness t", ylabel="P(BIC prefers thick)", ylim=(0, 1),
              title="(b) can the data see the thickness?")
    ax[1].legend(fontsize=7, loc="upper left")
    ax[1].set_ylim(0, 1.15)
    save(fig, "fig3_thickness")


# ----------------------------------------------------------- Fig 4 neural
def fig_neural():
    r = np.load("results/T_thin__thin__fold.npz", allow_pickle=True)
    n = len(r["est"]); mi = list(r["methods"]).index("fold_prof")
    import nets, torch
    torch.set_num_threads(1)
    d = np.load("data/T_thin.npz"); Y = d["Y_test"][:n]
    members = [nets.load("models_w2/T_thin_m%d.pt" % m) for m in range(5)]
    mu, sd = nets.ensemble(members, nets.prep(d["X_test"][:n]))["deep"]
    sh = np.load("results/prior_shift.npz")
    pars = [(1, "B$_1$ (T)"), (5, "B$_2$ (T)"), (8, "f$_2$")]
    groups = [("in prior\nf$_2$<0.2", Y[:, 8] < 0.2), ("in prior\nf$_2$>0.35", Y[:, 8] > 0.35)]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.45))
    for k, (j, nm) in enumerate(pars):
        xs, net_r, lsq_r = [], [], []
        for g, (lab, m) in enumerate(groups):
            net_r.append(np.sqrt(np.mean((mu[m, j] - Y[m, j]) ** 2)))
            lsq_r.append(np.sqrt(np.mean((r["est"][m, mi, j] - Y[m, j]) ** 2)))
        net_r.append(np.sqrt(np.mean((sh["mu"][:, j] - sh["Y"][:, j]) ** 2)))
        lsq_r.append(np.sqrt(np.mean((sh["est"][:, j] - sh["Y"][:, j]) ** 2)))
        x = np.arange(3)
        ax[k].bar(x - 0.18, net_r, 0.34, color=BLUE, label="deep ensemble")
        ax[k].bar(x + 0.18, lsq_r, 0.34, color=ORANGE, label="least squares")
        ax[k].set_xticks(x, [g[0] for g in groups] + ["outside\nprior"], fontsize=6.5)
        ax[k].set_title("RMSE of %s" % nm)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig4_neural")


# ------------------------------------------------------------ Fig 5 real
def fig_real():
    rows = np.load("results/real_week2.npy", allow_pickle=True)
    neu = np.load("results/real_neural.npy", allow_pickle=True)
    names = ["LaFeO3_600", "LaFeO3_800", "LaFeO3_1000", "LFO1200_raw", "La0.875Y0.125FeO3", "La0.75Y0.25FeO3"]
    labels = ["LaFeO$_3$\n600 °C", "LaFeO$_3$\n800 °C", "LaFeO$_3$\n1000 °C*", "LaFeO$_3$\n1200 °C (raw)",
              "Y 0.125", "Y 0.25"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, nm in enumerate(names):
        rr = {r["thick"]: r for r in rows if r["name"] == nm and r["fam"] == "D"}
        for thick, col, off in ((False, ORANGE, -0.15), (True, BLUE, 0.15)):
            r = rr[thick]
            ax.errorbar(i + off, r["q_ar"][2], yerr=r["se_ar"][2], fmt="o", color=col, ms=5,
                        capsize=2, lw=1, label=("least squares, %s" % ("thick" if thick else "thin")) if i == 0 else None)
            g = "D_%s" % ("thick" if thick else "thin")
            nn = [x for x in neu if x["name"] == nm and x["gen"] == g and x["par"] == "sB"][0]
            ax.plot(i + off + 0.08, nn["net"], marker="D", ms=4, mfc="none", mec=col, lw=0,
                    label=("network, %s" % ("thick" if thick else "thin")) if i == 0 else None)
        dbic = rr[False]["bic_ar"] - rr[True]["bic_ar"]
        ax.text(i, 0.05, "ΔBIC %+.0f" % dbic, ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(np.arange(len(names)), labels, fontsize=6.5)
    ax.set(ylabel="σ$_B$ (T)", ylim=(0, 1.25))
    ax.legend(fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig5_real")


if __name__ == "__main__":
    for f in (fig_noise, fig_coverage, fig_thickness, fig_neural, fig_real):
        f(); print(f.__name__, "ok", flush=True)
