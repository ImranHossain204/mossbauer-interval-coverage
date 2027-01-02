"""
make_figures.py -- all figures of the paper and its supplement, from results/ and
spectra/. Black, grey and one red; marker shape and line dash carry the same
information as colour. Drawn at the printed width (15 cm) in Times type.

Usage: python make_figures.py
Output: figures/figure_1 ... figure_6, figure_S1, figure_S2 (PDF and PNG)
"""
import os
import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch

import fold as FD
import paper_results as T

K, R, G, LG, BAND = "#000000", "#C00D1E", "#7A7A7A", "#B5B5B5", "#E8E8E8"
W = 5.7   # saved width stays within 15 cm, the journal's double-column width


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "right",
        "axes.titleweight": "normal", "axes.linewidth": 0.8, "axes.edgecolor": K,
        "text.color": K, "axes.labelcolor": K, "xtick.color": K, "ytick.color": K,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "axes.spines.top": True,
        "axes.spines.right": True, "legend.frameon": False, "legend.handlelength": 1.8,
        "axes.unicode_minus": True, "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s, x=0.0, y=1.03):
    ax.text(x, y, "(%s)" % s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def wilson(k, n, z=1.0):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, np.clip(np.vstack([p - (m - h), (m + h) - p]), 0, None)


def spectra(cur, zoom):
    """cur: list of (label, v, y, thin curve, thick curve, sd of one channel, sB thin, sB thick, fine v, fine thin, fine thick); zoom: velocity window of the inset."""
    fig = plt.figure(figsize=(W, 4.7))
    gs = fig.add_gridspec(3, 2, height_ratios=[4.2, 1, 1], hspace=0, wspace=0.17, left=.09, right=.99, top=.90, bottom=.10)
    for k, (lab, v, y, f0, f1, sd, s0, s1, vf, g0, g1) in enumerate(cur):
        ax = fig.add_subplot(gs[0, k]); r1 = fig.add_subplot(gs[1, k], sharex=ax); r2 = fig.add_subplot(gs[2, k], sharex=ax)
        lo, hi = y.min(), y.max(); H = hi - lo
        ax.set_ylim(lo - 1.02 * H, hi + .05 * H); ax.set_xlim(-10.6, 10.6)
        zi = ax.inset_axes([.33, .10, .50, .37])
        for a, ms, w1, w0 in ((ax, 2.4, 1.4, .9), (zi, 3.4, 1.6, 1.3)):
            a.plot(v, y, "o", ms=ms, mfc="none", mec=G, mew=.6, label="Measured")
            a.plot(vf, g1, color=R, lw=w1, label="Thick absorber")
            a.plot(vf, g0, color=K, lw=w0, ls=(0, (4, 2)), label="Thin absorber")
        a, b = zoom[k]; m = (v > a) & (v < b); mf = (vf > a) & (vf < b)
        q0, q1 = min(y[m].min(), g0[mf].min(), g1[mf].min()), max(y[m].max(), g0[mf].max()); zi.set_xlim(a, b); zi.set_ylim(q0 - .06 * (q1 - q0), q1 + .08 * (q1 - q0))
        zi.tick_params(labelsize=8, length=2.5); zi.locator_params(axis="both", nbins=4); ax.add_patch(plt.Rectangle((a, zi.get_ylim()[0]), b - a, np.diff(zi.get_ylim())[0], fill=False, ec=G, lw=.7, zorder=5))
        for xd, xf in ((a, 0), (b, 1)):
            ax.add_artist(ConnectionPatch((xd, zi.get_ylim()[0]), (xf, 1), "data", "axes fraction", axesA=ax, axesB=zi, color=G, lw=.7))
        ax.set_yticks([t for t in np.arange(-4, .6, .5) if lo - .04 * H <= t <= hi])
        ax.set_title(lab); letter(ax, "ab"[k]); ax.tick_params(labelbottom=False)
        for rr, f, col, nm in ((r1, f0, K, "Thin"), (r2, f1, R, "Thick")):
            rr.axhspan(-2, 2, color=BAND, lw=0); rr.axhline(0, color=G, lw=.6)
            rr.plot(v, (y - f) / sd, color=col, lw=.7); rr.set_ylim(-7, 7); rr.set_yticks([-4, 0, 4])
            if k == 0:
                rr.set_ylabel(nm)
        r1.tick_params(labelbottom=False); r2.set_xlabel("Velocity (mm s$^{-1}$)")
        if k == 0:
            ax.set_ylabel("Transmission change (%)"); h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.54, 1.01), ncols=3)
    return fig


def noise(d):
    fig, ax = plt.subplots(2, 2, figsize=(W, 5.0), gridspec_kw=dict(wspace=.26, hspace=.36, left=.08, right=.99, top=.96, bottom=.09)); ax = ax.ravel()
    L = np.arange(7); a = d["acf_sim"]
    ax[0].axhline(0, color=LG, lw=.6)
    ax[0].fill_between(L, *np.percentile(a, [2.5, 97.5], axis=0), color=LG, lw=0, label="Simulated, 95 % of draws")
    for i, s in enumerate(d["acf_real"]):
        if i != 1:
            ax[0].plot(L, s, color=K, lw=.7, marker="o", ms=2.2, label="Five measured" if i == 0 else None)
    ax[0].plot(L, d["acf_real"][1], color=R, lw=1.2, marker="s", ms=3.5, label="Measured, 800 °C")
    ax[0].plot(L, np.r_[1, .454, np.zeros(5)], ls="none", marker="_", ms=13, mew=1.6, color=K, label="Theory")
    ax[0].set(xlabel="Lag (channels)", ylabel="Autocorrelation", ylim=(-.2, 1.08)); ax[0].legend(loc="upper right", handlelength=1.6)
    n = np.bincount(d["orders"], minlength=8)[:8]
    ax[1].bar(np.arange(8), n, .62, color=LG, ec=K, lw=.8)
    x = np.array([4, 5, 3, 3]); lab = ["0.125", "0.25", "0.375", "0.50"]; seen = {}
    for xx, l in zip(x, lab):
        seen.setdefault(xx, []).append(l)
    for xx, l in seen.items():
        ax[1].plot(xx, n[xx] + 5, "v", color=R, ms=5); ax[1].text(xx, n[xx] + 9, ",\n".join(l), ha="center", va="bottom", color=R, fontsize=8, linespacing=1.0)
    ax[1].set(xlabel="Autoregressive order chosen by BIC", ylabel="Simulated folds (of 200)", ylim=(0, 124), xlim=(-.6, 7.6)); ax[1].set_xticks(range(8)); ax[1].set_yticks([0, 25, 50, 75, 100])
    nm, v = [n.replace("1200 °C", "‘1200 °C’") for n in d["names_disp"]], d["disp"]
    lo, hi = np.percentile(d["sim"], [2.5, 97.5])
    ax[2].axvspan(lo, hi, color=BAND, lw=0); ax[2].axvline(1, color=G, lw=.8, ls=(0, (4, 2)))
    ax[2].plot(v, np.arange(9)[::-1], "o", color=K, ms=4.5); ax[2].set_yticks(np.arange(9)[::-1], nm); ax[2].set_ylim(-.7, 8.7)
    ax[2].set(xlabel="Mean squared sweep difference\n(Poisson variance = 1)", xlim=(.6, 1.4))
    ax[2].tick_params(axis="y", length=0)
    b = 1.96 / np.sqrt(512); ax[3].axhspan(-b, b, color=BAND, lw=0); ax[3].axhline(0, color=LG, lw=.6)
    for s, c, m, ls, l in zip(d["d3"], (G, K, R), ("^", "s", "o"), (":", "--", "-"), ("Folded residuals", "Fold covariance removed", "AR(5) removed")):
        ax[3].plot(L, s, color=c, marker=m, ms=4, lw=1, ls=ls, label=l)
    ax[3].set(xlabel="Lag (channels)", ylabel="Autocorrelation", ylim=(-.2, 1.08)); ax[3].legend(loc="upper right", title="LaFeO$_3$, 800 °C", alignment="left")
    for i, s in enumerate("abcd"):
        letter(ax[i], s)
    return fig


def coverage(cells):
    """cells: list of (title, [names], {method: (k68, k95)}, n)."""
    w = [len(c[1]) for c in cells]
    fig, ax = plt.subplots(2, len(cells), figsize=(W, 3.9), sharex="col", sharey="row", gridspec_kw=dict(width_ratios=w, wspace=0.04, hspace=0.07, left=.09, right=.995, top=.90, bottom=.08))
    M = (("ols", "Ordinary least squares", "^", G, "white"), ("ar", "AR($p$) covariance", "s", K, "white"), ("fold_prof", "Fold covariance", "o", R, R))
    for j, (ti, nm, dat, n) in enumerate(cells):
        x = np.arange(len(nm))
        for i, (nom, yl) in enumerate(((.683, (.36, .82)), (.95, (.66, 1.02)))):
            a = ax[i, j]; h = np.sqrt(nom * (1 - nom) / n)
            a.axhspan(nom - 1.96 * h, nom + 1.96 * h, color=BAND, lw=0); a.axhline(nom, color=G, lw=.8, ls=(0, (4, 2)))
            for q, (m, l, mk, c, f) in enumerate(M):
                p, e = wilson(dat[m][i], n)
                a.errorbar(x + (q - 1) * .24, p, yerr=e, fmt=mk, ms=4.3, color=c, mfc=f, mew=1, lw=.9, label=l)
            a.set_ylim(*yl); a.set_xlim(-.6, len(nm) - .4); a.set_xticks(x, nm); a.tick_params(axis="x", length=0)
        ax[0, j].set_title("%s\n$n$ = %d" % (ti, n), loc="center"); letter(ax[0, j], "abcd"[j], x=0, y=1.21)
    ax[0, 0].set_ylabel("Coverage of the\n68.3 % interval"); ax[1, 0].set_ylabel("Coverage of the\n95 % interval")
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, .035), ncols=3)
    return fig


def network(s, sd):
    P = ((1, "$B_1$"), (5, "$B_2$"), (8, "$f_2$"))
    sets = ("inprior", "f2", "dB", "B1", "all"); labs = ("None", "$f_2$", "$ΔB$", "$B_1$", "All three")
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.5), gridspec_kw=dict(wspace=.08, width_ratios=[1.05, 1, 1, 1], left=.04, right=.92)); y = np.arange(3)[::-1]
    Y = s["inprior_Y"]
    for k, (src, key, l, mk, c, f) in enumerate((("n", "inprior_mu", "Network", "o", R, R), ("b", "box_est", "Least squares, bounded", "D", K, "white"), ("l", "inprior_est", "Least squares", "s", K, K))):
        e = [np.sqrt(np.mean((s[key][:, j] - Y[:, j]) ** 2)) / sd[i] for i, (j, _) in enumerate(P)]
        ax[0].plot(e, y + (1 - k) * .22, mk, ms=4.5, color=c, mfc=f, mew=1, label=l)
    ax[0].set_yticks(y, [p[1] for p in P]); ax[0].set_ylim(-.6, 2.6); ax[0].tick_params(axis="y", length=0); ax[0].set(xlabel="RMSE / test-set SD", xlim=(0, None))
    for k, (j, nm) in enumerate(P):
        a = ax[k + 1]; x = np.arange(5); a.axhline(.683, color=G, lw=.8, ls=(0, (4, 2)))
        for q, (e, u, l, mk, c) in enumerate((("mu", "sd", "network", "o", R), ("est", "se", "least squares", "s", K))):
            n = [len(s[t + "_Y"]) for t in sets]
            h = [np.sum(np.abs(s["%s_%s" % (t, e)][:, j] - s[t + "_Y"][:, j]) < s["%s_%s" % (t, u)][:, j]) for t in sets]
            p, er = wilson(h, n); a.errorbar(x + (q - .5) * .26, p, yerr=er, fmt=mk, ms=4.3, color=c, lw=.9)
        a.axvline(.5, color=LG, lw=.6); a.set_ylim(0, 1); a.set_xlim(-.5, 4.5); a.set_xticks(x, labs, rotation=40, ha="right", rotation_mode="anchor"); a.set_title(nm)
        a.tick_params(axis="x", length=0)
        a.tick_params(labelleft=False, labelright=(k == 2))
    ax[3].yaxis.set_label_position("right"); ax[3].set_ylabel("Coverage of the 68.3 % interval"); ax[2].set_xlabel("Quantity with a shifted range")
    for i, t in enumerate("abcd"):
        letter(ax[i], t)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.48, -.13), ncols=3)
    return fig


def thickness(t, e_thin, e_thick, det, prof):
    """det: list of (label, [(k, n) per t bin]); prof: list of (label, t, dchi2, sB, dchi2 of the thin model)."""
    fig, ax = plt.subplots(2, 2, figsize=(W, 5.0), gridspec_kw=dict(wspace=.22, hspace=.36, left=.08, right=.99, top=.96, bottom=.09)); ax = ax.ravel()
    ed = np.array([.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.]); mid = .5 * (ed[1:] + ed[:-1]); mean = lambda e: [e[(t >= a) & (t < b)].mean() for a, b in zip(ed[:-1], ed[1:])]
    ax[0].axhline(0, color=G, lw=.6)
    ax[0].plot(t, e_thin, "o", ms=2.6, mfc="none", mec=G, mew=.6, label="Analysed as thin"); ax[0].plot(t, e_thick, "o", ms=2.0, color="#E39AA0", mew=0, label="Analysed as thick")
    ax[0].plot(mid, mean(e_thin), "s-", color=K, ms=4, lw=1.3, label="Thin, bin mean"); ax[0].plot(mid, mean(e_thick), "o-", color=R, ms=4, lw=1.3, label="Thick, bin mean")
    ax[0].set(xlabel="True thickness $t$", ylabel="Error in $σ_B$ (T)", ylim=(-.42, 1.12)); ax[0].set_yticks([-.25, 0, .25, .5]); ax[0].legend(loc="upper left", ncols=2, columnspacing=1, handletextpad=.4)
    for q, (l, kn) in enumerate(det):
        k, n = np.array(kn).T; p, er = wilson(k, n); x = np.arange(3) + (q - .5) * .3; c, mk = ((K, "s"), (R, "o"))[q]
        ax[1].errorbar(x, p, yerr=er, fmt=mk, color=c, ms=4.8, lw=1, label=l)
        for xx, pp, eu, kk, nn in zip(x, p, er[1], k, n):
            ax[1].text(xx, pp + eu + .025, "%d/%d" % (kk, nn), ha="center", va="bottom", fontsize=8, color=c)
    ax[1].set_xticks(range(3), ["0.5–2", "2–4", "4–7"]); ax[1].tick_params(axis="x", length=0)
    ax[1].set(xlabel="True thickness $t$", ylabel="Fraction where BIC prefers thick", ylim=(0, 1.38), xlim=(-.55, 2.55)); ax[1].set_yticks([0, .2, .4, .6, .8, 1]); ax[1].legend(loc="upper left")
    for (l, x, d, s, thin), c, ls, mk in zip(prof, (R, K), ("-", "--"), ("o", "s")):
        m = d <= 3.84; b = np.argmin(d)
        ax[2].plot(x, d, color=c, ls=ls, lw=1.3, label=l)
        ax[2].plot([0], [thin], mk, color=c, mfc="white", ms=5.5, mew=1.1, clip_on=False, zorder=5)        # thin model, fitted separately
        ax[3].plot(x[m], s[m], color=c, ls=ls, lw=1.3, marker=mk, markevery=[int(b - np.argmax(m))], ms=5.5, label=l)
    for lev, l in ((1, "68.3 %"), (3.84, "95 %")):
        ax[2].axhline(lev, color=G, lw=.7, ls=":"); ax[2].text(5.6, lev + .2, l, ha="center", va="bottom", fontsize=8)
    ax[2].set(xlabel="Fixed thickness $t$", ylabel="$Δχ^2$ above the best fit", ylim=(0, 22), xlim=(0, 10)); ax[2].legend(loc="upper right")
    ax[3].set(xlabel="Fixed thickness $t$", ylabel="Fitted $σ_B$ (T)", xlim=(0, 10), ylim=(0, 1.3)); ax[3].legend(loc="upper right")
    for i, s in enumerate("abcd"):
        letter(ax[i], s)
    return fig


def calibration(D):
    """D[abs][par] = dict(kind -> hits per true bin), n, widths per true bin {kind: medians}."""
    xl = ["0.05–0.15", "0.15–0.25", "0.25–0.35", "0.35–0.50"]
    fig = plt.figure(figsize=(W, 4.6)); x = np.arange(4)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, .20, 1, .42, 1], wspace=0, hspace=.24, left=.09, right=.995, top=.95, bottom=.12)
    ax = np.array([[fig.add_subplot(gs[i, 2 * j]) for j in range(3)] for i in range(2)])
    S = (("none", "No correction", "^", G, "white"), ("global", "One factor", "s", K, "white"), ("binned", "Factor chosen by estimated $f_2$", "o", R, R))
    for i, ab in enumerate(("thin", "thick")):
        d = D[ab]
        for j, (p, nm) in enumerate((("B2", "$B_2$"), ("f2", "$f_2$"))):
            a = ax[i, j]; a.axhline(.95, color=G, lw=.8, ls=(0, (4, 2)))
            for q, (k, l, mk, c, f) in enumerate(S):
                y, e = wilson(d[p][k], d["n"]); a.errorbar(x + (q - 1) * .22, y, yerr=e, fmt=mk, ms=4.3, color=c, mfc=f, mew=1, lw=.9, label=l)
            a.set(ylim=(.42, 1.04), xlim=(-.5, 3.5)); a.set_title("%s absorber, %s" % (ab.capitalize(), nm))
            if j == 0:
                a.set_ylabel("Coverage of the\n95 % interval")
        a = ax[i, 2]
        for q, (k, l, mk, c, f) in enumerate(S[1:]):
            a.plot(x + (q - .5) * .22, d["width"][k], mk, ms=4.8, color=c, mfc=f, mew=1)
        a.set(ylabel="Median width of the\n95 % interval of $B_2$ (T)", ylim=(0, 4.2)); a.set_yticks(range(5)); a.set_title("%s absorber, $B_2$" % ab.capitalize())
        for j in range(3):
            letter(ax[i, j], "abcdef"[3 * i + j]); ax[i, j].tick_params(axis="x", length=0); ax[i, j].set_xticks(x, [""] * 4) if i == 0 else None
    for j in range(3):
        ax[1, j].set_xticks(x, xl, rotation=30, ha="right", rotation_mode="anchor")
    ax[1, 1].set_xlabel("True weight of the second site, $f_2$")
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, -.03), ncols=3)
    return fig


def real(rows, net=True):
    """rows: list of (label, sB thin, se, sB thick, (lo, hi) from the profile, network thin, sd, network thick, sd, dBIC)."""
    fig, ax = plt.subplots(figsize=(W - .75, 2.9 if net else 2.3)); n = len(rows); y = np.arange(n)[::-1]
    for i, (l, s0, e0, s1, ci, m0, d0, m1, d1, bic) in enumerate(rows):
        if i % 2:
            ax.axhspan(y[i] - .5, y[i] + .5, color="#F3F3F3", lw=0)
        o = (.28, .10, -.10, -.28) if net else (.15, 0, -.15, 0)
        ax.errorbar(s0, y[i] + o[0], xerr=e0, fmt="s", color=K, ms=4.5, lw=1, label=("Thin, least squares" if net else "Thin absorber, ± one standard error") if i == 0 else None)
        if net:
            ax.errorbar(m0, y[i] + o[1], xerr=d0, fmt="s", color=K, mfc="white", ms=4, lw=.8, label="Thin, network" if i == 0 else None)
        ax.errorbar(s1, y[i] + o[2], xerr=[[s1 - ci[0]], [ci[1] - s1]], fmt="o", color=R, ms=4.8, lw=1, label=("Thick, least squares" if net else "Thick absorber, 68.3 % profile range") if i == 0 else None)
        if net:
            ax.errorbar(m1, y[i] + o[3], xerr=d1, fmt="o", color=R, mfc="white", ms=4.2, lw=.8, label="Thick, network" if i == 0 else None)
        ax.text(1.02, y[i], ("%+.1f" % bic).replace("-", "\u2212"), transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9)
    ax.text(1.02, n - .42, "$Δ$BIC", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows]); ax.tick_params(axis="y", length=0); ax.set_ylim(-.5, n - .5)
    ax.set(xlabel="Width of the field distribution, $σ_B$ (T)", xlim=(0, 1.3)); ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=4, columnspacing=1.2, handletextpad=.3)
    return fig

# ------------------------------------------------------------------ data
SIX = ("LaFeO3_600", "LaFeO3_800", "LaFeO3_1000", "LFO1200_raw", "La0.875Y0.125FeO3", "La0.75Y0.25FeO3")
SIX_LABELS = ("LaFeO$_3$, 600 °C", "LaFeO$_3$, 800 °C", "LaFeO$_3$, ‘1000 °C’", "LaFeO$_3$, ‘1200 °C’",
              "La$_{0.875}$Y$_{0.125}$FeO$_3$", "La$_{0.75}$Y$_{0.25}$FeO$_3$")


def data_spectra():
    import models as M
    from fit_real_week1 import load
    data = load(); out = []
    w = (FD.FP_DEFAULT - 512.5) % 1                 # interpolation weight of the fold
    var = w ** 2 + (1 - w) ** 2                     # interior variance over folded counts, 0.524
    for name in ("LaFeO3_800", "La0.75Y0.25FeO3"):
        v, y, B = data[name]; vf = np.linspace(v.min(), v.max(), 6000); f = {}
        for thick in (False, True):
            row = T.real_row(name, "D", thick); q, c = row["q_ar"], row["c_ar"]     # background under the AR covariance
            th, a, t = M.unpack("D", q, thick)
            f[thick] = [100 * (M.counts(x, "D", th, a, c, t) / B - 1) for x in (v, vf)] + [q[2]]
        sd = 100 * np.sqrt(var * np.mean(B * (1 + y / 100))) / B
        out.append((SIX_LABELS[SIX.index(name)], v, y, f[False][0], f[True][0], sd, f[False][2], f[True][2],
                    vf, f[False][1], f[True][1]))
    return out


def data_coverage():
    cells = []
    for name, title, fam in (("D_thin__thin", "Distribution, thin", "D"), ("D_thick__thick", "Distribution, thick", "D"),
                             ("T_thin__thin", "Two sites, thin", "T"), ("T_thick__thick", "Two sites, thick", "T")):
        s = T.starts(name); n = len(s["est"]); d = {}
        for m in ("ols", "ar", "fold_prof"):
            r = np.array([T.ratio(s, m, j) for _, j in T.PARS[fam]])
            d[m] = ((r <= 1).sum(1), (r <= 1.96).sum(1))
        cells.append((title, [T.TEX[p] for p, _ in T.PARS[fam]], d, n))
    return cells


def data_thickness():
    a, b = T.starts("D_thick__thin"), T.starts("D_thick__thick"); n = len(b["est"])
    det = [("Baseline %s 8×10$^5$ counts" % w, k) for w, k in zip(("below", "above"), T.bic_bins())]
    prof = []
    for name in ("LaFeO3_800", "La0.75Y0.25FeO3"):
        r = T.PROFILES[name]; g, c, q = r["t5"]
        prof.append((SIX_LABELS[SIX.index(name)], g, (c - r["sb"]) / r["s2"], q[:, 2], (r["thin"][1] - r["sb"]) / r["s2"]))
    k = T.METHODS.index("fold_prof"); tr = b["truth"]
    return tr[:, 6], a["est"][:n, k, 2] - tr[:, 2], b["est"][:, k, 2] - tr[:, 2], det, prof


def data_calibration():
    out = {}
    for ab in ("thin", "thick"):
        r = T.calibrated(ab); b = r["true_bin"]
        out[ab] = {p: {m: [int(r["hit"][p][m][b == k].sum()) for k in range(4)] for m in T.MODES} for p in ("B2", "f2")}
        out[ab]["n"] = np.bincount(b, minlength=4)
        out[ab]["width"] = {m: [np.median(r["width"]["B2"][m][b == k]) for k in range(4)] for m in ("global", "binned")}
    return out


def data_real():
    neu = np.load("results/real_neural.npy", allow_pickle=True); rows = []
    for name, label in zip(SIX, SIX_LABELS):
        thin, thick = T.real_row(name, "D", False), T.real_row(name, "D", True); r = T.PROFILES[name]
        nn = {w: [x for x in neu if x["name"] == name and x["gen"] == "D_" + w and x["par"] == "sB"][0] for w in ("thin", "thick")}
        rows.append((label, thin["q_ar"][2], thin["se_ar"][2], r["qb"][2], T.profile_range(r, "sB", 1.0)[:2],
                     nn["thin"]["net"], nn["thin"]["sd"], nn["thick"]["net"], nn["thick"]["sd"],
                     thin["bic_ar"] - thick["bic_ar"]))
    return rows


def main():
    style(); os.makedirs("figures", exist_ok=True)
    sh = np.load("results/neural_shift.npz"); sd = [sh["inprior_Y"][:, j].std() for j in (1, 5, 8)]
    rows = data_real()
    for name, fig in (("figure_1", noise(np.load("results/noise_parts.npz"))), ("figure_2", coverage(data_coverage())),
                      ("figure_3", thickness(*data_thickness())), ("figure_4", calibration(data_calibration())),
                      ("figure_5", spectra(data_spectra(), ((1.25, 2.2), (1.2, 2.2)))), ("figure_6", real(rows, False)),
                      ("figure_S1", network(sh, sd)), ("figure_S2", real(rows, True))):
        for ext in ("pdf", "png"):
            fig.savefig("figures/%s.%s" % (name, ext), metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig); print(name)


if __name__ == "__main__":
    main()
