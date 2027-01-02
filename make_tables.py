"""
make_tables.py -- every results table of the paper and its supplement, computed
from results/, and the main numbers quoted in the text.

Usage: python make_tables.py
Output: tables/table_3.csv ... table_S14.csv and tables/numbers_in_text.txt
(tables 1, 2 and S1 describe the input: see README.md, simulator.py and the scripts)
"""
import csv
import os
import numpy as np

import paper_results as R

METHOD_COLS = ["raw_poisson", "raw_weighted", "exact_mean", "fold", "ar", "ols"]
RAW_ROWS = [("Distribution thin", "Dthin", "B0", 1), ("Distribution thin", "Dthin", "sB", 2),
            ("Distribution thick", "Dthick", "B0", 1), ("Distribution thick", "Dthick", "sB", 2),
            ("Two-site thin", "Tthin", "B1", 1), ("Two-site thin", "Tthin", "B2", 5),
            ("Two-site thin", "Tthin", "f2", 8)]
SETS = [("Distribution thin", "D_thin__thin"), ("Distribution thick", "D_thick__thick"),
        ("Two-site thin", "T_thin__thin"), ("Two-site thick", "T_thick__thick")]
SPECTRA = [("LaFeO3 600 C", "LaFeO3_600"), ("LaFeO3 800 C", "LaFeO3_800"),
           ("LaFeO3 '1000 C'", "LaFeO3_1000"), ("LaFeO3 '1200 C'", "LFO1200_raw"),
           ("La0.875Y0.125FeO3", "La0.875Y0.125FeO3"), ("La0.75Y0.25FeO3", "La0.75Y0.25FeO3")]
TRUE_BINS = ["< 0.15", "0.15-0.25", "0.25-0.35", ">= 0.35"]      # a limit belongs to the higher bin
EST_BINS = ["< 0.15", "0.15-0.25", "0.25-0.35", ">= 0.35"]
pair = lambda c: "%.3f/%.3f" % tuple(c)
T_OUT = {}


def write(name, header, rows):
    T_OUT[name] = [header] + rows
    with open("tables/table_%s.csv" % name, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)


def raw_against_folded():
    """Tables 3, S2 and S3. In the older file ar and ols are kept; the rest is raw_exchange.py."""
    from eval_classical import canon

    def load(path, fam):
        d = np.load(path)
        q = np.array([[canon(fam, e, s) for e, s in zip(E, S)] for E, S in zip(d["est"], d["se"])])
        return [str(m) for m in d["methods"]], q[:, :, 0], q[:, :, 1], d["truth"]
    cov, med = [], []
    for label, cell, par, j in RAW_ROWS:
        c, m = {}, {}
        for path in ("raw_exchange", "rawbench"):
            names, est, se, truth = load("results/%s__%s.npz" % (path, cell), cell[0])
            for k, n in enumerate(names):
                if path == "raw_exchange" or n in ("ar", "ols"):
                    e = np.abs(est[:, k, j] - truth[:, j])
                    c[n] = (np.mean(e <= se[:, k, j]), np.mean(e <= 1.96 * se[:, k, j])); m[n] = np.median(e)
        cov.append([label, par] + [pair(c[n]) for n in METHOD_COLS])
        med.append([label, par] + ["%.3f" % m[n] for n in METHOD_COLS])
    write("S2", ["set", "parameter"] + METHOD_COLS, cov)
    write("S3", ["set", "parameter"] + METHOD_COLS, med)
    write("3", ["set", "parameter", "raw_poisson", "fold", "ar", "ols"], [r[:3] + r[5:] for r in cov])


def calibration():
    """Tables 4 and S6-S10."""
    t4, s6, s7, s8, s9, s10 = [], [], [], [], [], []
    for ab in ("thin", "thick"):
        c = R.calibrated(ab); A = ab.capitalize(); allspec = np.ones(len(c["true_bin"]), bool)
        for L in R.Z:
            for p in ("d1", "B1", "B2", "f2"):
                kb, kg = c["factors"][L, p]
                s6.append(["%s, %g %%" % (A, 100 * L), p] + ["%.2f" % x for x in np.r_[kb, kg]])
        for lab, m in [(TRUE_BINS[k], c["true_bin"] == k) for k in range(4)] + [("all", allspec)]:
            n = int(m.sum())
            h = {p: [int(c["hit"][p][q][m].sum()) for q in R.MODES] for p in ("B2", "f2")}
            w = ["%.2f" % np.median(c["width"]["B2"][q][m]) for q in ("global", "binned")]
            s7.append([A + ", " + lab, n] + h["B2"] + w)
            s8.append([A + ", " + lab, n] + h["f2"])
            if lab in ("< 0.15", "all"):
                t4.append([A + ", " + lab, n] + ["%.3f" % (x / n) for x in h["B2"]] + w)
        for k in range(4):
            m = c["est_bin"] == k
            s9.append([A + ", " + EST_BINS[k], int(m.sum())] + [int(c["hit"][p][q][m].sum()) for p in ("B2", "f2") for q in R.MODES])
            s10.append([A + ", " + EST_BINS[k]] + ["%d/%d" % (c["hit"]["B2"]["binned"][k2].sum(), k2.sum()) for i in range(4) for k2 in [m & (c["true_bin"] == i)]])
    modes = ["no correction", "one factor", "factor by f2_hat"]
    widths = ["width one factor (T)", "width factor by f2_hat (T)"]
    write("4", ["spectra by true f2", "n"] + modes + widths, t4)
    write("S6", ["absorber, level", "parameter"] + EST_BINS + ["all"], s6)
    write("S7", ["absorber, true f2", "n"] + modes + widths, s7)
    write("S8", ["absorber, true f2", "n"] + modes, s8)
    write("S9", ["absorber, estimated f2", "n"] + [p + " " + m for p in ("B2", "f2") for m in modes], s9)
    write("S10", ["absorber, estimated f2 (B2 covered/spectra)"] + ["true " + b for b in TRUE_BINS], s10)


def coverage_table():
    rows = []
    for label, name in SETS:
        d = R.starts(name)
        for p, j in R.PARS[name[0]]:
            rows.append([label, p] + [pair(R.coverage(d, m, j)) for m in ("ols", "ar", "fold_prof")])
    write("S4", ["set", "parameter", "ols", "ar", "fold covariance"], rows)


def optimiser_starts():
    rows = []
    for label, name in SETS:
        d = np.load("results/rq1__%s.npz" % name.split("__")[0])
        best = np.minimum(np.minimum(d["ss_rand"].min(1), d["ss_nn"]), d["ss_truth"])
        ok = (d["ss_rand"] - best[:, None]) / d["s2"][:, None] < 0.1
        nn = (d["ss_nn"] - best) / d["s2"] < 0.1
        rows.append([label, "%.2f" % ok.mean()] + ["%.2f" % ok[:, :k].any(1).mean() for k in (2, 4, 8)]
                    + ["%.2f" % nn.mean(), "%.0f" % (100 * (1 - d["nfev_nn"].mean() / d["nfev_rand"].mean()))])
    write("S5", ["set", "1 random start", "best of 2", "best of 4", "best of 8", "network start", "evaluations saved (%)"], rows)


def measured():
    """Tables 5, S11 and S12."""
    t5, s11, src = [], [], {}
    for label, name in SPECTRA:
        thin, thick, r = R.real_row(name, "D", False), R.real_row(name, "D", True), R.PROFILES[name]
        a, b = thin["q_ar"], thick["q_ar"]

        def rng(key, f):
            lo, hi, open_ = R.profile_range(r, key, 3.84)
            return "[< %s]" % (f % hi) if open_ else "[%s, %s]" % (f % lo, f % hi)
        t5.append([label, "%.3f ± %.3f" % (b[1], thick["se_ar"][1]), "%.2f ± %.2f" % (a[2], thin["se_ar"][2]), "%.2f %s" % (r["qb"][2], rng("sB", "%.2f")),
                   "%.1f %s" % (r["qb"][6], rng("t5", "%.1f")), "%+.1f" % (thin["bic_ar"] - thick["bic_ar"])])
        s11.append([label, thick["p"], "%.3f" % a[1], "%.3f" % b[1], "%.2f" % a[2], "%.2f" % b[2], "%.1f" % (100 * (1 - b[2] / a[2]))])
        for g, q, ss in r["src"]:
            d = (ss - r["sb"]) / r["s2"]
            src.setdefault(g, []).append("%.3f%s (%s)" % (q[2], "*" if q[4] < 0.0971 else "", "0" if g == 0.12 else "%+.2f" % d))
    write("5", ["spectrum", "B0 thick (T)", "sigma_B thin (T)", "sigma_B thick (T)", "t", "delta BIC"], t5)
    write("S11", ["spectrum", "p", "B0 thin (T)", "B0 thick (T)", "sigma_B thin (T)", "sigma_B thick (T)", "decrease (%)"], s11)
    write("S12", ["source width (mm/s)"] + [l for l, _ in SPECTRA],
          [["%.3f" % g] + src[g] for g in (0.097, 0.11, 0.12, 0.13, 0.15, 0.17, 0.20)])


def network():
    d = np.load("results/neural_shift.npz"); Y = d["inprior_Y"]; rows = []
    for p, jy, jn in network_columns():
        e = [d["inprior_mu"][:, jn] - Y[:, jy], d["box_est"][:, jy] - Y[:, jy], d["inprior_est"][:, jy] - Y[:, jy]]
        rows.append([p] + ["%.3f (%.3f)" % (np.sqrt(np.mean(x ** 2)), np.median(np.abs(x))) for x in e])
    write("S13", ["parameter", "network", "least squares, confined", "least squares"], rows)


def network_columns():
    """parameter, column in the truths and least-squares estimates, column in the network output"""
    return [("B1", 1, 1), ("B2", 5, 5), ("f2", 8, 8)]


def score(e, s, t):
    """mean error, median |error|, RMSE, hits at 68.3 % and 95 %"""
    d, r = e - t, np.abs(e - t) / s
    return d.mean(), np.median(np.abs(d)), np.sqrt(np.mean(d ** 2)), int(np.sum(r <= 1)), int(np.sum(r <= 1.96))


def selection_rows(gen="D_thick", low=False, limit=0):
    t, ((e0, s0), (e1, s1)), d = R.selection(gen, low); p = d > limit; rule = (np.where(p, e1, e0), np.where(p, s1, s0))
    return [("All, always thin", *score(e0, s0, t), len(t)), ("All, chosen by BIC", *score(*rule, t), len(t)), ("All, always thick", *score(e1, s1, t), len(t)),
            ("BIC keeps thin, thin fit", *score(e0[~p], s0[~p], t[~p]), int(np.sum(~p))), ("BIC keeps thin, thick fit", *score(e1[~p], s1[~p], t[~p]), int(np.sum(~p))),
            ("BIC prefers thick, thin fit", *score(e0[p], s0[p], t[p]), int(p.sum())), ("BIC prefers thick, thick fit", *score(e1[p], s1[p], t[p]), int(p.sum()))]


LOW_ROWS = [("Distribution thin, fitted as thin", "D_thin", "thin", "B0", 1), ("Distribution thin, fitted as thin", "D_thin", "thin", "sB", 2),
            ("Distribution thick, fitted as thick", "D_thick", "thick", "B0", 1), ("Distribution thick, fitted as thick", "D_thick", "thick", "sB", 2),
            ("Distribution thick, fitted as thin", "D_thick", "thin", "sB", 2),
            ("Two-site thin, fitted as thin", "T_thin", "thin", "B1", 1), ("Two-site thin, fitted as thin", "T_thin", "thin", "B2", 5), ("Two-site thin, fitted as thin", "T_thin", "thin", "f2", 8)]


def controls():
    """Tables S15 (profiles), S16 (model chosen by BIC) and S17 (low counts)."""
    c, f2, _ = R.profile_comparison(); rows = []
    for lab, p, m in (("B1", "B1", f2 > 0), ("B2", "B2", f2 > 0), ("f2", "f2", f2 > 0), ("B2, f2 < 0.15", "B2", f2 < 0.15)):
        x = c[p]; rows.append([lab, int(m.sum())] + [int(x[k][m].sum()) for k in ("main", "final", "profile")]
                              + [int(np.sum((x["profile"] & ~x["final"])[m])), int(np.sum((~x["profile"] & x["final"])[m])), int(x["open"][m].sum())])
    write("S15", ["parameter", "n", "SE, main test", "SE, final minimum", "profile", "gained", "lost", "open at a bound"], rows)
    write("S16", ["spectra and rule", "n", "mean error (T)", "median absolute error (T)", "RMSE (T)", "68.3 % coverage", "95 % coverage"],
          [[l, n, "%+.3f" % a if abs(a) >= 5e-4 else "0.000", "%.3f" % b, "%.3f" % q, "%.3f" % (h / n), "%.3f" % (k / n)] for l, a, b, q, h, k, n in selection_rows()])
    rows = []
    for lab, gen, ana, p, j in LOW_ROWS:
        d = R.load("low_counts__" + gen); main = R.starts("%s__%s" % (gen, ana)); n = len(d["truth"])
        assert np.allclose(main["truth"][:n], d["truth"])
        low = lambda m: pair([np.mean(np.abs(d["est_" + ana][:, m, j] - d["truth"][:, j]) <= z * d["se_" + ana][:, m, j]) for z in (1, 1.96)])
        x = R.ratio(main, R.FOLD, j, n)
        rows.append([lab, p, pair((np.mean(x <= 1), np.mean(x <= 1.96))), low(R.FOLD), low(1), low(0), "%+.3f" % np.mean(d["est_" + ana][:, R.FOLD, j] - d["truth"][:, j])])
    write("S17", ["spectra", "parameter", "main level, fold cov.", "low, fold cov.", "low, ar", "low, ols", "mean error, low"], rows)


def text_numbers(boot=20000):
    out = []
    say = lambda s, *a: out.append(s % a if a else s)
    pc = lambda c: "%.1f/%.1f %%" % (100 * c[0], 100 * c[1])
    F = R.FOLD

    say("SECTION 3.1")
    n = np.load("results/noise_parts.npz")
    a = n["acf_sim"][:, 1]
    say("  lag-1 correlation of 200 simulated folds: %.3f +- %.3f (expected 0.454)", a.mean(), a.std(ddof=1))
    say("  AR orders chosen for them (order: folds): %s", ", ".join("%d: %d" % (k, c) for k, c in enumerate(np.bincount(n["orders"])) if c))
    say("  lag-1 correlation of residuals, six measured spectra: %.2f-%.2f", n["acf_real"][:, 1].min(), n["acf_real"][:, 1].max())
    say("  800 C: lag-1 %.2f raw, %.2f after the fold covariance, %.2f after AR(%d)", *n["d3"][:, 1], n["p800"])
    chi = [R.real_row(s, "D", True)["chi2dof_fold"] for _, s in SPECTRA]
    say("  reduced chi2 with the fold covariance, measured spectra: %.2f-%.2f", min(chi), max(chi))
    say("  dispersion index of the nine raw files: %.2f-%.2f; 95 %% of simulated records %.2f-%.2f",
        n["disp"].min(), n["disp"].max(), *np.percentile(n["sim"], [2.5, 97.5]))

    say("SECTIONS 2.4 AND 3.2")
    import prior_starts as PS
    import simulator as S
    for name in ("D_thin__thin", "D_thick__thin", "T_thin__thin", "T_thick__thick", "T_calib_thin__thin", "T_calib_thick__thick"):
        fam, th, _, base, n0, _ = PS.SETS[name]
        k = [base + i for i in range(n0) if S.draw(np.random.default_rng(base + i), fam, th)["a"] >= 0.45 - 1e-12]
        say("  %s: amplitude limited to 0.45 in %d of %d spectra %s", name, len(k), n0, k or "")
    from eval_classical import canon
    for cell, ps in (("Dthin", R.PARS["D"][1:3]), ("Dthick", R.PARS["D"][1:3]), ("Tthin", R.PARS["T"][1:])):
        x = np.load("results/raw_exchange__%s.npz" % cell); t = x["truth"]
        q = {m: np.array([canon(cell[0], e[k], s[k]) for e, s in zip(x["est"], x["se"])]) for k, m in ((0, "raw"), (3, "fold"))}
        for p, j in ps:
            for z, l in ((1, "68.3"), (1.96, "95")):
                hit = {m: np.abs(v[:, 0, j] - t[:, j]) <= z * v[:, 1, j] for m, v in q.items()}
                say("  %s %s, %s %%: fold minus raw %+.3f [%+.3f, %+.3f]; covered by the folded fit only %d, by the raw fit only %d", cell, p, l, *R.paired_difference(hit["fold"], hit["raw"]))
        if cell == "Dthin":
            say("  Dthin B0 RMSE: raw %.4f T, fold %.4f T", *[np.sqrt(np.mean((q[m][:, 0, 1] - t[:, 1]) ** 2)) for m in ("raw", "fold")])

    say("SECTION 3.3")
    D, W, T, U = [R.starts(s) for _, s in SETS]
    say("  median SE of B0, distribution thin: OLS %.4f T, fold %.4f T", np.median(D["se"][:, 0, 1]), np.median(D["se"][:, F, 1]))
    say("  median ratio of the two within a spectrum: %.2f", np.median(D["se"][:, F, 1] / D["se"][:, 0, 1]))
    rat = [np.median(d["se"][:, F, j] / d["se"][:, 0, j]) for d, f in ((D, "D"), (W, "D"), (T, "T"), (U, "T")) for _, j in R.PARS[f]]
    say("  the same over all sets and parameters: %.2f-%.2f", min(rat), max(rat))
    ind = {s: R.starts(s + "__indep") for _, s in SETS}
    for what, fam in (("distribution model", "D"), ("two sites, delta1 and B1", "T")):
        c = np.array([R.coverage(ind[s], "ols", j) for _, s in SETS if s[0] == fam for p, j in R.PARS[fam] if p not in ("B2", "f2")])
        say("  OLS on independent noise, %s: %.1f-%.1f / %.1f-%.1f %%", what, *(100 * np.array([c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()])))
    for p, j in (("B2", 5), ("f2", 8)):
        say("  OLS on independent noise, %s: thin %s, thick %s", p, pc(R.coverage(ind["T_thin__thin"], "ols", j)), pc(R.coverage(ind["T_thick__thick"], "ols", j)))
    e = T["est"][:, F, 5] - T["truth"][:, 5]; f2 = T["truth"][:, 8]; r = R.ratio(T, F, 5)
    say("  B2, two-site thin: median |error| %.2f T, median SE %.2f T, RMSE %.2f T, errors above 2 T in %d spectra",
        np.median(np.abs(e)), np.median(T["se"][:, F, 5]), np.sqrt(np.mean(e ** 2)), np.sum(np.abs(e) > 2))
    say("  B2 68 %% coverage: f2 < 0.2 %.0f %% (%d spectra), f2 > 0.35 %.0f %%", 100 * np.mean(r[f2 < .2] <= 1), np.sum(f2 < .2), 100 * np.mean(r[f2 > .35] <= 1))
    p = np.load("results/profile_prior__T_thin__thin.npz"); n0 = len(p["est"])
    say("  %d thin spectra, scans that found a lower minimum: %d", n0, np.sum(p["restarts"] > 0))
    for k, j in enumerate(p["pars"]):
        nm = {i: q for q, i in R.PARS["T"]}[j]; t = p["truth"][:, j]; x = R.ratio(T, F, j, n0); L = p["limits"][:, k]
        hit = [(t >= L[:, l, 0]) & (t <= L[:, l, 1]) for l in (0, 1)]
        say("  %s: profile %s, standard error of the main test %s; hits at 95 %% %d and %d; 95 %% intervals open at a fitting bound %d; site labels cross inside %d", nm, pc([h.mean() for h in hit]), pc((np.mean(x <= 1), np.mean(x <= 1.96))), hit[1].sum(), np.sum(x <= 1.96), np.sum((L[:, 1, 2] + L[:, 1, 3]) > 0), np.sum(L[:, 1, 4] > 0))
        w = p["truth"][:, 8] < 0.15; say("     true f2 < 0.15 (%d spectra): profile %d, standard error %d at 95 %%; median width %.2f against %.2f", w.sum(), hit[1][w].sum(), np.sum(x[w] <= 1.96), np.median((L[:, 1, 1] - L[:, 1, 0])[w]), np.median(3.92 * T["se"][:n0, F, j][w]))

    say("SECTION 3.4")
    A = R.starts("D_thick__thin"); t = A["truth"][:, 6]; e = A["est"][:, F, 2] - A["truth"][:, 2]
    for lo, hi in ((0.5, 2), (2, 4), (4, 7.01)):
        x = e[(t >= lo) & (t < hi)]
        say("  sigma_B error of the thin model, t %g-%g: %+.3f +- %.3f T (%d spectra)", lo, min(hi, 7), x.mean(), x.std(ddof=1) / len(x) ** .5, len(x))
    say("  all: mean %+.3f T, largest %.2f T, median SE %.3f T; coverage by method %s", e.mean(), np.abs(e).max(), np.median(A["se"][:, F, 2]), ", ".join(pc(R.coverage(A, m, 2)) for m in ("ols", "ar", "fold_prof")))
    say("  B0 of the thin model: bias %+.3f T, coverage %s", np.mean(A["est"][:, F, 1] - A["truth"][:, 1]), pc(R.coverage(A, F, 1)))
    say("  thick model on thick spectra: sigma_B bias %+.3f T, coverage %s", np.mean(W["est"][:, F, 2] - W["truth"][:, 2]), pc(R.coverage(W, F, 2)))
    B = R.starts("D_thin__thick"); m = len(B["est"]); e1 = B["est"][:, F, 2] - B["truth"][:, 2]; e0 = D["est"][:m, F, 2] - D["truth"][:m, 2]
    say("  thin spectra (%d): sigma_B RMSE %.3f T thin model, %.3f T thick model; thick model bias %+.3f T, coverage %s", m, np.sqrt(np.mean(e0 ** 2)), np.sqrt(np.mean(e1 ** 2)), e1.mean(), pc(R.coverage(B, F, 2)))
    b = R.bic(); say("  BIC prefers the thick model for %d of 200 thick spectra, by more than 6 for %d, and for %d of 200 thin spectra", np.sum(b["dbic"] > 0), np.sum(b["dbic"] > 6), np.sum(R.bic("D_thin")["dbic"] > 0))
    lowc, high = R.bic_bins()
    say("  by t (0.5-2, 2-4, 4-7): %s", ", ".join("%d of %d" % (x[0] + y[0], x[1] + y[1]) for x, y in zip(lowc, high)))
    say("  baseline below / above 8e5 counts: %d of %d / %d of %d", *[sum(x[i] for x in q) for q in (lowc, high) for i in (0, 1)])
    X = R.starts("T_thin__thick"); m = len(X["est"]); rm = lambda d, j, n=None: np.sqrt(np.mean((d["est"][:n, F, j] - d["truth"][:n, j]) ** 2))
    for p, j in R.PARS["T"][1:]:
        md = lambda d: np.median(np.abs(d["est"][:m, F, j] - d["truth"][:m, j]))
        say("  two sites, thin spectra (%d), thin / thick model: %s RMSE %.3f/%.3f, median |error| %.3f/%.3f, 95 %% coverage %.1f/%.1f %%", m, p, rm(T, j, m), rm(X, j), md(T), md(X),
            100 * np.mean(R.ratio(T, F, j, m) <= 1.96), 100 * R.coverage(X, F, j)[1])
    rng = np.random.default_rng(0); pick = rng.integers(0, m, (20000, m))
    for p, j in R.PARS["T"][1:]:
        a, b2 = [(d["est"][:m, F, j] - d["truth"][:m, j]) ** 2 for d in (T, X)]
        diff = np.sqrt(b2[pick].mean(1)) - np.sqrt(a[pick].mean(1))
        say("     %s: RMSE thick minus thin, paired bootstrap 95 %% %+.3f to %+.3f; share of the five largest errors in the sum of squares %.2f / %.2f", p, *np.percentile(diff, [2.5, 97.5]), np.sort(a)[-5:].sum() / a.sum(), np.sort(b2)[-5:].sum() / b2.sum())
    X = R.starts("T_thick__thin")
    say("  two sites, thick spectra, thin model: B1 bias %+.3f T, f2 bias %+.3f, 95 %% coverage %s", *[np.mean(X["est"][:, F, j] - X["truth"][:, j]) for j in (1, 8)], ", ".join("%s %.0f %%" % (p, 100 * R.coverage(X, F, j)[1]) for p, j in R.PARS["T"]))
    for s in ("LaFeO3_800", "La0.75Y0.25FeO3"):
        r = R.PROFILES[s]; g, ss, q = r["t5"]; d = (ss - r["sb"]) / r["s2"]; lo, hi, o = R.profile_range(r, "t5", 3.84)
        say("  %s: t = %.2f, 95 %% range %s%.2f-%.2f, sigma_B along it %.2f-%.2f T, thin model delta chi2 %.1f", s, r["qb"][6], "< " if o else "", lo, hi, q[d <= 3.84, 2].min(), q[d <= 3.84, 2].max(), (r["thin"][1] - r["sb"]) / r["s2"])

    say("SECTION 3.5")
    for ab in ("thin", "thick"):
        c = R.calibrated(ab); lo, hi = R.bootstrap_factors(ab, boot)
        w, h = c["width"]["B2"], c["hit"]["B2"]
        say("  %s: calibration spectra per bin %s; bootstrap 95 %% of the B2 factor, lowest bin %.1f-%.1f, highest bin %.1f-%.1f", ab, c["calib_bins"].tolist(), lo[0], hi[0], lo[3], hi[3])
        say("     95 %% coverage none/one/binned: B2 %s, f2 %s", *["/".join("%.3f" % c["hit"][p][q].mean() for q in R.MODES) for p in ("B2", "f2")])
        say("     width of the binned interval of B2 against one factor: median %+.0f %%, mean %+.0f %%; spectra gained %d, lost %d", *[100 * (f(w["binned"]) / f(w["global"]) - 1) for f in (np.median, np.mean)], np.sum(h["binned"] & ~h["global"]), np.sum(~h["binned"] & h["global"]))

        e = R.starts("T_%s__%s" % (ab, ab))["est"][:, F]
        say("     corrected 95 %% intervals of f2 that reach below 0: %.0f %%, above 1: %.0f %%; 90th percentile of the B2 width %.1f T", 100 * np.mean(e[:, 8] - c["width"]["f2"]["binned"] / 2 < 0), 100 * np.mean(e[:, 8] + c["width"]["f2"]["binned"] / 2 > 1), np.percentile(w["binned"], 90))
        weak = c["true_bin"] == 0; say("     sites below 0.15 with an estimate above 0.15: %d of %d", np.sum(weak & (c["est_bin"] > 0)), weak.sum())

        say("     calibration and test spectra both resampled, 95 %% coverage of B2: one factor %.3f-%.3f, chosen %.3f-%.3f, difference %+.3f to %+.3f", *R.resampled_calibration(ab).ravel())
        d = R.starts("T_%s__%s" % (ab, ab)); K = c["factors"][0.95, "B2"][0]; q = weak & (c["est_bin"] > 0)
        known = np.abs(d["est"][:, F, 5] - d["truth"][:, 5]) <= K[c["true_bin"]] * 1.96 * d["se"][:, F, 5]
        say("     weak sites with an estimate above 0.15: covered %d, with the factor of the true bin %d, of %d", h["binned"][q].sum(), known[q].sum(), q.sum())

    say("SECTION 3.6, LOW COUNTS")
    for gen in ("D_thick", "D_thin"):
        d = R.load("low_counts__" + gen); hi = R.bic(gen)["dbic"]
        say("  %s: thick model preferred %d of %d (main level %d), by more than 6 %d (%d); lost %d, gained %d", gen, np.sum(d["dbic"] > 0), len(hi), np.sum(hi > 0), np.sum(d["dbic"] > 6), np.sum(hi > 6), np.sum((hi > 0) & ~(d["dbic"] > 0)), np.sum(~(hi > 0) & (d["dbic"] > 0)))
        for l, a, b, q, h, k, n in selection_rows(gen, True):
            if n: say("     %s (%d): mean error %+.3f T, median |error| %.3f, RMSE %.3f, coverage %.1f/%.1f %%", l, n, a, b, q, 100 * h / n, 100 * k / n)
    d = R.load("low_counts__D_thick"); p = d["dbic"] > 0
    say("  thick spectra where BIC prefers the thick model: median fitted t %.1f, true %.1f", np.median(d["est_thick"][p, F, 6]), np.median(d["truth"][p, 6]))
    say("  main level, dBIC > 6 as the rule: %s", selection_rows(limit=6)[1])

    say("SUPPLEMENT S8")
    for name in ("T_thin__thin", "T_thick__thick", "T_calib_thin__thin", "T_calib_thick__thick", "T_thin__thick", "T_thick__thin"):
        d = R.load("native__" + name); q = d["est"]; sw = q[:, 1] < q[:, 5]; f = np.where(sw, 1 - q[:, 8], q[:, 8]); a = R.starts(name)["est"][:, F]
        say("  %s: fields exchanged in %d of %d, lower-field weight above 0.60 in %d, native weight at 0.60 in %d, at 0.005 in %d; largest difference from the stored fits %.1e", name, sw.sum(), len(q), np.sum(f > 0.60 + 1e-6), np.sum(q[:, 8] > 0.6 - 1e-5), np.sum(q[:, 8] < 0.005 + 1e-5), np.abs(f - a[:, 8]).max())
        z = np.abs(a[:, 5] - d["truth"][:, 5]) / R.starts(name)["se"][:, F, 5]; say("     95 %% coverage of B2 where exchanged: %d of %d", np.sum(z[sw] <= 1.96), sw.sum())
    for name in ("T_thin__thin", "T_thick__thick"):
        o, a = R.load("ordered__" + name), R.starts(name); s2 = a["chi2"] / (512 - R.load("native__" + name)["est"].shape[1] - 3); g = (a["chi2"] - o["ss"]) / s2
        say("  %s, ordered fields: delta chi2 better than 0.1 in %d, worse in %d", name, np.sum(g > .1), np.sum(g < -.1))
        for p, j in R.PARS["T"][1:]:
            x = [np.mean(np.abs(o["est"][:, j] - o["truth"][:, j]) <= z * o["se"][:, j]) for z in (1, 1.96)]
            say("     %s: coverage %s (main %s), RMSE %.3f (%.3f), median |error| %.3f (%.3f)", p, pc(x), pc(R.coverage(a, F, j)), *[g2(x2) for g2 in (lambda u: np.sqrt(np.mean(u ** 2)), lambda u: np.median(np.abs(u))) for x2 in (o["est"][:, j] - o["truth"][:, j], a["est"][:, F, j] - a["truth"][:, j])])
    for name in ("D_thin__thin", "D_thick__thick", "T_thin__thin"):
        d, a = R.load("diag__" + name), R.starts(name)
        for p, j in R.PARS[name[0]]:
            x = np.abs(d["est"][:, j] - d["truth"][:, j]) / d["se"][:, j]
            say("  %s %s: variances only %s, OLS %s, full covariance %s; median ratio of SE to OLS %.3f", name, p, pc((np.mean(x <= 1), np.mean(x <= 1.96))), pc(R.coverage(a, 0, j)), pc(R.coverage(a, F, j)), np.median(d["se"][:, j] / a["se"][:, 0, j]))

    say("SECTION 3.7")
    rows = [(R.real_row(s, "D", False)["q_ar"], R.real_row(s, "D", True)["q_ar"]) for _, s in SPECTRA]
    say("  B0 thick minus thin: %.4f-%.4f T", min(b[1] - a[1] for a, b in rows), max(b[1] - a[1] for a, b in rows))
    for th in (False, True):
        q = R.real_row("LaFeO3_800", "T", th); say("  800 C, two sites, %s model: B1 %.1f T, B2 %.1f T, f2 %.2f +- %.2f", "thick" if th else "thin", q["q_ar"][1], q["q_ar"][5], q["q_ar"][8], q["se_ar"][8])
    a, b = [R.real_row(s, "D", True) for s in ("LaFeO3_1000", "LFO1200_raw")]
    say("  '1000 C' and '1200 C': B0 differs by %.3f T, standard errors %.3f and %.3f T", a["q_ar"][1] - b["q_ar"][1], a["se_ar"][1], b["se_ar"][1])
    say("  reduced chi2 with the fold covariance, both models: %.2f-%.2f", *[f(R.real_row(s, "D", th)["chi2dof_fold"] for _, s in SPECTRA for th in (False, True)) for f in (min, max)])
    G = [g for g, _, _ in R.PROFILES["LaFeO3_800"]["src"]]
    each = np.array([[(ss - R.PROFILES[s]["sb"]) / R.PROFILES[s]["s2"] for _, _, ss in R.PROFILES[s]["src"]] for _, s in SPECTRA])

    def limit(x):
        x = x - x.min(); k = np.where(x <= 3.84)[0][-1]
        return np.interp(3.84, x[k:k + 2], G[k:k + 2])
    tot = each.sum(0) - each.sum(0).min()
    say("  summed delta chi2 by source width: %s", ", ".join("%g: %.1f" % (g, x) for g, x in zip(G, tot)))
    say("  source width at 3.84: %.3f mm/s, leaving one spectrum out %.3f-%.3f", limit(tot), *(f([limit(np.delete(each, i, 0).sum(0)) for i in range(6)]) for f in (min, max)))
    shift = lambda lo, hi: max(abs(q[2] - [x for g0, x, _ in R.PROFILES[s]["src"] if g0 == 0.12][0][2]) for _, s in SPECTRA for g, q, _ in R.PROFILES[s]["src"] if lo <= g <= hi)
    say("  change of sigma_B from its value at 0.12 mm/s: at most %.3f T for 0.097-0.15, %.3f T for 0.11-0.13", shift(0.096, 0.151), shift(0.109, 0.131))

    import make_figures
    for name, o in zip(("800 C", "25 % Y"), make_figures.data_spectra()):        # the two spectra of figure 5
        v, y, f0, f1, sd, d = o[1], o[2], o[3], o[4], o[5], np.abs(o[10] - o[9])
        outer = (np.abs(v) > 7) & (np.abs(v) < 9.5)
        z = [np.abs(y - f) / sd for f in (f0, f1)]
        say("  %s: thin and thick fit differ by at most %.3f percentage points at %.2f mm/s (one channel: %.3f); largest |residual| thin/thick near the outermost lines %.1f/%.1f, elsewhere %.1f/%.1f",
            name, d.max(), o[8][d.argmax()], sd, *(x[outer].max() for x in z), *(x[~outer].max() for x in z))

    say("SUPPLEMENT S3 AND S4")
    for name in ("D_thin__thin", "D_thick__thick", "T_thin__thin", "T_thick__thick"):
        a, b = R.starts(name), np.load("results/%s__fold.npz" % name); js = [j for _, j in R.PARS[name[0]]]; n = len(a["est"])
        same = np.all(np.abs(a["est"][:, F][:, js] - b["est"][:n, F][:, js]) < 0.01 * b["se"][:n, F][:, js], axis=1)
        cov = max(abs(x - y) for j in js for x, y in zip(R.coverage(a, F, j), [np.mean(np.abs(b["est"][:n, F, j] - b["truth"][:n, j]) <= z * b["se"][:n, F, j]) for z in (1, 1.96)]))
        say("  %s: started from the truth, same estimates in %.0f %% of the spectra, coverage changes by at most %.3f", name, 100 * same.mean(), cov)
    for name in ("D_thin__thick", "D_thick__thick"):
        a, b = np.load("results/%s__fold.npz" % name), np.load("results/amax5__%s__fold.npz" % name); n = len(b["est"])
        ea, eb = a["est"][:, F], b["est"][:, F]; ds = eb[:, 2] - ea[:n, 2]
        cv = lambda d, m: pc([np.mean(np.abs(d["est"][:m, F, 2] - d["truth"][:m, 2]) <= z * d["se"][:m, F, 2]) for z in (1, 1.96)])
        say("  %s: a at its bound 0.5 in %.1f %%, median t %.2f; with a <= 5 median t %.2f, median |change of sigma_B| %.3f T, within 0.01 T in %.0f %%, bias %+.3f T, coverage %s (bound 0.5: %s)",
            name, 100 * np.mean(ea[:n, 5] > 0.499), np.median(ea[:n, 6]), np.median(eb[:, 6]), np.median(np.abs(ds)), 100 * np.mean(np.abs(ds) <= 0.01), np.mean(eb[:, 2] - b["truth"][:n, 2]), cv(b, n), cv(a, n))

    say("SUPPLEMENT S7")
    for name in ("D_thin__thin", "D_thick__thick", "T_thin__thin", "T_thick__thick"):
        d = np.load("results/edge__%s.npz" % name); js = [j for _, j in R.PARS[name[0]]]; t = d["truth"][:, None, js]
        for lab, e, s, k in (("fold covariance", "est", "se", 3), ("OLS", "ols", "ols_se", 2)):
            z = np.abs(d[e][:, :, js] - t) / d[s][:, :, js]; c = np.array([(z <= L).mean(0) for L in (1, 1.96)])
            say("  %s, %s: largest change of coverage, periodic %.4f%s", name, lab, np.abs(c[:, 1] - c[:, 0]).max(), "" if k == 2 else ", first channel omitted %.4f" % np.abs(c[:, 2] - c[:, 0]).max())
        dz = np.abs(d["est"][:, 1][:, js] - d["est"][:, 0][:, js]) / d["se"][:, 0][:, js]
        say("     change of an estimate, periodic: median %.4f SE, below 0.05 SE in %.1f %%; median ratio of standard errors %.4f", np.median(dz), 100 * np.mean(dz < .05), np.median(d["se"][:, 1][:, js] / d["se"][:, 0][:, js]))
    d = np.load("results/edge_archive.npz")
    write("S14", ["spectrum"] + [str(x) for x in d["columns"]], [[n] + ["%.4f" % x if i == 4 else "%+.1f" % x if i < 2 else "%.1f" % x for i, x in enumerate(q)] for n, q in zip(d["names"], d["rows"])])

    say("SUPPLEMENT S6")
    d = np.load("results/neural_shift.npz"); cols = network_columns(); score = {}
    for s in ("inprior", "f2", "dB", "B1", "all"):
        Y, mu, sd, es, se = [d[s + "_" + k] for k in ("Y", "mu", "sd", "est", "se")]
        score[s] = d[s + "_s"]
        say("  %s: RMSE network / least squares %s; 68 %% coverage network / least squares %s; flagged %.1f %%", s,
            ", ".join("%s %.3f/%.3f" % (p, np.sqrt(np.mean((mu[:, k] - Y[:, j]) ** 2)), np.sqrt(np.mean((es[:, j] - Y[:, j]) ** 2))) for p, j, k in cols),
            ", ".join("%s %.1f/%.1f" % (p, 100 * np.mean(np.abs(mu[:, k] - Y[:, j]) <= sd[:, k]), 100 * np.mean(np.abs(es[:, j] - Y[:, j]) <= se[:, j])) for p, j, k in cols), 100 * np.mean(score[s] > d["tau"]))
    fl = score["inprior"] > d["tau"]; e = d["inprior_est"][:, 5] - d["inprior_Y"][:, 5]
    say("  threshold %.2f; RMSE of B2 inside the range %.2f T when flagged, %.2f T otherwise; SD of the true values %s", d["tau"], np.sqrt(np.mean(e[fl] ** 2)), np.sqrt(np.mean(e[~fl] ** 2)), ", ".join("%.3f" % d["inprior_Y"][:, j].std() for _, j, _ in cols))
    neu = np.load("results/real_neural.npy", allow_pickle=True)
    for f in "DT":
        z = {}
        for r in neu:
            if r["gen"][0] == f:
                z.setdefault((r["name"], r["gen"]), []).append(abs(r["z"]))
        say("  measured spectra, model %s: largest difference in combined SD %s", f, ", ".join("%s %s %.1f" % (a, b, max(x)) for (a, b), x in z.items()))
    return out


if __name__ == "__main__":
    os.makedirs("tables", exist_ok=True)
    raw_against_folded(); calibration(); coverage_table(); optimiser_starts(); measured(); network(); controls()
    lines = text_numbers()
    with open("tables/numbers_in_text.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
