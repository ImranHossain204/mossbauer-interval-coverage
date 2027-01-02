"""
paper_results.py -- the numbers of the paper, computed from the files in results/.
Used by make_tables.py and make_figures.py, so that tables and figures cannot differ.
"""
import numpy as np

METHODS = ["ols", "ar", "fold_known", "fold_prof"]
FOLD = METHODS.index("fold_prof")
PARS = {"D": [("delta", 0), ("B0", 1), ("sB", 2), ("eps", 3)],
        "T": [("d1", 0), ("B1", 1), ("B2", 5), ("f2", 8)]}
TEX = {"delta": "$δ$", "B0": "$B_0$", "sB": "$σ_B$", "eps": "$ε$",
       "d1": "$δ_1$", "B1": "$B_1$", "B2": "$B_2$", "f2": "$f_2$"}
Z = {0.683: 1.0, 0.95: 1.96}
EDGES = np.array([0.0, 0.15, 0.25, 0.35, 1.0])      # bins of the weight f2
MODES = ("none", "global", "binned")

PROFILES = np.load("results/real_profiles.npy", allow_pickle=True).item()
_WEEK2 = np.load("results/real_week2.npy", allow_pickle=True)


def starts(name):
    """Fits from six prior draws (prior_starts.py)."""
    with np.load("results/prior_starts__%s.npz" % name) as d:
        return {k: d[k] for k in d.files}


def ratio(d, method, j, n=None):
    """|estimate - truth| / standard error of parameter j."""
    m = method if isinstance(method, int) else list(d["methods"]).index(method)
    return np.abs(d["est"][:n, m, j] - d["truth"][:len(d["est"])][:n, j]) / d["se"][:n, m, j]


def coverage(d, method, j):
    r = ratio(d, method, j)
    return np.mean(r <= 1.0), np.mean(r <= 1.96)


def paired_difference(a, b, z=1.96):
    """p_a - p_b for paired hits, with Newcombe's interval (Stat. Med. 17, 2635, method 10)."""
    n = len(a); e, f, g, h = [int(np.sum(x)) for x in (a & b, a & ~b, ~a & b, ~a & ~b)]

    def wilson(k):
        p = k / n; c = p + z * z / (2 * n); s = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (c - s) / (1 + z * z / n), (c + s) / (1 + z * z / n)
    p1, p2 = (e + f) / n, (e + g) / n; (l1, u1), (l2, u2) = wilson(e + f), wilson(e + g)
    A = (e + f) * (g + h) * (e + g) * (f + h); q = e * h - f * g
    phi = 0 if A == 0 else (max(q - n / 2, 0) if q > 0 else q) / np.sqrt(A)
    lo = p1 - p2 - np.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = p1 - p2 + np.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return p1 - p2, lo, hi, f, g


def bin_of(f2):
    return np.clip(np.searchsorted(EDGES, f2, side="right") - 1, 0, 3)


def factors(est, se, truth):
    """Equation (11): {(level, parameter): (factor in each bin of f2_hat, factor for all)}."""
    b, out = bin_of(est[:, 8]), {}
    for L, z in Z.items():
        for p, j in PARS["T"]:
            r = np.abs(est[:, j] - truth[:, j]) / se[:, j]
            out[L, p] = (np.array([np.quantile(r[b == k], L) for k in range(4)]) / z, np.quantile(r, L) / z)
    return out


def bootstrap_factors(ab, n=2000, seed=0):
    d = starts("T_calib_%s__%s" % (ab, ab)); rng = np.random.default_rng(seed)
    e, s, t = d["est"][:, FOLD], d["se"][:, FOLD], d["truth"]
    r = np.abs(e[:, 5] - t[:, 5]) / s[:, 5] / 1.96
    b = bin_of(e[:, 8]); out = []
    for _ in range(n):
        i = rng.integers(0, len(r), len(r))
        out.append([np.quantile(r[i][b[i] == k], 0.95) for k in range(4)])
    return np.percentile(out, [2.5, 97.5], axis=0)


def calibrated(ab, level=0.95):
    """Test spectra with no factor, one factor, and the factor chosen by f2_hat."""
    c, t = starts("T_calib_%s__%s" % (ab, ab)), starts("T_%s__%s" % (ab, ab))
    K = factors(c["est"][:, FOLD], c["se"][:, FOLD], c["truth"])
    est, se, tru = t["est"][:, FOLD], t["se"][:, FOLD], t["truth"]
    be = bin_of(est[:, 8]); hit, width = {}, {}
    for p, j in PARS["T"]:
        kb, kg = K[level, p]
        half = {"none": Z[level] * se[:, j], "global": kg * Z[level] * se[:, j],
                "binned": kb[be] * Z[level] * se[:, j]}
        hit[p] = {m: np.abs(est[:, j] - tru[:, j]) <= h for m, h in half.items()}
        width[p] = {m: 2 * h for m, h in half.items()}
    return dict(factors=K, true_bin=bin_of(tru[:, 8]), est_bin=be, hit=hit, width=width,
                calib_bins=np.bincount(bin_of(c["est"][:, FOLD, 8]), minlength=4))


def load(name):
    with np.load("results/%s.npz" % name) as d:
        return {k: d[k] for k in d.files}


def resampled_calibration(ab, n=2000, seed=1):
    """95 % coverage of B2 when calibration and test spectra are both drawn again with
    replacement and the factors are computed anew: central 95 % for one factor and for
    the factor chosen by f2_hat, and for their difference."""
    c, t = starts("T_calib_%s__%s" % (ab, ab)), starts("T_%s__%s" % (ab, ab)); rng = np.random.default_rng(seed)
    r, b = [], []
    for d in (c, t):
        r.append(np.abs(d["est"][:, FOLD, 5] - d["truth"][:, 5]) / d["se"][:, FOLD, 5]); b.append(bin_of(d["est"][:, FOLD, 8]))
    out = []
    for _ in range(n):
        i, k = rng.integers(0, len(r[0]), len(r[0])), rng.integers(0, len(r[1]), len(r[1]))
        q = np.array([np.quantile(r[0][i][b[0][i] == m], .95) for m in range(4)])
        one, chosen = np.mean(r[1][k] <= np.quantile(r[0][i], .95)), np.mean(r[1][k] <= q[b[1][k]])
        out.append([one, chosen, chosen - one])
    return np.percentile(out, [2.5, 97.5], axis=0).T


def profile_comparison():
    """Two-site thin spectra of eval_profile.py: 95 % hits of B1, B2, f2 with the standard
    error of the main test, with the standard error at the optimum that the scans reached,
    and with the profile interval from that same optimum."""
    p, m = load("profile_prior__T_thin__thin"), starts("T_thin__thin"); n = len(p["est"]); t = p["truth"]; out = {}
    for k, (nm, j) in enumerate((("B1", 1), ("B2", 5), ("f2", 8))):
        L = p["limits"][:, k, 1]
        out[nm] = dict(main=np.abs(m["est"][:n, FOLD, j] - t[:, j]) <= 1.96 * m["se"][:n, FOLD, j],
                       final=np.abs(p["est"][:, j] - t[:, j]) <= 1.96 * p["se"][:, j],
                       profile=(t[:, j] >= L[:, 0]) & (t[:, j] <= L[:, 1]),
                       open=L[:, 2:4].any(1), cross=np.where(L[:, 4] > 0)[0])
    return out, t[:, 8], int(np.sum(p["restarts"] > 0))


def selection(gen="D_thick", low=False):
    """sigma_B (fold covariance, estimated scale) of the same 200 spectra under the thin and
    the thick model, and the BIC difference of each spectrum."""
    if low:
        d = load("low_counts__" + gen); k = FOLD
        return d["truth"][:, 2], [(d["est_" + a][:, k, 2], d["se_" + a][:, k, 2]) for a in ("thin", "thick")], d["dbic"]
    a, b, c = starts(gen + "__thin"), starts(gen + "__thick"), bic(gen); n = len(c["dbic"])
    assert np.allclose(a["truth"][:n], b["truth"][:n]) and np.allclose(a["B"][:n], c["B"][:n])
    return a["truth"][:n, 2], [(d["est"][:n, FOLD, 2], d["se"][:n, FOLD, 2]) for d in (a, b)], c["dbic"]


def bic(name="D_thick"):
    with np.load("results/bic_common__%s.npz" % name) as d:
        return {k: d[k] for k in d.files}


def bic_bins():
    """(thick model preferred, spectra) for t in 0.5-2, 2-4, 4-7, below and above 8e5 counts."""
    d = bic(); out = []
    for lo, hi in ((0, 8e5), (8e5, np.inf)):
        m = (d["B"] >= lo) & (d["B"] < hi)
        out.append([(int(np.sum(d["dbic"][k] > 0)), int(k.sum())) for a, b in ((0.5, 2), (2, 4), (4, 7.01))
                    for k in [m & (d["t"] >= a) & (d["t"] < b)]])
    return out


def real_row(name, fam, thick):
    """Fit of a measured spectrum (real_week2.py)."""
    return [r for r in _WEEK2 if r["name"] == name and r["fam"] == fam and bool(r["thick"]) == thick][0]


def profile_range(r, key, level):
    """Limits of a profile-likelihood range, and whether it reaches the first grid point."""
    g, ss, _ = r[key]
    d = (ss - r["sb"]) / r["s2"]
    ok = np.where(d <= level)[0]; i, j = ok[0], ok[-1]
    lo = g[i] if i == 0 else np.interp(-level, [-d[i - 1], -d[i]], [g[i - 1], g[i]])
    hi = g[j] if j == len(g) - 1 else np.interp(level, [d[j], d[j + 1]], [g[j], g[j + 1]])
    return float(lo), float(hi), i == 0
