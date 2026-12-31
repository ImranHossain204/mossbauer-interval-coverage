"""
priors.py -- what the archived fits say about the ranges of the simulator.

Derive the synthetic-data sampling distribution from the ten real fits
rather than from guesswork, and measure the actual noise level of the
instrument from the fit residuals.

Site convention
---------------
Sites are ordered by hyperfine field, descending: site 1 is always the
higher-field (more ordered, bulk-like) component. The original fit files
do NOT follow a consistent convention -- in La0.875Dy0.125FeO3 the labels
are reversed -- so re-ordering here is required before any statistics are
computed.
"""

import os
import re
import numpy as np

from read_real import read_spectrum
from paths import spec

SOURCES = [
    ("LaFeO3_600", spec("LaFeO3_600")),
    ("LaFeO3_800", spec("LaFeO3_800")),
    ("LaFeO3_1000", spec("LaFeO3_1000")),
    ("LaFeO3_1200", spec("LaFeO3_1200")),
    ("La0.875Dy0.125FeO3", spec("La0.875Dy0.125FeO3")),
    ("La0.75Dy0.25FeO3", spec("La0.75Dy0.25FeO3")),
    ("La0.625Dy0.375FeO3", spec("La0.625Dy0.375FeO3")),
    ("La0.5Dy0.5FeO3", spec("La0.5Dy0.5FeO3")),
    ("La0.875Y0.125FeO3", spec("La0.875Y0.125FeO3")),
    ("La0.75Y0.25FeO3", spec("La0.75Y0.25FeO3")),
]

# index of each quantity in the 13-element 'local' vector, per site
IDX = dict(gamma=(0, 7), delta=(1, 8), Hint=(2, 9),
           theta=(3, 10), phi=(4, 11), dEq=(5, 12))


def parse_best_block(path):
    """Best-chi2 annealing block: returns (chi2, local vector, linear amps)."""
    txt = open(path, encoding="latin-1").read()
    blocks = txt.split("ineal =")
    best, best_chi = None, np.inf
    for b in blocks[1:]:
        m = re.search(r"this chi\^2 =\s*([\d.eE+-]+)", b)
        if not m:
            continue
        chi = float(m.group(1))
        if chi < best_chi:
            best_chi, best = chi, b
    loc = [float(x) for x in
           re.search(r"local\s*=\s*([^\n\r]+)", best).group(1).split()]
    lin = [float(x) for x in
           re.search(r"linear\s*=\s*([^\n\r]+)", best).group(1).split()]
    return best_chi, np.array(loc), np.array(lin)


def extract():
    rows = []
    for name, path in SOURCES:
        chi, loc, lin = parse_best_block(os.path.join(path, "parout.txt"))
        v, y, _ = read_spectrum(os.path.join(path, "ex.txt"))

        # residual noise: use the flat wings, where no absorption occurs
        wing = np.abs(v) > 10.2
        noise = float(np.std(y[wing]))
        depth = float(np.abs(y.min()))

        site = []
        for k in (0, 1):
            s = {q: loc[pair[k]] for q, pair in IDX.items()}
            s["Bhf"] = abs(s["Hint"]) / 10.0
            s["amp"] = lin[k]
            th = np.deg2rad(s["theta"])
            s["eps"] = 0.5 * s["dEq"] * (3 * np.cos(th) ** 2 - 1) / 2.0
            site.append(s)

        # canonical ordering: higher hyperfine field first
        if site[1]["Bhf"] > site[0]["Bhf"]:
            site = site[::-1]
            swapped = True
        else:
            swapped = False

        tot = site[0]["amp"] + site[1]["amp"]
        for s in site:
            s["area_frac"] = s["amp"] / tot

        rows.append(dict(name=name, chi2=chi, noise=noise, depth=depth,
                         snr=depth / noise, swapped=swapped,
                         hi=site[0], lo=site[1]))
    return rows


def summarise(rows):
    def col(key, which):
        return np.array([r[which][key] for r in rows])

    print("Per-sample parameters, sites re-ordered by hyperfine field\n")
    print("%-20s %5s | %6s %6s %6s %6s %5s | %6s %6s %5s | %6s"
          % ("sample", "chi2", "d_hi", "B_hi", "G_hi", "dEq_hi", "A_hi",
             "d_lo", "B_lo", "A_lo", "SNR"))
    print("-" * 108)
    for r in rows:
        h, l = r["hi"], r["lo"]
        flag = " *" if r["swapped"] else "  "
        print("%-18s%s %5.3f | %6.3f %6.2f %6.3f %6.3f %5.2f | "
              "%6.3f %6.2f %5.2f | %6.1f"
              % (r["name"], flag, r["chi2"], h["delta"], h["Bhf"], h["gamma"],
                 h["dEq"], h["area_frac"], l["delta"], l["Bhf"],
                 l["area_frac"], r["snr"]))
    print("\n* = site labels were reversed in the original fit file")

    print("\n\nEmpirical ranges (what the synthetic sampler must cover)\n")
    print("%-16s %8s %8s %8s %8s" % ("quantity", "min", "median", "max", "std"))
    print("-" * 54)
    specs = [("delta  (high B)", col("delta", "hi")),
             ("delta  (low B)", col("delta", "lo")),
             ("Bhf    (high B)", col("Bhf", "hi")),
             ("Bhf    (low B)", col("Bhf", "lo")),
             ("Bhf separation", col("Bhf", "hi") - col("Bhf", "lo")),
             ("gamma  (high B)", col("gamma", "hi")),
             ("gamma  (low B)", col("gamma", "lo")),
             ("dEq    (high B)", col("dEq", "hi")),
             ("area frac high B", col("area_frac", "hi"))]
    for label, a in specs:
        print("%-16s %8.3f %8.3f %8.3f %8.3f"
              % (label, a.min(), np.median(a), a.max(), a.std()))

    snr = np.array([r["snr"] for r in rows])
    noise = np.array([r["noise"] for r in rows])
    depth = np.array([r["depth"] for r in rows])
    print("\nNoise, measured from the flat wings (|v| > 10.2 mm/s)")
    print("  wing sigma      : %.4f .. %.4f (absorption units)"
          % (noise.min(), noise.max()))
    print("  absorption depth: %.3f .. %.3f" % (depth.min(), depth.max()))
    print("  depth / sigma   : %.1f .. %.1f" % (snr.min(), snr.max()))
    eff = (100.0 / noise) ** 2
    print("  implied counts per channel: %.2e .. %.2e" % (eff.min(), eff.max()))


# ---------------------------------------------------------------------------
# Sampling ranges for the synthetic training set
# ---------------------------------------------------------------------------
# These are DELIBERATELY WIDER than the empirical spread. The ten real fits
# occupy an extremely narrow region -- delta on the high-field site spans
# 0.359 to 0.371 mm/s, a standard deviation of 0.004. Sampling from that
# range would let a network that ignores the spectrum entirely and always
# predicts the mean reach an MAE of 0.0027 mm/s, within three times the
# reproducibility floor of conventional fitting. Every accuracy number would
# then be an artefact of the prior, not evidence that the model works.
#
# So each range is widened to the plausible chemistry of Fe(III) in
# octahedral oxide coordination. The real samples then sit comfortably
# inside, and the network is forced to read the spectrum.
#
# Counting statistics come from the measured wing noise: the ten spectra
# imply 4.3e5 to 6.2e6 counts per channel, so the sampler covers 2e5 to 1e7.

RANGES = dict(
    delta_hi=(0.25, 0.55),      # empirical 0.359 - 0.371
    delta_lo=(0.25, 0.60),      # empirical 0.361 - 0.437
    Bhf_hi=(45.0, 55.0),        # empirical 51.55 - 52.64
    separation=(0.3, 6.0),      # empirical 1.34 - 3.10  (T)
    gamma_hi=(0.22, 0.55),      # empirical 0.251 - 0.321
    gamma_lo=(0.24, 0.85),      # empirical 0.276 - 0.655
    dEq=(0.0, 0.90),            # empirical 0.122 - 0.698
    area_hi=(0.25, 0.95),       # empirical 0.42 - 0.92
    log_counts=(5.3, 7.0),      # empirical 5.6 - 6.8
    theta=(0.0, 180.0),         # not identifiable; sampled for realism only
)


def sample_two_sextet(rng):
    """Draw one physically plausible two-sextet orthoferrite spectrum."""
    def u(key):
        lo, hi = RANGES[key]
        return float(rng.uniform(lo, hi))

    Bhi = u("Bhf_hi")
    Blo = Bhi - u("separation")
    area_hi = u("area_hi")

    def site(delta_key, gamma_key, B, area):
        dEq = u("dEq")
        th = np.deg2rad(u("theta"))
        return dict(delta=u(delta_key), Bhf=B, gamma=u(gamma_key),
                    dEq=dEq, area=area,
                    eps=0.5 * dEq * (3 * np.cos(th) ** 2 - 1) / 2.0)

    return [site("delta_hi", "gamma_hi", Bhi, area_hi),
            site("delta_lo", "gamma_lo", max(Blo, 20.0), 1.0 - area_hi)]


def coverage_figure(rows, path="figure5_priors.png"):
    """Show where the real samples sit inside the proposed sampling ranges."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("delta_hi", [r["hi"]["delta"] for r in rows],
               r"$\delta$, high-field site (mm/s)"),
              ("Bhf_hi", [r["hi"]["Bhf"] for r in rows],
               r"$B_{hf}$, high-field site (T)"),
              ("separation", [r["hi"]["Bhf"] - r["lo"]["Bhf"] for r in rows],
               r"site separation (T)"),
              ("gamma_hi", [r["hi"]["gamma"] for r in rows],
               r"$\Gamma$, high-field site (mm/s)"),
              ("dEq", [r["hi"]["dEq"] for r in rows],
               r"$\Delta E_Q$, high-field site (mm/s)"),
              ("area_hi", [r["hi"]["area_frac"] for r in rows],
               "area fraction, high-field site")]

    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, (key, vals, label) in zip(axes.ravel(), panels):
        lo, hi = RANGES[key]
        ax.axvspan(lo, hi, color="#1f3b73", alpha=0.13,
                   label="synthetic range")
        ax.plot(vals, np.zeros(len(vals)), "o", ms=8, color="#b03030",
                alpha=0.75, label="real samples")
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_yticks([])
        ax.set_xlabel(label, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, axis="x")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("The synthetic prior must be wider than the data, "
                 "or the network can succeed without reading the spectrum",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=145)
    return path


if __name__ == "__main__":
    rows = extract()
    summarise(rows)
    np.save("real_params.npy", rows, allow_pickle=True)
    print("\nwrote real_params.npy")
    print("wrote", coverage_figure(rows))

    rng = np.random.default_rng(0)
    s = sample_two_sextet(rng)
    print("\nexample draw from the sampler:")
    for i, site in enumerate(s):
        print("  site %d: delta=%.3f  Bhf=%.2f T  gamma=%.3f  dEq=%.3f  "
              "eps=%+.4f  area=%.2f"
              % (i + 1, site["delta"], site["Bhf"], site["gamma"],
                 site["dEq"], site["eps"], site["area"]))
