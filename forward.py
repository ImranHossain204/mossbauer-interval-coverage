"""
forward.py -- Physics forward model for 57Fe transmission Mossbauer spectra.

Maps hyperfine parameters -> simulated transmission spectrum.
This is the generative core of the ML project: it is used to create the
labelled training data (parameters are the labels, spectrum is the input).

Sign / unit conventions
-----------------------
  velocity          mm/s, relative to alpha-Fe at room temperature
  delta   (IS)      isomer shift, mm/s
  dEQ     (QS)      quadrupole splitting of a doublet, mm/s (full splitting)
  eps               quadrupole shift of a sextet, mm/s (2*eps is often quoted)
  Bhf               magnetic hyperfine field, Tesla
  gamma             Lorentzian FWHM, mm/s (natural linewidth ~0.194 mm/s)

Zeeman constants are calibrated so that alpha-Fe at Bhf = 33.0 T reproduces
the standard calibration line positions
    -5.312, -3.076, -0.840, +0.840, +3.076, +5.312 mm/s

Author: S M Al Imran Hossain
"""

import numpy as np

# --- 57Fe nuclear constants, expressed directly in mm/s per Tesla -----------
# Ground state I=1/2 (mu > 0), excited state I=3/2 (mu < 0).
# Level energy E(m) = -g_X * Bhf * m   in velocity units.
G_GROUND = 0.11867   # mm/s/T
G_EXCITED = -0.06776  # mm/s/T

# m_ground, m_excited for the six allowed transitions (Delta m = 0, +-1),
# ordered as conventional lines 1..6 (left to right in velocity).
_SEXTET_TRANSITIONS = [
    (-0.5, -1.5),
    (-0.5, -0.5),
    (-0.5, +0.5),
    (+0.5, -0.5),
    (+0.5, +0.5),
    (+0.5, +1.5),
]


def lorentzian(v, centre, gamma):
    """Unit-height Lorentzian, gamma = FWHM."""
    return 1.0 / (1.0 + ((v - centre) / (0.5 * gamma)) ** 2)


# --------------------------------------------------------------------------
# Individual components
# --------------------------------------------------------------------------

def singlet(v, delta=0.0, gamma=0.28, area=1.0):
    """Single line (e.g. cubic Fe site, no EFG, no magnetic order)."""
    return area * lorentzian(v, delta, gamma)


def doublet(v, delta=0.35, dEQ=0.60, gamma=0.30, area=1.0, asym=1.0):
    """
    Quadrupole doublet. Two lines at delta -+ dEQ/2.

    asym : intensity ratio of the right line to the left line.
           1.0 = symmetric (ideal powder). Texture / Goldanskii-Karyagin
           effects push this away from 1.
    """
    w_left = 2.0 / (1.0 + asym)
    w_right = 2.0 * asym / (1.0 + asym)
    out = w_left * lorentzian(v, delta - 0.5 * dEQ, gamma)
    out += w_right * lorentzian(v, delta + 0.5 * dEQ, gamma)
    return area * out / 2.0


def sextet_line_positions(delta, Bhf, eps):
    """
    Six line positions (mm/s) of a magnetically split 57Fe site.

    eps is the first-order quadrupole shift: lines 1 and 6 move by +eps,
    lines 2-5 move by -eps.
    """
    pos = np.empty(6)
    for i, (mg, me) in enumerate(_SEXTET_TRANSITIONS):
        zeeman = -G_EXCITED * Bhf * me + G_GROUND * Bhf * mg
        quad = +eps if i in (0, 5) else -eps
        pos[i] = delta + zeeman + quad
    return pos


def sextet(v, delta=0.37, Bhf=51.8, eps=-0.03, gamma=0.30, area=1.0, R=2.0):
    """
    Magnetic sextet.

    R : intensity of lines 2 and 5 relative to the 3:R:1:1:R:3 pattern.
        R = 2 for a randomly oriented powder,
        R = 0 for the hyperfine field parallel to the gamma beam,
        R = 4 for perpendicular.
        Values between 0 and 4 encode texture.
    """
    pos = sextet_line_positions(delta, Bhf, eps)
    weights = np.array([3.0, R, 1.0, 1.0, R, 3.0])
    weights = weights / weights.sum()
    out = np.zeros_like(v, dtype=float)
    for p, w in zip(pos, weights):
        out += w * lorentzian(v, p, gamma)
    return area * out


def sextet_distributed(v, delta=0.37, Bhf=51.8, sigma_B=2.0, eps=-0.03,
                       gamma=0.30, area=1.0, R=2.0, n_slices=25):
    """
    Sextet with a Gaussian distribution of hyperfine fields, P(Bhf).

    Essential for nanoparticles, amorphous phases and substituted
    perovskites, where a single sharp Bhf is unphysical.

    Vectorised: all n_slices x 6 lines are evaluated in one broadcast,
    which is roughly 20x faster than looping and matters a great deal
    when this sits inside a least-squares optimiser.
    """
    if sigma_B <= 1e-6:
        return sextet(v, delta, Bhf, eps, gamma, area, R)

    lo = max(Bhf - 3.0 * sigma_B, 0.0)
    grid = np.linspace(lo, Bhf + 3.0 * sigma_B, n_slices)
    w_B = np.exp(-0.5 * ((grid - Bhf) / sigma_B) ** 2)
    w_B /= w_B.sum()

    mg = np.array([t[0] for t in _SEXTET_TRANSITIONS])
    me = np.array([t[1] for t in _SEXTET_TRANSITIONS])
    quad = np.where((np.arange(6) == 0) | (np.arange(6) == 5), eps, -eps)

    # positions[i, j] : slice i, line j
    positions = (delta + quad
                 + (-G_EXCITED * me + G_GROUND * mg) * grid[:, None])

    w_line = np.array([3.0, R, 1.0, 1.0, R, 3.0])
    w_line = w_line / w_line.sum()
    weights = w_B[:, None] * w_line[None, :]

    z = (v[None, :] - positions.reshape(-1, 1)) / (0.5 * gamma)
    profile = (weights.reshape(-1, 1) / (1.0 + z ** 2)).sum(axis=0)
    return area * profile


# --------------------------------------------------------------------------
# Full spectrum assembly
# --------------------------------------------------------------------------

COMPONENT_BUILDERS = {
    "singlet": singlet,
    "doublet": doublet,
    "sextet": sextet,
    "sextet_dist": sextet_distributed,
}


def absorption(v, components):
    """
    Total fractional absorption from a list of component dicts.

    Each dict: {"type": "sextet", "delta": ..., "Bhf": ..., "area": ...}
    'area' is the fractional absorption depth of that component.
    """
    total = np.zeros_like(v, dtype=float)
    for comp in components:
        kind = comp["type"]
        kwargs = {k: val for k, val in comp.items() if k != "type"}
        total += COMPONENT_BUILDERS[kind](v, **kwargs)
    return total


def transmission_spectrum(v, components, baseline_counts=1.0e6,
                          curvature=0.0, slope=0.0, noise=True, rng=None):
    """
    Full measured-style transmission spectrum, in counts.

    curvature : parabolic background from the constant-acceleration drive
                geometry (source-detector distance varies with velocity).
                Realistic range 0.00005 - 0.0004 per (mm/s)^2, i.e. a few percent
                across the full velocity range.
    slope     : small linear drift.
    noise     : add Poisson counting statistics.
    """
    if rng is None:
        rng = np.random.default_rng()
    background = baseline_counts * (1.0 + slope * v + curvature * v ** 2)
    clean = background * (1.0 - absorption(v, components))
    if not noise:
        return clean
    return rng.poisson(np.clip(clean, 1.0, None)).astype(float)


def velocity_axis(v_max=11.0, n_channels=512):
    """Symmetric velocity axis. 512 channels is the common folded length."""
    return np.linspace(-v_max, v_max, n_channels)
