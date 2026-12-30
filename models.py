"""
models.py -- forward models and fitting for the ML paper.

Families (first-order quadrupole shift, random-powder 3:2:1:1:2:3, one
Lorentzian width per sextet, as in the companion Physica B manuscript (Hossain et al., submitted)):

  S : one sextet                 (delta, B, eps, gamma)
  D : Gaussian field distribution (delta, B0, sB, eps, gamma),
      31 nodes over +-3 SD
  T : two sextets                (d1, B1, e1, g1, d2, B2, e2, g2, f2),
      f2 = area fraction of the second (lower-field) sextet

Absorber:
  thin  : line shapes add; gamma is the observed width
  thick : optical depth tau(E) = t * sum_i w_i * (pi*G_REF/2) * L(E; p_i, gamma_i)
          (t = peak optical depth of a weight-1 line of width G_REF), then
          transmission exp(-tau) convolved with the source Lorentzian
          (FWHM 0.12 mm/s); gamma is the absorber width.

Measured counts (both generator and analysis):
  F(v) = P(v) * (1 - a * S(v)),   P(v) = c0 + c1 v + c2 v^2
with S the thin shape or 1 - transmission. P is the instrumental
background including the drive-geometry curvature; a is the effective
resonant fraction. In fits, c0..c2 are solved linearly; a and the shape
parameters (and t) are nonlinear.

Data are fitted in percent absorption y = 100 (F/B - 1) with B the header
baseline, exactly as archived.
"""

import numpy as np
from scipy.optimize import least_squares

from forward import sextet_line_positions

G_REF = 0.25
GAMMA_SRC = 0.12
NODES = np.linspace(-3, 3, 31)
W_NODES = np.exp(-0.5 * NODES ** 2); W_NODES /= W_NODES.sum()
W_LINES = np.array([3, 2, 1, 1, 2, 3]) / 12.0

NAMES = {
    "S": ["delta", "B", "eps", "gamma"],
    "D": ["delta", "B0", "sB", "eps", "gamma"],
    "T": ["d1", "B1", "e1", "g1", "d2", "B2", "e2", "g2", "f2"],
}

# energy grid for the transmission integral
E = np.linspace(-16.0, 16.0, 4096)
DE = E[1] - E[0]
# source kernel on the circular lag axis (lag 0 at index 0). An earlier
# version used ifftshift(E - E.mean()), which for an even-length grid puts
# the kernel peak half a bin off zero and shifted every thick spectrum by
# -DE/2 = -0.0039 mm/s (found 9 Nov from a delta bias in thin<->thick fits).
_lag = np.arange(len(E)); _lag = np.where(_lag > len(E) // 2, _lag - len(E), _lag) * DE
SRC_FT = None


def set_source_width(g):
    """Source Lorentzian FWHM (mm/s) used by the thick model."""
    global SRC_FT, GAMMA_SRC
    GAMMA_SRC = g
    k = (g / (2 * np.pi)) / (_lag ** 2 + (g / 2) ** 2) * DE
    SRC_FT = np.fft.rfft(k / k.sum())


set_source_width(float(__import__("os").environ.get("MOSS_GSRC", "0.12")))


# ------------------------------------------------------------- line sets
def lines(fam, th):
    """Positions, area weights (sum 1), widths of all Lorentzian lines."""
    if fam == "S":
        d, B, e, g = th
        p = sextet_line_positions(d, B, e)
        return p, W_LINES.copy(), np.full(6, g)
    if fam == "D":
        d, B0, sB, e, g = th
        p = np.concatenate([sextet_line_positions(d, B0 + z * sB, e)
                            for z in NODES])
        w = np.concatenate([wn * W_LINES for wn in W_NODES])
        return p, w, np.full(len(p), g)
    if fam == "T":
        d1, B1, e1, g1, d2, B2, e2, g2, f2 = th
        p = np.r_[sextet_line_positions(d1, B1, e1),
                  sextet_line_positions(d2, B2, e2)]
        w = np.r_[(1 - f2) * W_LINES, f2 * W_LINES]
        return p, w, np.r_[np.full(6, g1), np.full(6, g2)]
    raise ValueError(fam)


def _lor(x, p, w, g):
    """sum_i w_i * (pi G_REF / 2) * area-normalised Lorentzian."""
    hw = 0.5 * g[:, None]
    L = (hw / np.pi) / ((x[None, :] - p[:, None]) ** 2 + hw ** 2)
    return (0.5 * np.pi * G_REF) * (w[:, None] * L).sum(0)


def shape(v, fam, th, t=None):
    """Thin: summed lines. Thick: 1 - source-convolved transmission."""
    p, w, g = lines(fam, th)
    if t is None:
        return _lor(v, p, w, g)
    tau = t * _lor(E, p, w, g)
    trans = np.fft.irfft(np.fft.rfft(np.exp(-tau)) * SRC_FT, n=len(E))
    return np.interp(v, E, 1.0 - trans)


def counts(v, fam, th, a, c, t=None):
    """Expected folded counts. c = (c0, c1, c2) in counts."""
    P = c[0] + c[1] * v + c[2] * v ** 2
    return P * (1.0 - a * shape(v, fam, th, t))


# ------------------------------------------------------------- bounds
def bounds(fam, thick):
    if fam == "S":
        lo, hi = [0.2, 40.0, -0.4, 0.15], [0.6, 57.0, 0.4, 1.2]
    elif fam == "D":
        lo, hi = [0.2, 40.0, 0.01, -0.4, 0.15], [0.6, 57.0, 5.0, 0.4, 0.9]
    else:
        lo = [0.2, 44.0, -0.4, 0.15, 0.2, 35.0, -0.6, 0.15, 0.005]
        hi = [0.6, 57.0, 0.4, 0.9, 0.6, 56.0, 0.6, 1.5, 0.6]
    if thick:                     # absorber width >= natural 0.097 mm/s
        for j, nm in enumerate(NAMES[fam]):
            if nm in ("gamma", "g1", "g2"):
                lo[j] = 0.097
    # a: effective resonant fraction; 0.5 by default (physical: source
    # recoil-free fraction x resonant share of the counted radiation).
    # MOSS_AMAX relaxes it for the bound-sensitivity check.
    lo = lo + [1e-4]; hi = hi + [float(__import__("os").environ.get("MOSS_AMAX", "0.5"))]
    if thick:
        lo = lo + [0.01]; hi = hi + [40.0]            # t
    return np.array(lo), np.array(hi)


def unpack(fam, q, thick):
    k = len(NAMES[fam])
    th, a = q[:k], q[k]
    t = q[k + 1] if thick else None
    return th, a, t


# ------------------------------------------------------------- fitting
def design(v, fam, q, thick, B):
    """Columns for (c0, c1, c2) in percent units: y = M c - 100."""
    th, a, t = unpack(fam, q, thick)
    m = 1.0 - a * shape(v, fam, th, t)
    return (100.0 / B) * np.column_stack([m, v * m, v ** 2 * m])


def residual(q, v, y, fam, thick, B, W=None):
    M = design(v, fam, q, thick, B)
    rhs = y + 100.0
    if W is None:
        c, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        return M @ c - rhs
    WM = np.column_stack([W(M[:, j]) for j in range(M.shape[1])])
    Wr = W(rhs)
    c, *_ = np.linalg.lstsq(WM, Wr, rcond=None)
    return WM @ c - Wr


def linear_part(q, v, y, fam, thick, B, W=None):
    M = design(v, fam, q, thick, B)
    rhs = y + 100.0
    if W is not None:
        M = np.column_stack([W(M[:, j]) for j in range(M.shape[1])]); rhs = W(rhs)
    c, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    return c


def fit(v, y, fam, thick, B, starts, W=None, max_nfev=600):
    """Best of several starts. Returns (q, cost, result)."""
    lo, hi = bounds(fam, thick)
    best = None
    for q0 in starts:
        q0 = np.clip(q0, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        try:
            r = least_squares(residual, q0, bounds=(lo, hi), x_scale="jac",
                              args=(v, y, fam, thick, B, W), max_nfev=max_nfev)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best.x, 2 * best.cost, best


def canonical(fam, q):
    """Order the two sextets so that site 1 has the higher field."""
    if fam != "T" or q[1] >= q[5]:
        return q
    q = q.copy()
    s1, s2 = q[0:4].copy(), q[4:8].copy()
    q[0:4], q[4:8] = s2, s1
    q[8] = 1.0 - q[8]
    return q
