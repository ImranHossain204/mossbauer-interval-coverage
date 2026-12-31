"""
fold.py -- the 1,024 -> 512 channel fold used for the archived spectra.

Reconstructed from the raw count files (no fold code survives). With FP the
header fold point (1-based, e.g. 512.11) and c = FP - 1 its 0-based value,
folded channel k (0..511) is

    F[k] = raw(c - 511.5 + k) + raw(c + 511.5 - k)

where raw(x) is linear interpolation between integer channels. Both halves
are therefore sampled half a channel either side of the fold centre. For
FP = 512.11 the interpolation weights are 0.39 / 0.61, and each folded
channel shares raw counts with its neighbours; under independent Poisson
counts this gives a lag-1 correlation of

    w(1 - w) / (w^2 + (1 - w)^2) = 0.454

which is the value the residual analysis of the archived spectra shows.

The first sampling position of channel 0 is -0.39 for FP = 512.11, just outside
the record. The archived folds interpolate there between raw channels 1023 and 0
(EDGE = "periodic", see edge_check.py). The simulations of the paper move that
one position to raw channel 0 (EDGE = "clamp", the default), in the generator
and in the covariance alike. No other channel is affected.

The archived percent-absorption file relates to F by
    y = 100 * (F / B - 1),   B = header baseline (folded counts).
"""

import os
import numpy as np

N_RAW, N_FOLD = 1024, 512
# Fold point used wherever fp is not passed. Overridable for the robustness
# study (MOSS_FP environment variable); the archive's value is 512.11.
FP_DEFAULT = float(os.environ.get("MOSS_FP", "512.11"))
EDGE = os.environ.get("MOSS_EDGE", "clamp")


def _weights(fp):
    c = fp - 1.0
    k = np.arange(N_FOLD, dtype=float)
    xa = c - 511.5 + k            # first half
    xb = c + 511.5 - k            # second half, mirrored
    out = []
    for x in (xa, xb):
        if EDGE == "clamp":
            x = np.clip(x, 0, N_RAW - 1)
        j = np.floor(x).astype(int)
        w = x - j
        if EDGE == "clamp":
            out.append((j, np.clip(j + 1, 0, N_RAW - 1), w))
        else:
            out.append((j % N_RAW, (j + 1) % N_RAW, w))
    return out


def fold(raw, fp=None):
    fp = FP_DEFAULT if fp is None else fp
    raw = np.asarray(raw, float)
    F = np.zeros(N_FOLD)
    for j0, j1, w in _weights(fp):
        F += (1 - w) * raw[j0] + w * raw[j1]
    return F


def fold_matrix(fp=None):
    """A (512 x 1024) with F = A @ raw. Folded covariance: A diag(N) A^T."""
    fp = FP_DEFAULT if fp is None else fp
    A = np.zeros((N_FOLD, N_RAW))
    r = np.arange(N_FOLD)
    for j0, j1, w in _weights(fp):
        np.add.at(A, (r, j0), 1 - w)
        np.add.at(A, (r, j1), w)
    return A


V0_CH, DV = 254.06, 0.04476        # header: zero channel (1-based), mm/s per channel


def k_to_v(k):
    """Velocity of (fractional, 0-based) folded channel k."""
    return (np.asarray(k, float) + 1.0 - V0_CH) * DV


def raw_k(fp=None):
    """Fractional folded-channel position of every raw channel."""
    fp = FP_DEFAULT if fp is None else fp
    c = fp - 1.0
    i = np.arange(N_RAW, dtype=float)
    return np.where(i <= c, i - c + 511.5, c + 511.5 - i)


def raw_velocities(fp=None):
    fp = FP_DEFAULT if fp is None else fp
    return k_to_v(raw_k(fp))


def lam_from_folded(F, fp=None):
    """Raw expectation from a smooth folded expectation: half on each half."""
    fp = FP_DEFAULT if fp is None else fp
    k = raw_k(fp)
    return 0.5 * np.interp(k, np.arange(N_FOLD), np.asarray(F, float))


def simulate_fn(fn, rng, fp=None):
    """
    Realistic folded spectrum: the model fn(v) (expected FOLDED counts at
    velocity v) is evaluated at the velocity of every raw channel, half of
    it is the raw expectation, raw Poisson counts are drawn and folded.
    The expected folded spectrum is therefore fn smoothed by the fold's
    linear interpolation, as in the real pipeline.
    """
    fp = FP_DEFAULT if fp is None else fp
    lam = 0.5 * fn(raw_velocities(fp))
    return fold(rng.poisson(np.clip(lam, 0, None)).astype(float), fp)


def simulate(F_model, rng, fp=None):
    """As simulate_fn, for a folded expectation given on the 512 channels."""
    fp = FP_DEFAULT if fp is None else fp
    lam = lam_from_folded(F_model, fp)
    return fold(rng.poisson(np.clip(lam, 0, None)).astype(float), fp)


def unfold_expectation(F_model, fp=None):
    """DEPRECATED (min-norm pseudo-inverse gives a non-physical, channel-
    to-channel oscillating raw expectation). Kept for old scripts only."""
    fp = FP_DEFAULT if fp is None else fp
    return np.clip(np.linalg.pinv(fold_matrix(fp)) @ np.asarray(F_model, float),
                   1e-9, None)
