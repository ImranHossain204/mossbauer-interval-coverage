"""
gls.py -- correlated-noise likelihoods for folded Mossbauer spectra.

Three noise descriptions, used both for fitting and for the
misspecification matrix of the ML paper:

  "ols"  : independent, equal-variance errors (what Phases 5-8 assumed)
  "ar"   : stationary AR(p), Yule-Walker coefficients, order 0..20 chosen by
           exact profiled-likelihood BIC, exact innovations factorisation
           (Toeplitz Cholesky, includes the stationary initial state).
           This is the primary analysis of the companion Physica B manuscript (Hossain et al., submitted).
  "fold" : the covariance implied by the 1,024 -> 512 fold of independent
           Poisson counts, Sigma = A diag(lam) A^T (fold.py). With linear
           interpolation A has two adjacent non-zeros per half, so Sigma is
           tridiagonal: the folded noise is exactly MA(1) with lag-1
           correlation w(1-w)/(w^2+(1-w)^2) (0.454 at FP = 512.11), and no
           correlation at lag >= 2. An AR(p) needs several orders to
           approximate an MA(1); this is consistent with the AR(3)-AR(5)
           selected for the Dy spectra in the companion Physica B manuscript.

Each description gives a whitening operator W (so that W r is white with
unit variance under the model) and the log-determinant needed for an exact
Gaussian likelihood.
"""

import numpy as np
from scipy.linalg import cholesky, solve_triangular, toeplitz, solve_toeplitz

import fold as FD


# ----------------------------------------------------------------- AR(p)
def acov(e, maxlag):
    e = np.asarray(e, float) - np.mean(e)
    n = len(e)
    return np.array([e[: n - k] @ e[k:] / n for k in range(maxlag + 1)])


def yule_walker(e, p):
    """AR coefficients phi (len p) and autocorrelation rho_0..rho_p."""
    g = acov(e, p)
    rho = g / g[0]
    if p == 0:
        return np.zeros(0), rho
    phi = solve_toeplitz(rho[:p], rho[1: p + 1])
    return phi, rho


def ar_acf(phi, rho_p, n):
    """Model autocorrelation to lag n-1 (YW matches lags 0..p exactly)."""
    p = len(phi)
    rho = np.zeros(n)
    rho[: p + 1] = rho_p[: p + 1]
    for k in range(p + 1, n):
        rho[k] = phi @ rho[k - p: k][::-1]
    return rho


class Whitener:
    """W r = L^{-1} r for a correlation (or covariance) matrix L L^T."""

    def __init__(self, C, scale_known=False):
        self.L = cholesky(C, lower=True)
        self.logdet = 2.0 * np.sum(np.log(np.diag(self.L)))
        self.scale_known = scale_known

    def __call__(self, r):
        return solve_triangular(self.L, r, lower=True, check_finite=False)

    def loglik(self, r):
        """Exact Gaussian log-likelihood; variance profiled if not known."""
        z = self(r)
        n = len(r)
        if self.scale_known:
            return -0.5 * (n * np.log(2 * np.pi) + self.logdet + z @ z)
        s2 = z @ z / n
        return -0.5 * (n * np.log(2 * np.pi * s2) + n + self.logdet)


def ar_whitener(phi, rho_p, n):
    return Whitener(toeplitz(ar_acf(phi, rho_p, n)))


def select_ar(e, pmax=20, return_table=False):
    """Order by exact profiled BIC (p coefficients counted)."""
    n = len(e)
    table = []
    for p in range(pmax + 1):
        phi, rho = yule_walker(e, p)
        # stationarity check: all roots of 1 - sum phi z^k outside unit circle
        if p and np.min(np.abs(np.roots(np.r_[-phi[::-1], 1.0]))) <= 1.0:
            continue
        W = ar_whitener(phi, rho, n)
        ll = W.loglik(e - np.mean(e))
        table.append((p, -2 * ll + p * np.log(n), phi, rho, W))
    best = min(table, key=lambda t: t[1])
    if return_table:
        return best, table
    return best


# ------------------------------------------------------- fold covariance
def fold_cov(F_model, fp=None):
    """Covariance of folded counts for expected folded counts F_model."""
    A = FD.fold_matrix(fp)
    lam = FD.lam_from_folded(F_model, fp)
    return (A * lam) @ A.T


def fold_whitener(F_model, fp=None, B=None):
    """
    Whitener for folded counts, or for percent absorption
    y = 100 (F/B - 1) when the baseline B is given. Scale is known
    (Poisson), so this is the oracle noise model.
    """
    S = fold_cov(F_model, fp)
    if B is not None:
        S = S * (100.0 / B) ** 2
    return Whitener(S, scale_known=True)


def lag1(e):
    e = np.asarray(e, float) - np.mean(e)
    return float(e[:-1] @ e[1:] / (e @ e))


# ------------------------------------------------------------ self-test
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B = 2.0e6
    F = np.full(FD.N_FOLD, B)
    S = fold_cov(F)
    off = S - np.diag(np.diag(S)) - np.diag(np.diag(S, 1), 1) - np.diag(np.diag(S, -1), -1)
    print("fold covariance: diag/B %.3f   lag-1 corr %.3f   max |lag>=2| %.1e"
          % (np.mean(np.diag(S)) / B,
             np.mean(np.diag(S, 1) / np.diag(S)[:-1]), np.abs(off).max()))
    Wf = fold_whitener(F)
    orders, l_raw, l_ar, l_fold, v_fold = [], [], [], [], []
    for i in range(40):
        e = FD.simulate(F, rng) - F
        (p, bic, phi, rho, W) = select_ar(e)
        orders.append(p)
        l_raw.append(lag1(e))
        l_ar.append(lag1(W(e - e.mean())))
        z = Wf(e)
        l_fold.append(lag1(z)); v_fold.append(np.var(z))
    print("simulated folded noise, 40 draws:")
    print("  raw lag-1            %.3f +- %.3f" % (np.mean(l_raw), np.std(l_raw)))
    print("  AR(p) order (BIC)    median %d, range %d-%d"
          % (np.median(orders), min(orders), max(orders)))
    print("  lag-1 after AR(p)    %.3f +- %.3f" % (np.mean(l_ar), np.std(l_ar)))
    print("  lag-1 after fold-W   %.3f +- %.3f   var %.3f (should be 1)"
          % (np.mean(l_fold), np.std(l_fold), np.mean(v_fold)))
