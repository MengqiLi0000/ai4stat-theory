"""Classical bandwidth selectors for the Gaussian kernel (baselines)."""
from __future__ import annotations

import numpy as np
from scipy import optimize

SQRT2PI = np.sqrt(2 * np.pi)


def _scale(x: np.ndarray) -> float:
    sd = np.std(x, ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349
    return float(min(sd, iqr) if iqr > 0 else sd)


def silverman(x: np.ndarray) -> float:
    """Silverman's rule of thumb, 0.9 min(sd, IQR/1.349) n^{-1/5}."""
    return 0.9 * _scale(x) * len(x) ** (-0.2)


def scott(x: np.ndarray) -> float:
    """Normal-reference rule, 1.06 sd n^{-1/5}."""
    return 1.06 * float(np.std(x, ddof=1)) * len(x) ** (-0.2)


def _pairwise_sum(x: np.ndarray, fn, chunk: int = 1024) -> float:
    total = 0.0
    for i in range(0, len(x), chunk):
        d = x[i:i + chunk, None] - x[None, :]
        total += float(fn(d).sum())
    return total


def _psi(x: np.ndarray, r: int, g: float) -> float:
    """Kernel estimate of psi_r = int f^{(r)} f, using phi^{(r)} = He_r(z) phi(z) (r even)."""
    n = len(x)

    def phi_r(d):
        z = d / g
        if r == 4:
            he = z ** 4 - 6 * z ** 2 + 3
        elif r == 6:
            he = z ** 6 - 15 * z ** 4 + 45 * z ** 2 - 15
        else:
            raise ValueError("r must be 4 or 6")
        return he * np.exp(-0.5 * z * z) / SQRT2PI

    return _pairwise_sum(x, phi_r) / (n * n * g ** (r + 1))


def dpi(x: np.ndarray) -> float:
    """Two-stage direct plug-in selector (Wand & Jones, 1995, Sec. 3.6)."""
    n, s = len(x), _scale(x)
    psi8 = 105.0 / (32.0 * np.sqrt(np.pi) * s ** 9)
    g1 = (2 * 15 / SQRT2PI / (psi8 * n)) ** (1 / 9)        # -2 phi^(6)(0) = 30/sqrt(2pi)
    psi6 = _psi(x, 6, g1)
    g2 = (-2 * 3 / SQRT2PI / (psi6 * n)) ** (1 / 7)        # -2 phi^(4)(0) = -6/sqrt(2pi); psi6 < 0
    psi4 = _psi(x, 4, g2)
    rk = 1.0 / (2.0 * np.sqrt(np.pi))
    return float((rk / (psi4 * n)) ** 0.2)


def lscv(x: np.ndarray) -> float:
    """Least-squares (unbiased) cross-validation, minimized over log h."""
    n = len(x)

    def crit(log_h: float) -> float:
        h = np.exp(log_h)
        a = _pairwise_sum(x, lambda d: np.exp(-d * d / (4 * h * h))) / (n * n * 2 * h * np.sqrt(np.pi))
        b_all = _pairwise_sum(x, lambda d: np.exp(-0.5 * (d / h) ** 2))
        b = (b_all - n) / (n * (n - 1) * h * SQRT2PI)
        return a - 2 * b

    # The LSCV criterion is frequently multimodal; a global grid search followed
    # by bounded refinement avoids spurious small-h local minima.
    h0 = silverman(x)
    grid = np.linspace(np.log(h0 / 20), np.log(h0 * 3), 40)
    vals = [crit(g) for g in grid]
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(crit, bounds=(lo, hi), method="bounded")
    return float(np.exp(res.x if res.fun <= vals[k] else grid[k]))


BASELINES = {"silverman": silverman, "scott": scott, "dpi": dpi, "lscv": lscv}
