"""Marron-Wand (1992) normal-mixture test densities plus out-of-family targets.

Each density exposes ``pdf(x)`` and ``sample(n, rng)``. Mixture parameters
follow Marron & Wand, "Exact mean integrated squared error", Ann. Statist.
20 (1992), Table 1, densities #1-#10.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class Mixture:
    name: str
    components: List[Tuple[float, float, float]]  # (weight, mean, sd)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return sum(w * stats.norm.pdf(x, m, s) for w, m, s in self.components)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        w = np.array([c[0] for c in self.components])
        idx = rng.choice(len(w), size=n, p=w / w.sum())
        mu = np.array([c[1] for c in self.components])[idx]
        sd = np.array([c[2] for c in self.components])[idx]
        return rng.normal(mu, sd)


@dataclass
class Scipy:
    name: str
    dist: object

    def pdf(self, x):
        return self.dist.pdf(x)

    def sample(self, n, rng):
        return self.dist.rvs(size=n, random_state=rng)


MARRON_WAND: Dict[str, Mixture] = {
    "mw01_gaussian": Mixture("mw01_gaussian", [(1.0, 0.0, 1.0)]),
    "mw02_skewed": Mixture("mw02_skewed", [(1 / 5, 0.0, 1.0), (1 / 5, 1 / 2, 2 / 3), (3 / 5, 13 / 12, 5 / 9)]),
    "mw03_strongly_skewed": Mixture("mw03_strongly_skewed",
                                    [(1 / 8, 3 * ((2 / 3) ** l - 1), (2 / 3) ** l) for l in range(8)]),
    "mw04_kurtotic": Mixture("mw04_kurtotic", [(2 / 3, 0.0, 1.0), (1 / 3, 0.0, 1 / 10)]),
    "mw05_outlier": Mixture("mw05_outlier", [(1 / 10, 0.0, 1.0), (9 / 10, 0.0, 1 / 10)]),
    "mw06_bimodal": Mixture("mw06_bimodal", [(1 / 2, -1.0, 2 / 3), (1 / 2, 1.0, 2 / 3)]),
    "mw07_separated_bimodal": Mixture("mw07_separated_bimodal", [(1 / 2, -3 / 2, 1 / 2), (1 / 2, 3 / 2, 1 / 2)]),
    "mw08_skewed_bimodal": Mixture("mw08_skewed_bimodal", [(3 / 4, 0.0, 1.0), (1 / 4, 3 / 2, 1 / 3)]),
    "mw09_trimodal": Mixture("mw09_trimodal", [(9 / 20, -6 / 5, 3 / 5), (9 / 20, 6 / 5, 3 / 5), (1 / 10, 0.0, 1 / 4)]),
    "mw10_claw": Mixture("mw10_claw", [(1 / 2, 0.0, 1.0)] + [(1 / 10, l / 2 - 1, 1 / 10) for l in range(5)]),
}

OUT_OF_FAMILY = {
    "t3": Scipy("t3", stats.t(df=3)),
    "lognormal": Scipy("lognormal", stats.lognorm(s=0.6)),
    "gamma2": Scipy("gamma2", stats.gamma(a=2.0)),
}

# Densities used for search fitness vs. held out for generalization.
TRAIN = ["mw01_gaussian", "mw02_skewed", "mw04_kurtotic", "mw06_bimodal", "mw07_separated_bimodal", "mw03_strongly_skewed"]
HELDOUT = ["mw05_outlier", "mw08_skewed_bimodal", "mw09_trimodal", "mw10_claw", "t3", "lognormal", "gamma2"]


def get(name: str):
    return MARRON_WAND.get(name) or OUT_OF_FAMILY[name]


def gaussian_kde(x_eval: np.ndarray, data: np.ndarray, h: float, chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(x_eval))
    for i in range(0, len(x_eval), chunk):
        z = (x_eval[i:i + chunk, None] - data[None, :]) / h
        out[i:i + chunk] = np.exp(-0.5 * z * z).sum(axis=1)
    return out / (len(data) * h * np.sqrt(2 * np.pi))


def ise(density, data: np.ndarray, h: float, grid: Optional[np.ndarray] = None) -> float:
    """Integrated squared error of the Gaussian KDE, by trapezoidal quadrature."""
    if grid is None:
        lo, hi = np.quantile(data, [0.0005, 0.9995])
        pad = 4 * max(h, 1e-3)
        grid = np.linspace(min(lo, -6) - pad, max(hi, 6) + pad, 4001)
    err = gaussian_kde(grid, data, h) - density.pdf(grid)
    return float(np.trapz(err * err, grid))
