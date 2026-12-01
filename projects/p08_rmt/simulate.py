"""Monte Carlo estimators matching ``theory.py``."""
from __future__ import annotations

import numpy as np


def spiked_top(ell: float, n: int, p: int, reps: int, rng: np.random.Generator):
    lam, ov = [], []
    for _ in range(reps):
        X = rng.standard_normal((n, p))
        X[:, 0] *= np.sqrt(ell)          # population covariance diag(ell, 1, ..., 1)
        w, V = np.linalg.eigh(X.T @ X / n)
        lam.append(w[-1])
        ov.append(V[0, -1] ** 2)
    return float(np.mean(lam)), float(np.mean(ov))


def ridgeless(n: int, p: int, r2: float, sigma2: float, reps: int, rng: np.random.Generator,
              n_test: int = 2000) -> float:
    risks = []
    for _ in range(reps):
        beta = rng.standard_normal(p)
        beta *= np.sqrt(r2) / np.linalg.norm(beta)
        X = rng.standard_normal((n, p))
        y = X @ beta + np.sqrt(sigma2) * rng.standard_normal(n)
        bhat = np.linalg.pinv(X) @ y
        risks.append(float(np.sum((bhat - beta) ** 2)))  # isotropic features: risk = ||bhat - beta||^2
    return float(np.mean(risks))


def mp_eigenvalues(n: int, p: int, rng: np.random.Generator) -> np.ndarray:
    X = rng.standard_normal((n, p))
    return np.linalg.eigvalsh(X.T @ X / n)
