"""Frame coherence, the Welch bound, and classical constructions.

A frame is a d x N complex matrix with unit-norm columns. Its mutual coherence
is mu = max_{i != j} |<f_i, f_j>|. For N >= d the Welch bound gives
mu >= sqrt((N - d) / (d (N - 1))), with equality exactly for equiangular
tight frames (ETFs).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def normalize(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=complex)
    return F / np.linalg.norm(F, axis=0, keepdims=True)


def coherence(F: np.ndarray) -> float:
    G = np.abs(normalize(F).conj().T @ normalize(F))
    np.fill_diagonal(G, 0.0)
    return float(G.max())


def welch_bound(d: int, N: int) -> float:
    if N <= d:
        return 0.0
    return float(np.sqrt((N - d) / (d * (N - 1))))


def harmonic_frame(N: int, rows: Sequence[int]) -> np.ndarray:
    """Rows of the N-point DFT matrix indexed by ``rows``; an ETF when ``rows`` is a difference set."""
    k = np.asarray(rows)[:, None]
    j = np.arange(N)[None, :]
    return np.exp(2j * np.pi * k * j / N) / np.sqrt(len(rows))


def random_gaussian(d: int, N: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return normalize(rng.standard_normal((d, N)) + 1j * rng.standard_normal((d, N)))


def frame_potential(F: np.ndarray) -> float:
    """sum_{i,j} |<f_i,f_j>|^2; minimized (= N^2/d) exactly by unit-norm tight frames."""
    G = normalize(F).conj().T @ normalize(F)
    return float(np.sum(np.abs(G) ** 2))


def l1_recovery_rate(F: np.ndarray, sparsity: int, trials: int = 50, seed: int = 0,
                     tol: float = 1e-4) -> float:
    """Fraction of random real s-sparse signals recovered exactly by basis pursuit (real part of F)."""
    from scipy.optimize import linprog

    A = np.real(normalize(F))
    d, N = A.shape
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(trials):
        x = np.zeros(N)
        supp = rng.choice(N, sparsity, replace=False)
        x[supp] = rng.standard_normal(sparsity)
        y = A @ x
        # min 1'(u+v) s.t. A(u - v) = y, u, v >= 0
        res = linprog(np.ones(2 * N), A_eq=np.hstack([A, -A]), b_eq=y, bounds=(0, None), method="highs")
        if res.success:
            xhat = res.x[:N] - res.x[N:]
            ok += np.linalg.norm(xhat - x) <= tol * max(1.0, np.linalg.norm(x))
    return ok / trials
