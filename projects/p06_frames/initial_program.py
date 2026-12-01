"""Seed program for OpenEvolve: construct a d x N unit-norm complex frame."""
import numpy as np


# EVOLVE-BLOCK-START
def construct_frame(d: int, N: int) -> np.ndarray:
    """Return a d x N complex matrix whose columns should have low mutual coherence."""
    rng = np.random.default_rng(0)
    best, best_mu = None, np.inf
    for _ in range(20):
        rows = np.sort(rng.choice(N, d, replace=False))
        F = np.exp(2j * np.pi * rows[:, None] * np.arange(N)[None, :] / N)
        F = F / np.linalg.norm(F, axis=0, keepdims=True)
        G = np.abs(F.conj().T @ F)
        np.fill_diagonal(G, 0)
        if G.max() < best_mu:
            best, best_mu = F, G.max()
    return best
# EVOLVE-BLOCK-END
