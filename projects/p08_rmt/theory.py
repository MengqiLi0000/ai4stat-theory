"""Closed-form asymptotics used as ground truth in Project 08.

Aspect ratio gamma = p / n throughout.
"""
from __future__ import annotations

import numpy as np


def bbp_top_eigenvalue(ell: float, gamma: float) -> float:
    """Limit of the top sample-covariance eigenvalue under a rank-one spike of size ell (Baik-Ben Arous-Peche)."""
    if ell > 1 + np.sqrt(gamma):
        return ell * (1 + gamma / (ell - 1))
    return (1 + np.sqrt(gamma)) ** 2


def bbp_overlap(ell: float, gamma: float) -> float:
    """Limit of the squared cosine between top sample and population eigenvectors (Paul, 2007)."""
    if ell > 1 + np.sqrt(gamma):
        return (1 - gamma / (ell - 1) ** 2) / (1 + gamma / (ell - 1))
    return 0.0


def marchenko_pastur_pdf(x: np.ndarray, gamma: float, sigma2: float = 1.0) -> np.ndarray:
    """Marchenko-Pastur density (absolutely continuous part) for gamma <= 1."""
    a, b = sigma2 * (1 - np.sqrt(gamma)) ** 2, sigma2 * (1 + np.sqrt(gamma)) ** 2
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    inside = (x > a) & (x < b)
    out[inside] = np.sqrt((b - x[inside]) * (x[inside] - a)) / (2 * np.pi * sigma2 * gamma * x[inside])
    return out


def ridgeless_risk(gamma: float, snr_r2: float, sigma2: float) -> float:
    """Prediction risk of min-norm least squares with isotropic features (Hastie et al., 2022, Thm 1)."""
    if gamma < 1:
        return sigma2 * gamma / (1 - gamma)
    if gamma > 1:
        return snr_r2 * (1 - 1 / gamma) + sigma2 / (gamma - 1)
    return float("inf")
