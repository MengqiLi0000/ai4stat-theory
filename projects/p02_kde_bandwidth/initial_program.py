"""Seed program for OpenEvolve. Only the EVOLVE block is mutated."""
import numpy as np


# EVOLVE-BLOCK-START
def select_bandwidth(x: np.ndarray) -> float:
    """Return a bandwidth for a Gaussian-kernel density estimate of the sample x."""
    n = len(x)
    sd = np.std(x, ddof=1)
    iqr = (np.percentile(x, 75) - np.percentile(x, 25)) / 1.349
    scale = min(sd, iqr) if iqr > 0 else sd
    return 0.9 * scale * n ** (-0.2)
# EVOLVE-BLOCK-END
