"""Exact null distributions for permutation and rank tests.

The Wilcoxon rank-sum null distribution is obtained by dynamic programming over
subsets of {1, ..., m+n}; it is distribution-free under exchangeability and is
the computational counterpart of the Lean statement in
``lean/AI4StatTheory/Permutation.lean``.
"""
from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from typing import Callable, Dict, Sequence

import numpy as np


def ranksum_counts(m: int, n: int) -> Dict[int, int]:
    """Number of size-m subsets of {1..m+n} with each possible rank sum W."""
    N = m + n
    # dp[k][s] = number of k-subsets of {1..i} with sum s, rolled over i.
    max_s = sum(range(N - m + 1, N + 1))
    dp = np.zeros((m + 1, max_s + 1), dtype=object)
    dp[0][0] = 1
    for i in range(1, N + 1):
        for k in range(min(i, m), 0, -1):
            dp[k][i:] = dp[k][i:] + dp[k - 1][: max_s + 1 - i]
    return {s: int(dp[m][s]) for s in range(max_s + 1) if dp[m][s]}


def ranksum_pmf(m: int, n: int) -> Dict[int, Fraction]:
    counts = ranksum_counts(m, n)
    total = sum(counts.values())
    return {s: Fraction(c, total) for s, c in counts.items()}


def ranksum_upper_pvalue(w: int, m: int, n: int) -> Fraction:
    return sum((p for s, p in ranksum_pmf(m, n).items() if s >= w), Fraction(0))


def permutation_pvalue(x: Sequence[float], y: Sequence[float],
                       stat: Callable[[np.ndarray, np.ndarray], float]) -> Fraction:
    """Exact two-sample permutation p-value |{g : T(gZ) >= T(Z)}| / |G| over all relabelings."""
    z = np.concatenate([x, y])
    m, N = len(x), len(z)
    t_obs = stat(np.asarray(x), np.asarray(y))
    ge = total = 0
    for idx in itertools.combinations(range(N), m):
        mask = np.zeros(N, dtype=bool)
        mask[list(idx)] = True
        total += 1
        ge += stat(z[mask], z[~mask]) >= t_obs - 1e-12
    return Fraction(ge, total)


def empirical_size(m: int, n: int, alpha: float, reps: int, seed: int = 0) -> float:
    """Monte Carlo rejection rate of the exact permutation test under a null with heavy tails."""
    rng = np.random.default_rng(seed)
    diff = lambda a, b: float(a.mean() - b.mean())
    rejections = 0
    for _ in range(reps):
        z = rng.standard_cauchy(m + n)
        rejections += permutation_pvalue(z[:m], z[m:], diff) <= alpha
    return rejections / reps


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit exact Wilcoxon rank-sum null tables as JSON.")
    ap.add_argument("--max", type=int, default=10, help="largest group size")
    args = ap.parse_args()
    tables = {f"{m},{n}": {str(s): str(p) for s, p in ranksum_pmf(m, n).items()}
              for m in range(1, args.max + 1) for n in range(m, args.max + 1)}
    print(json.dumps(tables))


if __name__ == "__main__":
    main()
