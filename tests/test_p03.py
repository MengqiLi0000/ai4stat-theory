from fractions import Fraction

from scipy import stats

from projects.p03_permutation_lean.exact_null import (empirical_size, permutation_pvalue, ranksum_counts,
                                                      ranksum_pmf, ranksum_upper_pvalue)
from math import comb


def test_ranksum_counts_total():
    for m, n in [(3, 4), (5, 5), (2, 9)]:
        assert sum(ranksum_counts(m, n).values()) == comb(m + n, m)


def test_ranksum_matches_scipy_exact():
    # Upper-tail p-values P(W >= w) must equal SciPy's exact Mann-Whitney P(U >= u), U = W - m(m+1)/2.
    m, n = 5, 6
    for w in range(m * (m + 1) // 2, m * (m + 1) // 2 + m * n + 1):
        ranks_x = None
        # Realize a sample whose first group has rank sum exactly w (greedy over sorted subsets).
        from itertools import combinations
        for c in combinations(range(1, m + n + 1), m):
            if sum(c) == w:
                ranks_x = c
                break
        x = list(ranks_x)
        y = [r for r in range(1, m + n + 1) if r not in ranks_x]
        p_ref = stats.mannwhitneyu(x, y, alternative="greater", method="exact").pvalue
        assert abs(float(ranksum_upper_pvalue(w, m, n)) - p_ref) < 1e-12
    pmf = ranksum_pmf(m, n)
    assert sum(pmf.values()) == 1
    assert sum(s * p for s, p in pmf.items()) == Fraction(m * (m + n + 1), 2)


def test_permutation_pvalue_identity_statistic():
    # With a constant statistic every relabeling ties, so the exact p-value is 1.
    assert permutation_pvalue([1.0, 2.0], [3.0, 4.0], lambda a, b: 0.0) == 1


def test_permutation_test_exact_level():
    size = empirical_size(4, 4, alpha=0.1, reps=300, seed=0)
    assert size <= 0.1 + 3 * (0.1 * 0.9 / 300) ** 0.5
