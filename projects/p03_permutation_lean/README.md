# Project 03 — Verified exactness of permutation and rank tests

## Research question
Theorems whose content is a finite group action are hypothesized to be substantially easier for neural
provers than measure-theoretic theorems of comparable length. The project tests this hypothesis by
formalizing exact permutation-test validity and the distribution-freeness of the Wilcoxon rank-sum
statistic, using the same provers and budgets as Project 01.

## Formal targets (`lean/AI4StatTheory/Permutation.lean`)
1. **Permutation-test validity.** For a finite group G acting on the sample space and a null distribution
   invariant under G, the p-value p(X) = |{g ∈ G : T(gX) ≥ T(X)}| / |G| satisfies ℙ(p(X) ≤ α) ≤ α.
   The combinatorial core—for any fixed orbit, at most α|G| elements have p ≤ α—is stated separately.
2. **Rank-sum distribution-freeness.** Under exchangeability with almost surely distinct values, the
   rank-sum statistic is uniformly distributed over size-m subsets of {1, …, m+n}.

## Computational counterpart (`exact_null.py`)
Exact rational null distributions of the rank-sum statistic by dynamic programming, and exact permutation
p-values by enumeration; `tests/test_p03.py` checks the tables against SciPy and checks the size of the
permutation test under a Cauchy null.

## Outcome measures
Autonomous closure rate per prover, compared with Project 01; the difference estimates the
domain-dependence of proof difficulty at matched statement length.
