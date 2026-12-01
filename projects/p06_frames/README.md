# Project 06 — Program search for frames near the Welch bound

## Background
For a d × N unit-norm frame with N ≥ d, the mutual coherence satisfies the Welch bound
μ ≥ √((N − d)/(d(N − 1))), attained exactly by equiangular tight frames (ETFs). ETF existence is
characterized only for particular (d, N) families (harmonic frames from difference sets, Steiner ETFs,
SIC-POVMs for N = d²); for many sizes existence remains open, and for those sizes the best known
packings are tabulated empirically.

## Research question
Can LLM-guided program search, in the manner of FunSearch and AlphaEvolve, produce frame constructions
that improve upon best-known packings, or that achieve superior empirical ℓ₁-recovery phase transitions
relative to Gaussian ensembles?

## Design
- **Search space.** Programs `construct_frame(d, N)`, seeded with a randomized harmonic-frame search.
- **Fitness.** Inverse mean ratio of coherence to the Welch bound over the target sizes in `evaluator.py`.
- **Mutator comparison.** gpt-oss-120b, DeepSeek-R1 and Gemini 2.5 Pro at matched budgets.
- **Secondary objective.** Basis-pursuit recovery rate as a function of sparsity (`frames.l1_recovery_rate`).

## Reference values
Best-known complex packings must be imported from published tables (e.g. Sloane's Grassmannian packing
tables for the real case, and the literature on complex line packings). The repository deliberately
ships no reference numbers; comparisons are valid only against values taken from a cited source.

## Validation
`tests/test_p06.py` confirms that the harmonic frame from the (7, 3, 1) difference set {1, 2, 4} attains
the Welch bound exactly.
