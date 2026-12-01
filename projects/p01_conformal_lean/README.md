# Project 01 — Autoformalization of distribution-free inference: conformal coverage in Lean 4

## Target
For exchangeable scores with almost surely distinct values and k = ⌈(1 − α)(n + 1)⌉ ≤ n + 1, the
split-conformal set satisfies 1 − α ≤ ℙ(Y_{n+1} ∈ Ĉ(X_{n+1})) ≤ 1 − α + 1/(n + 1). The formal statements
(`lean/AI4StatTheory/Conformal.lean`) express coverage through the rank of the test score, which is
equivalent under distinct scores.

## Lemma DAG (`lemma_dag.json`)
Combinatorial nodes (rank bijectivity, counting, permutation equivariance) feed measure-theoretic nodes
(equal marginal rank probabilities under exchangeability, rank uniformity), which feed two arithmetic
corollaries (lower and upper coverage).

## Research question
What fraction of the DAG can current neural provers close autonomously at a fixed sampling budget, and
are failures attributable to missing Mathlib infrastructure or to reasoning errors?

## Protocol
- **Provers.** DeepSeek-Prover-V2, Goedel-Prover-V2 and Kimina-Prover; budgets k ∈ {1, 8, 32, 128}.
- **Planners.** Optional proof plans from GPT-5 or Claude Opus, prepended to the prover prompt; runs
  with and without a planner isolate the planner's contribution.
- **Verification.** Each candidate is spliced into the file and checked with `lake env lean`; only
  error-free, `sorry`-free proofs count.
- **Failure attribution.** Unclosed nodes are classified by manual inspection as (a) missing library
  lemma, (b) incorrect proof strategy, or (c) tactic-level error.

## Outcome measures
Closure rate by node kind and budget; human-written proof lines required for the residual nodes;
failure-attribution distribution.

## Usage
```bash
python -m projects.p01_conformal_lean.run_provers --budget 32 --planner gpt-5
```
