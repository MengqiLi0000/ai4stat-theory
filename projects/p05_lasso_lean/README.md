# Project 05 — A machine-checked Lasso oracle inequality

## Target theorem (Wainwright, *High-Dimensional Statistics*, 2019, Thm 7.13(a))
Let y = Xβ* + w with β* supported on S, |S| = s. Suppose X satisfies the restricted eigenvalue condition
(1/n)‖XΔ‖₂² ≥ κ‖Δ‖₂² for all Δ in the cone C₃(S) = {Δ : ‖Δ_{Sᶜ}‖₁ ≤ 3‖Δ_S‖₁}, and the regularization
satisfies λ ≥ 2‖Xᵀw/n‖_∞. Then any solution of the Lagrangian Lasso satisfies
‖β̂ − β*‖₂ ≤ (3/κ)√s λ.

## Decomposition
- **Deterministic half** (`lean/AI4StatTheory/Lasso.lean`): basic inequality from optimality, membership of
  the error in C₃(S), and the RE argument. Finite-dimensional linear algebra and norm inequalities.
- **Probabilistic half**: ℙ(‖Xᵀw/n‖_∞ ≤ λ/2) ≥ 1 − 2exp(−nλ²/(8σ²) + log p) for column-normalized X and
  σ-sub-Gaussian noise, via a union bound over sub-Gaussian tails.

## Research question
Does prover performance differ systematically between the two halves? The working hypothesis is near-full
automation of the deterministic half and substantial human or planner involvement in the probabilistic
half, owing to gaps in Mathlib's concentration-of-measure library.

## Planning models
GPT-5 and Claude Opus propose intermediate lemmas when DeepSeek-Prover-V2 or Goedel-Prover-V2 fail to close
a goal within budget; proposed lemmas are admitted only after independent Lean verification.

## Fallback
If formalizing the probabilistic half proves infeasible, the good event is stated as a hypothesis and the
reduced scope is reported explicitly.

## Numerical check
`python -m projects.p05_lasso_lean.numeric_check` certifies the theorem's hypotheses exactly (n > p, so the
minimum eigenvalue of XᵀX/n is a valid RE constant) and verifies the bound on the good event.
