/-
Project 01 — Split conformal prediction: finite-sample coverage.

Statements are proof targets for the prover evaluation; every `sorry` is an
open node in the lemma DAG of `projects/p01_conformal_lean/lemma_dag.json`.

Scores of the n calibration points and the test point are collected in
`x : Fin (n+1) → ℝ`, the test point at index `Fin.last n`. With distinct
scores, the test point is covered by the split-conformal set at level α
exactly when its rank among all n+1 scores is at most k = ⌈(1-α)(n+1)⌉.
-/
import Mathlib

open MeasureTheory Finset

namespace AI4StatTheory.Conformal

variable {n : ℕ}

/-- Rank of coordinate `i`: the number of coordinates not exceeding `x i`. -/
noncomputable def rank (x : Fin (n + 1) → ℝ) (i : Fin (n + 1)) : ℕ :=
  #{j | x j ≤ x i}

/-- Exchangeability of a law on `ℝ^(n+1)`. -/
def Exchangeable (μ : Measure (Fin (n + 1) → ℝ)) : Prop :=
  ∀ σ : Equiv.Perm (Fin (n + 1)), μ.map (fun x => x ∘ σ) = μ

/-- L1. With distinct values, ranks form a permutation of `1, …, n+1`. -/
theorem rank_bijective (x : Fin (n + 1) → ℝ) (hx : Function.Injective x) :
    ∀ m, 1 ≤ m → m ≤ n + 1 → ∃! i, rank x i = m := by
  sorry

/-- L2 (combinatorial core). With distinct values, exactly `k` coordinates have rank `≤ k`. -/
theorem card_rank_le (x : Fin (n + 1) → ℝ) (hx : Function.Injective x) {k : ℕ}
    (hk : k ≤ n + 1) : #{i | rank x i ≤ k} = k := by
  sorry

/-- L3. Rank is equivariant under relabelling of coordinates. -/
theorem rank_comp_perm (x : Fin (n + 1) → ℝ) (σ : Equiv.Perm (Fin (n + 1))) (i : Fin (n + 1)) :
    rank (x ∘ σ) i = rank x (σ i) := by
  sorry

/-- L4. Under exchangeability, every coordinate has the same probability of rank `≤ k`. -/
theorem rank_le_prob_eq (μ : Measure (Fin (n + 1) → ℝ)) [IsProbabilityMeasure μ]
    (hex : Exchangeable μ) (k : ℕ) (i j : Fin (n + 1)) :
    μ {x | rank x i ≤ k} = μ {x | rank x j ≤ k} := by
  sorry

/-- L5 (rank uniformity). `ℙ(rank of the test score ≤ k) = k/(n+1)`. -/
theorem prob_rank_le (μ : Measure (Fin (n + 1) → ℝ)) [IsProbabilityMeasure μ]
    (hex : Exchangeable μ) (hdist : ∀ᵐ x ∂μ, Function.Injective x) {k : ℕ} (hk : k ≤ n + 1) :
    μ {x | rank x (Fin.last n) ≤ k} = (k : ENNReal) / (n + 1) := by
  sorry

/-- Main theorem: marginal coverage `≥ 1 - α`. -/
theorem coverage_lower (μ : Measure (Fin (n + 1) → ℝ)) [IsProbabilityMeasure μ]
    (hex : Exchangeable μ) (hdist : ∀ᵐ x ∂μ, Function.Injective x) {α : ℝ}
    (hα : 0 < α) (hα1 : α < 1) (hk : ⌈(1 - α) * (n + 1)⌉₊ ≤ n + 1) :
    ENNReal.ofReal (1 - α) ≤ μ {x | rank x (Fin.last n) ≤ ⌈(1 - α) * (n + 1)⌉₊} := by
  sorry

/-- Main theorem: coverage `≤ 1 - α + 1/(n+1)` when scores are almost surely distinct. -/
theorem coverage_upper (μ : Measure (Fin (n + 1) → ℝ)) [IsProbabilityMeasure μ]
    (hex : Exchangeable μ) (hdist : ∀ᵐ x ∂μ, Function.Injective x) {α : ℝ}
    (hα : 0 < α) (hα1 : α < 1) (hk : ⌈(1 - α) * (n + 1)⌉₊ ≤ n + 1) :
    μ {x | rank x (Fin.last n) ≤ ⌈(1 - α) * (n + 1)⌉₊} ≤ ENNReal.ofReal (1 - α + 1 / (n + 1)) := by
  sorry

end AI4StatTheory.Conformal
