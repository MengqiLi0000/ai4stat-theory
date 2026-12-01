/-
Project 03 — Exact validity of group-invariance (permutation) tests and
distribution-freeness of rank statistics.
-/
import Mathlib

open MeasureTheory Finset

namespace AI4StatTheory.Permutation

section GroupTest

variable {G Ω : Type*} [Group G] [Fintype G] [MulAction G Ω]

/-- Exact Monte-Carlo-free p-value of the group-invariance test with statistic `T`. -/
noncomputable def pvalue (T : Ω → ℝ) (ω : Ω) : ℝ :=
  (#{g : G | T ω ≤ T (g • ω)} : ℝ) / Fintype.card G

/-- Combinatorial core: within any orbit, at most `α |G|` group elements yield `p ≤ α`. -/
theorem card_pvalue_le (T : Ω → ℝ) (ω : Ω) (α : ℝ) :
    (#{h : G | pvalue (G := G) T (h • ω) ≤ α} : ℝ) ≤ α * Fintype.card G := by
  sorry

variable [MeasurableSpace Ω] [MeasurableSpace G] [DiscreteMeasurableSpace G] [MeasurableSMul G Ω]

/-- Main theorem: under a `G`-invariant null law the test has exact level `α`. -/
theorem level (μ : Measure Ω) [IsProbabilityMeasure μ] (hinv : ∀ g : G, μ.map (g • ·) = μ)
    (T : Ω → ℝ) (hT : Measurable T) (α : ℝ) (hα : 0 ≤ α) :
    μ {ω | pvalue (G := G) T ω ≤ α} ≤ ENNReal.ofReal α := by
  sorry

end GroupTest

section Ranks

variable {N : ℕ}

/-- Under exchangeability with almost surely distinct coordinates, every ordering is equally likely.
The distribution-freeness of the Wilcoxon rank-sum statistic is a corollary. -/
theorem ordering_uniform (μ : Measure (Fin N → ℝ)) [IsProbabilityMeasure μ]
    (hex : ∀ σ : Equiv.Perm (Fin N), μ.map (fun x => x ∘ σ) = μ)
    (hdist : ∀ᵐ x ∂μ, Function.Injective x) (σ : Equiv.Perm (Fin N)) :
    μ {x | StrictMono (x ∘ σ)} = 1 / (N.factorial : ENNReal) := by
  sorry

end Ranks

end AI4StatTheory.Permutation
