/-
Project 05 — Deterministic half of the Lasso ℓ₂ oracle inequality
(Wainwright, High-Dimensional Statistics, 2019, Theorem 7.13(a)).

The probabilistic half (the good event holds with high probability under
sub-Gaussian noise) is stated in `projects/p05_lasso_lean/README.md` and is
added once the required concentration lemmas are available.
-/
import Mathlib

open Finset

namespace AI4StatTheory.Lasso

variable {n p : ℕ}

/-- ℓ₁ norm over a set of coordinates. -/
def l1On (s : Finset (Fin p)) (v : Fin p → ℝ) : ℝ := ∑ i ∈ s, |v i|

/-- Squared Euclidean norm. -/
def sq {m : ℕ} (v : Fin m → ℝ) : ℝ := ∑ i, v i ^ 2

/-- Lagrangian Lasso objective `(1/2n)‖y - Xb‖² + λ‖b‖₁`. -/
noncomputable def objective (X : Matrix (Fin n) (Fin p) ℝ) (y : Fin n → ℝ) (lam : ℝ) (b : Fin p → ℝ) : ℝ :=
  sq (y - X.mulVec b) / (2 * n) + lam * l1On univ b

/-- The good event `λ ≥ 2 ‖Xᵀw / n‖_∞`. -/
def GoodEvent (X : Matrix (Fin n) (Fin p) ℝ) (w : Fin n → ℝ) (lam : ℝ) : Prop :=
  ∀ j, 2 * |(∑ i, X i j * w i) / n| ≤ lam

/-- Restricted eigenvalue condition with constant `κ` over the cone `C₃(S)`. -/
def RE (X : Matrix (Fin n) (Fin p) ℝ) (S : Finset (Fin p)) (κ : ℝ) : Prop :=
  ∀ Δ : Fin p → ℝ, l1On Sᶜ Δ ≤ 3 * l1On S Δ → κ * sq Δ ≤ sq (X.mulVec Δ) / n


/-- L2 (cone condition). On the good event the Lasso error lies in `C₃(S)`. -/
theorem error_in_cone (X : Matrix (Fin n) (Fin p) ℝ) (S : Finset (Fin p)) (β b : Fin p → ℝ)
    (w y : Fin n → ℝ) (lam : ℝ) (hn : 0 < n) (hlam : 0 < lam)
    (hy : y = X.mulVec β + w) (hsupp : ∀ i ∉ S, β i = 0)
    (hopt : ∀ b', objective X y lam b ≤ objective X y lam b')
    (hgood : GoodEvent X w lam) :
    l1On Sᶜ (b - β) ≤ 3 * l1On S (b - β) := by
  sorry

/-- Main theorem: `‖β̂ - β*‖₂ ≤ (3/κ) √s λ`. -/
theorem l2_error_bound (X : Matrix (Fin n) (Fin p) ℝ) (S : Finset (Fin p)) (β b : Fin p → ℝ)
    (w y : Fin n → ℝ) (lam κ : ℝ) (hn : 0 < n) (hlam : 0 < lam) (hκ : 0 < κ)
    (hy : y = X.mulVec β + w) (hsupp : ∀ i ∉ S, β i = 0)
    (hopt : ∀ b', objective X y lam b ≤ objective X y lam b')
    (hgood : GoodEvent X w lam) (hre : RE X S κ) :
    Real.sqrt (sq (b - β)) ≤ 3 / κ * Real.sqrt S.card * lam := by
  sorry

end AI4StatTheory.Lasso
