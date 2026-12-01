# Project 08 — Random-matrix derivations under simulation-based falsification

## Research question
How reliable are frontier-model derivations of high-dimensional asymptotic limits, and does a loop of
derivation, Monte Carlo falsification and feedback convert them into a dependable conjecture generator?

## Calibration tasks (closed forms in `theory.py`)
- **BBP transition.** For a rank-one spike ℓ and γ = p/n, the top sample eigenvalue converges to
  ℓ(1 + γ/(ℓ − 1)) when ℓ > 1 + √γ and to (1 + √γ)² otherwise; the squared eigenvector overlap converges
  to (1 − γ/(ℓ−1)²)/(1 + γ/(ℓ−1)) above the threshold and to 0 below it.
- **Marchenko–Pastur law** for the bulk spectrum.
- **Ridgeless regression** (Hastie et al., 2022): limiting risk σ²γ/(1 − γ) for γ < 1 and
  r²(1 − 1/γ) + σ²/(γ − 1) for γ > 1.

## Extension tasks
Heteroscedastic noise profiles and structured multi-spike models, for which simulation provides the only
available check.

## Models
GPT-5, o3, Claude Opus, Gemini 2.5 Deep Think and DeepSeek-R1, each with up to three feedback rounds.

## Finite-size control
A discrepancy is recorded only if the relative gap between prediction and simulation fails to shrink as n
increases at fixed γ (`loop.falsify`), so that O(n^{-1/2}) or O(n^{-2/3}) finite-size effects are not
mistaken for derivation errors.

## Outcome measures
First-attempt correctness rate; rounds to correction; a failure taxonomy (illegitimate limit interchange,
unjustified self-averaging, incorrect Stieltjes-transform branch selection, regime confusion at phase
boundaries).
