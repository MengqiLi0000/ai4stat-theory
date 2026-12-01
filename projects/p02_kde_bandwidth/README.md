# Project 02 — LLM-guided program search for adaptive bandwidth selection

## Research question
Can evolutionary program search, with a language model as the mutation operator,
produce kernel density bandwidth selectors that Pareto-dominate the classical
selectors (Silverman's rule, the two-stage direct plug-in of Wand & Jones, and
least-squares cross-validation) in mean integrated squared error (MISE)?

## Design
- **Search space.** Python functions `select_bandwidth(x) -> h`, seeded with Silverman's rule (`initial_program.py`).
- **Fitness.** Negative mean log MISE ratio relative to Silverman over the training densities
  (Marron–Wand #1–4, #6–7) at n ∈ {100, 400, 1600}, minus a small program-length penalty (`evaluator.py`).
- **Held-out evaluation.** Marron–Wand #5, #8–10 and three non-mixture densities (t₃, log-normal, Gamma(2)).
  Held-out scores are logged but never used for selection.
- **Mutator comparison.** Independent runs with o4-mini, gpt-oss-120b, DeepSeek-R1 and Qwen3-235B as the
  mutation model, at matched iteration budgets.

## Outcome measures
1. Held-out relative MISE of the best program per mutator.
2. Empirical bandwidth scaling: slope of log h against log n, compared with the asymptotically optimal −1/5.
3. Interpretability: frontier models (GPT-5, Claude Opus) produce mechanistic explanations of evolved
   programs; each explanation is tested by ablating the component it identifies.

## Threats to validity
Overfitting to the training densities is the principal risk; the held-out split, the length penalty and the
interpretability ablations are the corresponding controls.

## Usage
```bash
python -m projects.p02_kde_bandwidth.benchmark --split all --reps 20      # baseline table
python -m openevolve.cli projects/p02_kde_bandwidth/initial_program.py \
       projects/p02_kde_bandwidth/evaluator.py --config projects/p02_kde_bandwidth/config.yaml
```
