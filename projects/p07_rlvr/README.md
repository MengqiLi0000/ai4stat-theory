# Project 07 — Capability expansion versus probability sharpening under RLVR

## Research question
For derivations in a specialized mathematical domain, does reinforcement learning with verifiable rewards
(RLVR) expand the set of problems a model can solve, or does it concentrate probability mass on solutions
already within the base model's sampling support?

## Design
- **Data.** Procedurally generated problems with symbolic answers (`generator.py`): Hoeffding sample size,
  sub-Gaussian quantiles, Gaussian maxima, Johnson–Lindenstrauss dimension (training families); matrix
  Bernstein and Davis–Kahan (held-out families).
- **Reward.** Binary symbolic equivalence of the final boxed expression (`reward.py`), robust to
  format variation and resistant to answer-format exploitation.
- **Policies.** gpt-oss-20b, Qwen3-8B and DeepSeekMath-7B, trained with the simpleRL-reason recipe
  (verl backend). o3 and GPT-5 are evaluated as frontier references without training.
- **Primary measurement.** Unbiased pass@k for k ∈ {1, 4, 16, 64, 256} before and after training
  (`evaluate_passk.py`), separately on training and held-out families.

## Interpretation
Pass@1 improvement with unchanged or reduced pass@256 indicates sharpening; improvement at large k,
particularly on held-out families, indicates expanded capability.

## Controls
Contamination audit of generated templates against public corpora; equal training compute per policy;
three seeds per configuration.

## Usage
```bash
python -m projects.p07_rlvr.prepare_simplerl --out runs/p07         # parquet for verl/simpleRL
python -m projects.p07_rlvr.evaluate_passk --models o3 gpt-oss-20b --split heldout
```
