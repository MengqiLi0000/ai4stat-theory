# Project 04 — Process-supervised evaluation of graduate nonparametric reasoning

## Research question
Is the self-verification of current reasoning models reliable on graduate-level statistical proofs, and
does step-level (process) supervision expose errors that final-answer grading misses?

## Benchmark
Approximately 200 original problems covering minimax rates over Hölder classes, bootstrap consistency,
DKW-type bounds, U-statistics and kernel smoothing. Problems are written for the benchmark and withheld
from public release until evaluation is complete, to control contamination. `problems/sample.jsonl`
contains four illustrative items; the schema is in `schema.md`.

## Protocol
1. **Solving.** GPT-5, o3, Claude Opus, Gemini 2.5 Pro/Deep Think, DeepSeek-Math-V2 and Qwen3-235B produce
   step-segmented solutions (`run_solvers.py`).
2. **Expert labelling.** Two experts label each step valid / neutral / invalid (PRM800K convention), with
   adjudication of disagreements.
3. **Model grading.** Each model assigns a validity probability to every step of its own and other
   models' solutions (`run_graders.py`).

## Outcome measures (`analyze.py`)
- Gap between final-answer accuracy and full-solution validity, per solver.
- Step-level AUROC of model validity probabilities against expert labels, per grader.
- Self-grading versus cross-grading AUROC (self-preference bias).
- Cohen's κ between thresholded model grades and expert labels.

## Relevance
Step-level reliability, rather than final-answer accuracy, determines whether a model can be deployed as
an autonomous tutor or grader for advanced statistics.
