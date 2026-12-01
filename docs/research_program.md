# AI for Statistical Theory: A Research Program

## Abstract

Frontier reasoning models now attain medal-level performance on olympiad mathematics, and neural theorem
provers close a growing fraction of formal competition benchmarks. Whether these capabilities extend to
statistical theory remains largely unmeasured. Statistical arguments interleave finite combinatorics,
measure-theoretic probability and asymptotic analysis, and their correctness frequently hinges on regularity
conditions that are easily misapplied. This program comprises eight studies, four in nonparametric
statistics and four in high-dimensional statistics, designed to measure where current systems succeed, to
characterize where they fail, and to test whether they can produce new results. All studies share a common
model roster and evaluation methodology so that findings are comparable across studies.

## Model roster

Frontier reasoning models (GPT-5, o3, o4-mini, Claude Opus, Gemini 2.5 Pro and Deep Think, Grok 4);
open-weight reasoning models (gpt-oss-120b and 20b, DeepSeek-R1, Qwen3-235B-A22B, Kimi K2);
mathematics-specialized models (DeepSeek-Math-V2, DeepSeekMath-7B, Qwen2.5-Math, OpenMath-Nemotron); and
Lean 4 provers (DeepSeek-Prover-V2, Goedel-Prover-V2, Kimina-Prover).

---

## Part I — Nonparametric statistics

### Study 01. Autoformalization of distribution-free inference

**Target.** For exchangeable scores with almost surely distinct values and k = ⌈(1 − α)(n + 1)⌉ ≤ n + 1,
split conformal prediction satisfies 1 − α ≤ ℙ(Y_{n+1} ∈ Ĉ(X_{n+1})) ≤ 1 − α + 1/(n + 1).

**Question.** The proof consists of a short combinatorial core, uniformity of the test score's rank under
exchangeability, embedded in measure-theoretic bookkeeping. The study asks what fraction of this proof
current provers close autonomously, and whether residual failures stem from missing library infrastructure
or from reasoning errors.

**Method.** The theorem is decomposed into a seven-node lemma DAG. DeepSeek-Prover-V2, Goedel-Prover-V2 and
Kimina-Prover attempt each node at budgets k ∈ {1, 8, 32, 128}; GPT-5 and Claude Opus optionally supply
informal proof plans. Candidates are verified with the Lean kernel.

**Outcomes.** Closure rate by node type and budget; human proof effort for residual nodes; failure
attribution.

### Study 02. LLM-guided program search for bandwidth selection

**Question.** Can evolutionary program search, with a language model as mutation operator, discover kernel
density bandwidth selectors that dominate Silverman's rule, the Wand–Jones direct plug-in and least-squares
cross-validation in mean integrated squared error?

**Method.** OpenEvolve mutates a selector function under a fitness defined on six Marron–Wand densities;
four further Marron–Wand densities and three non-mixture densities are held out. Mutator models (o4-mini,
gpt-oss-120b, DeepSeek-R1, Qwen3) are compared at matched budgets.

**Outcomes.** Held-out relative MISE; empirical bandwidth scaling against the optimal n^{−1/5}; validity of
model-generated mechanistic explanations, tested by ablation.

### Study 03. Verified exactness of permutation and rank tests

**Hypothesis.** Theorems whose content is a finite group action are substantially easier for neural provers
than measure-theoretic theorems of comparable length.

**Method.** Formalization of (i) exact level-α validity of group-invariance tests and (ii) uniformity of
orderings under exchangeability, from which distribution-freeness of the Wilcoxon rank-sum statistic
follows. Provers and budgets match Study 01. Exact null distributions are computed in rational arithmetic
and validated against SciPy.

**Outcome.** Difference in closure rate relative to Study 01, as an estimate of the domain-dependence of
proof difficulty.

### Study 04. Process-supervised evaluation of graduate nonparametric reasoning

**Question.** Is model self-verification reliable on graduate-level statistical proofs, and does step-level
supervision reveal errors invisible to final-answer grading?

**Method.** Approximately 200 original problems (minimax rates over Hölder classes, bootstrap consistency,
DKW-type bounds, U-statistics, kernel smoothing), solved by GPT-5, o3, Claude Opus, Gemini 2.5 Deep Think,
DeepSeek-Math-V2 and Qwen3. Two experts label each step under the PRM800K convention; each model grades its
own and other models' solutions.

**Outcomes.** Gap between final-answer accuracy and full-solution validity; step-level AUROC of model
grades; self- versus cross-grading bias; agreement with experts (Cohen's κ).

---

## Part II — High-dimensional statistics

### Study 05. A machine-checked Lasso oracle inequality

**Target** (Wainwright, 2019, Thm 7.13(a)). Under the restricted eigenvalue condition with constant κ over
C₃(S) and λ ≥ 2‖Xᵀw/n‖_∞, every Lagrangian Lasso solution satisfies ‖β̂ − β*‖₂ ≤ (3/κ)√s λ.

**Question.** The proof separates into a deterministic half (basic inequality, cone membership, restricted
eigenvalue argument) and a probabilistic half (sub-Gaussian control of the good event). The study measures
the difference in prover performance between the two halves.

**Method.** Both halves are formalized; planner models propose missing concentration lemmas, admitted only
after kernel verification. If the probabilistic half proves infeasible, the good event is retained as a
hypothesis and the reduced scope is reported.

**Outcome.** To the project's knowledge, the first machine-checked guarantee for a high-dimensional
estimator, together with a quantitative account of the automation gap.

### Study 06. Program search for frames near the Welch bound

**Background.** The coherence of a unit-norm d × N frame satisfies μ ≥ √((N − d)/(d(N − 1))), with equality
exactly for equiangular tight frames, whose existence is open for many (d, N).

**Question.** Can FunSearch-style program search produce constructions improving on best-known packings, or
with superior empirical ℓ₁-recovery phase transitions?

**Method.** OpenEvolve evolves frame-construction programs seeded with harmonic frames; mutators include
gpt-oss-120b, DeepSeek-R1 and Gemini 2.5 Pro. Comparisons are made only against cited published tables.

**Outcome.** Any improvement on a best-known packing is an independently verifiable mathematical result.

### Study 07. Capability expansion versus sharpening under RLVR

**Question.** In a specialized derivational domain, does reinforcement learning with verifiable rewards
expand the set of solvable problems, or redistribute probability mass over solutions already reachable by
the base model?

**Method.** Procedurally generated problems with symbolic answers (Hoeffding sample sizes, sub-Gaussian
quantiles, Gaussian maxima, Johnson–Lindenstrauss dimension for training; matrix Bernstein and Davis–Kahan
held out). gpt-oss-20b, Qwen3-8B and DeepSeekMath-7B are trained with the simpleRL-reason recipe under a
symbolic-equivalence reward; o3 and GPT-5 provide frontier references.

**Outcome.** Unbiased pass@k for k ∈ {1, …, 256} before and after training. Improvement confined to small k
indicates sharpening; improvement at large k, particularly on held-out families, indicates capability
expansion.

### Study 08. Random-matrix derivations under simulation-based falsification

**Question.** How reliable are model derivations of high-dimensional asymptotic limits, and does iterative
falsification by Monte Carlo simulation render them dependable?

**Method.** Calibration on known results (the BBP transition, the Marchenko–Pastur law, ridgeless regression
risk), then extension to heteroscedastic and structured-spike variants for which simulation is the only
check. GPT-5, o3, Claude Opus, Gemini 2.5 Deep Think and DeepSeek-R1 receive up to three rounds of numerical
feedback. A discrepancy is recorded only if it fails to shrink with n at fixed aspect ratio.

**Outcomes.** First-attempt correctness; rounds to correction; failure taxonomy (illegitimate limit
interchange, unjustified self-averaging, Stieltjes-transform branch errors, regime confusion at phase
boundaries).

---

## Prioritization

Studies 02 and 08 require no model training and yield the earliest signal. Study 07 addresses an open
question on the mechanism of RLVR. Study 06 carries the highest probability of producing new mathematics.
Study 05 provides the most citable formal artifact.

## Threats to validity

Self-reported benchmark results for several roster models are not independently replicated; all headline
comparisons in this program are therefore re-measured under a common protocol. Training-data contamination
is controlled by original problem authorship (Study 04), procedural generation (Study 07) and held-out
families (Studies 02 and 07). Model identifiers and API behaviour change over time; all runs record exact
model versions and sampling parameters.
