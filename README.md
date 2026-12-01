# AI for Statistical Theory

Research infrastructure for evaluating and extending the capabilities of frontier reasoning models,
open-weight models and neural theorem provers on **nonparametric** and **high-dimensional** statistical
theory.

Competition mathematics has become a standard testbed for machine reasoning; statistical theory has
received comparatively little attention, despite combining finite combinatorics, measure theory and
asymptotic analysis under assumptions that are easily misapplied. The project comprises eight studies that
share a common model roster, evaluation metrics and formal-verification toolchain, so that results are
comparable across studies.

## Studies

| # | Study | Area | Method | Primary outcome |
|---|---|---|---|---|
| [01](projects/p01_conformal_lean) | Conformal coverage in Lean 4 | Nonparametric | Neural provers + planners | Autonomous closure rate of a lemma DAG |
| [02](projects/p02_kde_bandwidth) | Bandwidth selection by program search | Nonparametric | OpenEvolve | Held-out relative MISE |
| [03](projects/p03_permutation_lean) | Exactness of permutation and rank tests | Nonparametric | Neural provers + exact computation | Closure rate vs. Study 01 |
| [04](projects/p04_grading_benchmark) | Process-supervised grading benchmark | Nonparametric | Expert step labels | Step-level AUROC; answer–validity gap |
| [05](projects/p05_lasso_lean) | Machine-checked Lasso oracle inequality | High-dimensional | Neural provers + planners | Deterministic vs. probabilistic closure |
| [06](projects/p06_frames) | Frames near the Welch bound | High-dimensional | FunSearch-style program search | Coherence relative to best-known packings |
| [07](projects/p07_rlvr) | Capability expansion under RLVR | High-dimensional | simpleRL-reason (verl) | pass@1 vs. pass@k shift |
| [08](projects/p08_rmt) | Random-matrix derivations under falsification | High-dimensional | Derivation–simulation loop | First-attempt correctness; failure taxonomy |

A full statement of motivation, hypotheses and protocols is given in
[docs/research_program.md](docs/research_program.md).

## Model roster

Defined once in [configs/models.yaml](configs/models.yaml) and accessed through a single HTTP client
([src/ai4stat/models.py](src/ai4stat/models.py)).

| Role | Models |
|---|---|
| Frontier reasoning (API) | GPT-5, o3, o4-mini, Claude Opus, Gemini 2.5 Pro / Deep Think, Grok 4 |
| Open-weight reasoning | gpt-oss-120b / 20b, DeepSeek-R1, Qwen3-235B-A22B, Kimi K2 |
| Mathematics-specialized | DeepSeek-Math-V2, DeepSeekMath-7B, Qwen2.5-Math-72B, OpenMath-Nemotron |
| Formal provers (Lean 4) | DeepSeek-Prover-V2, Goedel-Prover-V2, Kimina-Prover |

Open-weight models are served through any OpenAI-compatible endpoint (vLLM, SGLang). Model identifiers in
the roster should be checked against provider documentation before use.

## Repository layout

```
configs/models.yaml          model roster
src/ai4stat/                 shared client, metrics (pass@k, AUROC, Cohen's κ), symbolic answer checking
lean/AI4StatTheory/          Lean 4 + Mathlib formal targets (Studies 01, 03, 05)
projects/pNN_*/              per-study code, configuration and protocol
tests/                       unit and statistical tests for all computational components
docs/research_program.md     research program
```

## Formal targets

`lean/` is a Lake project depending on Mathlib. All statements compile; proofs are deliberately left as
`sorry`, since closing them is the object of Studies 01, 03 and 05.

```bash
cd lean && lake exe cache get && lake build
```

## Installation and tests

```bash
pip install -e ".[dev]"          # Python ≥ 3.9
pytest                           # 23 tests; no API keys or GPUs required
```

Studies 02 and 06 additionally require [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve);
Study 07 requires [simpleRL-reason](https://github.com/hkust-nlp/simpleRL-reason) and its verl backend.

## External components

| Component | Use | License |
|---|---|---|
| Mathlib4 | formal library | Apache-2.0 |
| LeanDojo / LeanCopilot | proof interaction | MIT |
| OpenEvolve | program search | Apache-2.0 |
| simpleRL-reason | RLVR recipe | MIT |
| NeMo-Skills | evaluation harness | Apache-2.0 |
| PRM800K | step-label convention | MIT |

Model weights carry their own licenses (e.g. the DeepSeek Model Agreement), which govern any deployment.

## License

MIT. See [LICENSE](LICENSE).
