# Data schema

## Problems (`problems/*.jsonl`)
| field | type | description |
|---|---|---|
| `id` | str | stable identifier |
| `topic` | str | `minimax`, `bootstrap`, `ecdf`, `ustat`, `kde`, … |
| `statement` | str | problem text (original; not drawn from textbooks or prior exams) |
| `reference_solution` | str | expert solution |
| `final_answer` | str \| null | closed-form answer when one exists |

## Solutions (`runs/p04/solutions.jsonl`, produced by `run_solvers.py`)
`{problem_id, model, sample, steps: [str]}` — solutions are segmented into steps on blank lines.

## Step labels (`labels/*.jsonl`, produced by experts)
`{problem_id, model, sample, step_index, label}` with `label ∈ {1 (valid), 0 (neutral), -1 (invalid)}`,
following the PRM800K convention. Each solution is labelled by two experts; disagreements are adjudicated.

## Grades (`runs/p04/grades.jsonl`, produced by `run_graders.py`)
`{problem_id, solver, sample, grader, step_index, p_valid}` — grader's probability that the step is valid.
