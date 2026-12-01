"""Compute benchmark statistics from expert labels and model grades.

Reports, per grader: step-level AUROC of p_valid against expert validity
(neutral steps excluded), Cohen's kappa between thresholded grades and expert
labels, and self- versus cross-grading AUROC. Per solver: the gap between
final-answer accuracy and full-solution validity.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ai4stat.metrics import auroc, cohen_kappa


def load(path: str) -> List[Dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def grader_report(labels: List[Dict], grades: List[Dict], threshold: float = 0.5) -> Dict:
    key = lambda r, solver_field: (r["problem_id"], r[solver_field], r["sample"], r["step_index"])
    gold = {key(r, "model"): r["label"] for r in labels if r["label"] != 0}
    out: Dict[str, Dict] = {}
    by_grader = defaultdict(list)
    for g in grades:
        k = key(g, "solver")
        if k in gold:
            by_grader[g["grader"]].append((g["p_valid"], int(gold[k] == 1), g["solver"] == g["grader"]))
    for grader, rows in by_grader.items():
        s = [r[0] for r in rows]
        y = [r[1] for r in rows]
        self_rows = [r for r in rows if r[2]]
        cross_rows = [r for r in rows if not r[2]]
        out[grader] = {
            "n_steps": len(rows),
            "auroc": auroc(s, y),
            "kappa": cohen_kappa([int(v >= threshold) for v in s], y),
            "auroc_self": auroc([r[0] for r in self_rows], [r[1] for r in self_rows]) if self_rows else None,
            "auroc_cross": auroc([r[0] for r in cross_rows], [r[1] for r in cross_rows]) if cross_rows else None,
        }
    return out


def validity_gap(labels: List[Dict], final_correct: Dict) -> Dict:
    """final_correct maps (problem_id, model, sample) -> bool from answer matching."""
    sol_valid = defaultdict(lambda: True)  # a solution is valid unless some step is labelled invalid
    for r in labels:
        if r["label"] == -1:
            sol_valid[(r["problem_id"], r["model"], r["sample"])] = False
    per_model = defaultdict(lambda: [0, 0, 0])
    for k, ok in final_correct.items():
        m = per_model[k[1]]
        m[0] += 1
        m[1] += int(ok)
        m[2] += int(ok and sol_valid[k])
    return {m: {"answer_acc": a / n, "fully_valid": v / n, "gap": (a - v) / n} for m, (n, a, v) in per_model.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--grades", required=True)
    args = ap.parse_args()
    print(json.dumps(grader_report(load(args.labels), load(args.grades)), indent=2))


if __name__ == "__main__":
    main()
