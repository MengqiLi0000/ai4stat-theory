"""Derivation-falsification loop.

A model proposes a closed-form limit as a SymPy expression; the proposal is
compared against simulation at increasing n with gamma = p/n fixed. A
discrepancy is declared only when it fails to shrink with n (finite-size
control). Discrepancies are returned to the model as numerical evidence.
"""
from __future__ import annotations

import argparse
import json
from typing import Callable, Dict, List

import numpy as np

from ai4stat.models import ChatClient, load_roster
from ai4stat.symcheck import extract_boxed, parse
from projects.p08_rmt import simulate

TASKS: Dict[str, Dict] = {
    "bbp_eigenvalue": {
        "prompt": ("Let x_1..x_n be i.i.d. N(0, Sigma) in R^p with Sigma = I + (ell - 1) v v^T, |v| = 1, ell > 1. "
                   "As n, p -> infinity with p/n -> gamma, give the almost-sure limit of the largest eigenvalue "
                   "of the sample covariance in the supercritical regime ell > 1 + sqrt(gamma), as an expression "
                   "in ell and gamma inside \\boxed{}."),
        "symbols": ["ell", "gamma"],
        "points": [{"ell": 3.0, "gamma": 0.5}, {"ell": 4.0, "gamma": 1.0}, {"ell": 6.0, "gamma": 2.0}],
        "simulate": lambda pt, n, rng: simulate.spiked_top(pt["ell"], n, int(pt["gamma"] * n), 4, rng)[0],
    },
    "ridgeless_overparam": {
        "prompt": ("Linear model y = x^T beta + eps, x ~ N(0, I_p), eps ~ N(0, sigma2), ||beta||^2 = r2. "
                   "With n samples and p/n -> gamma > 1, give the limiting out-of-sample excess risk of the "
                   "minimum-norm least-squares interpolator as an expression in gamma, r2 and sigma2 inside \\boxed{}."),
        "symbols": ["gamma", "r2", "sigma2"],
        "points": [{"gamma": 2.0, "r2": 1.0, "sigma2": 0.5}, {"gamma": 4.0, "r2": 2.0, "sigma2": 1.0}],
        "simulate": lambda pt, n, rng: simulate.ridgeless(n, int(pt["gamma"] * n), pt["r2"], pt["sigma2"], 6, rng),
    },
}


def falsify(expr_str: str, task: Dict, ns=(100, 200, 400), seed: int = 0, tol: float = 0.05) -> List[Dict]:
    expr = parse(expr_str, task["symbols"])
    rng = np.random.default_rng(seed)
    evidence = []
    for pt in task["points"]:
        pred = float(expr.evalf(subs={s: pt[str(s)] for s in expr.free_symbols}))
        gaps = []
        for n in ns:
            sim = task["simulate"](pt, n, rng)
            gaps.append(abs(sim - pred) / max(abs(pred), 1e-9))
        shrinking = gaps[-1] < 0.7 * gaps[0] or gaps[-1] < tol
        evidence.append({"point": pt, "prediction": pred, "relative_gaps": gaps,
                         "consistent": bool(shrinking and gaps[-1] < 3 * tol)})
    return evidence


def run(model: str, task_name: str, rounds: int = 3) -> Dict:
    task = TASKS[task_name]
    client = ChatClient(load_roster()[model])
    messages = [{"role": "user", "content": task["prompt"]}]
    history = []
    for r in range(rounds):
        reply = client.complete(messages, max_tokens=16000)[0]
        boxed = extract_boxed(reply)
        if boxed is None:
            history.append({"round": r, "status": "no_answer"})
            break
        try:
            evidence = falsify(boxed, task)
        except Exception as exc:
            history.append({"round": r, "answer": boxed, "status": f"unparsable: {exc!r}"})
            break
        ok = all(e["consistent"] for e in evidence)
        history.append({"round": r, "answer": boxed, "evidence": evidence, "status": "pass" if ok else "fail"})
        if ok:
            break
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Simulation disagrees with the proposed limit:\n"
                      + json.dumps(evidence, indent=1) + "\nRevise the derivation and give a corrected \\boxed{} answer."}]
    return {"model": model, "task": task_name, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    for m in args.models:
        for t in args.tasks:
            print(json.dumps(run(m, t, args.rounds)))


if __name__ == "__main__":
    main()
