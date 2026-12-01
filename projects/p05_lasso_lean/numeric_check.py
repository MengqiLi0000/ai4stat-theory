"""Numerical companion to the formal Lasso oracle inequality.

Checks, by simulation, the statement formalized in
``lean/AI4StatTheory/Lasso.lean`` (Wainwright 2019, Thm 7.13(a)): if
(1/n)||X v||^2 >= kappa ||v||^2 on the cone C_3(S) and lambda >= 2 ||X^T w / n||_inf,
then every Lagrangian Lasso solution satisfies ||b_hat - b*||_2 <= (3/kappa) sqrt(s) lambda.

With n > p the minimum eigenvalue of X^T X / n is a valid (conservative) RE
constant, so the hypothesis can be certified exactly in simulation.
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import Lasso


def trial(n: int, p: int, s: int, sigma: float, rng: np.random.Generator, lam_mult: float = 1.0):
    X = rng.standard_normal((n, p))
    beta = np.zeros(p)
    beta[:s] = rng.choice([-1.0, 1.0], s) * rng.uniform(0.5, 2.0, s)
    w = sigma * rng.standard_normal(n)
    y = X @ beta + w
    kappa = float(np.linalg.eigvalsh(X.T @ X / n)[0])
    lam = lam_mult * 2 * sigma * np.sqrt(2 * np.log(p) / n)
    good_event = lam >= 2 * np.max(np.abs(X.T @ w / n))
    # sklearn objective (1/(2n))||y - Xb||^2 + alpha ||b||_1 matches the Lagrangian Lasso.
    bhat = Lasso(alpha=lam, fit_intercept=False, tol=1e-10, max_iter=200000).fit(X, y).coef_
    err = float(np.linalg.norm(bhat - beta))
    bound = 3.0 / kappa * np.sqrt(s) * lam
    return good_event, err, bound


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--p", type=int, default=100)
    ap.add_argument("--s", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    good = held = 0
    ratios = []
    for _ in range(args.reps):
        g, err, bound = trial(args.n, args.p, args.s, args.sigma, rng)
        if g:
            good += 1
            held += err <= bound + 1e-9
            ratios.append(err / bound)
    print(f"good event: {good}/{args.reps}; bound held on good event: {held}/{good}; "
          f"median err/bound: {np.median(ratios):.3f}")


if __name__ == "__main__":
    main()
