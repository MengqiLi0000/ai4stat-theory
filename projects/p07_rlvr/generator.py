"""Procedurally generated concentration-inequality problems with verifiable answers.

Each family is parameterized so that answers are symbolic expressions checked
by ``ai4stat.symcheck.equivalent``. Families listed in HELDOUT_FAMILIES are
excluded from RL training and used only to measure transfer.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List

INSTRUCTION = "Give the final answer as a single closed-form expression inside \\boxed{}."


@dataclass
class Problem:
    family: str
    prompt: str
    answer: str            # SymPy-parsable reference answer
    symbols: List[str]     # free symbols in the answer, assumed positive


def hoeffding_sample_size(r: random.Random) -> Problem:
    a, b = r.choice([(0, 1), (-1, 1), (0, 2), (-2, 3)])
    return Problem(
        "hoeffding",
        f"Let X_1, ..., X_n be i.i.d. random variables taking values in [{a}, {b}] with mean mu. "
        f"Using Hoeffding's inequality for the one-sided deviation P(Xbar - mu >= t), give the smallest "
        f"n (as a real-valued expression in t and delta) that guarantees this probability is at most delta. "
        + INSTRUCTION,
        f"({b - a})**2*log(1/delta)/(2*t**2)", ["t", "delta"])


def subgaussian_quantile(r: random.Random) -> Problem:
    k = r.choice([1, 2, 3])
    return Problem(
        "subgaussian_tail",
        f"A centered random variable X satisfies P(|X| >= u) <= 2 exp(-u^2 / (2 sigma^2)) for all u > 0. "
        f"Give the threshold u (in terms of sigma and delta) at which this bound equals delta/{k}. " + INSTRUCTION,
        f"sigma*sqrt(2*log(2*{k}/delta))", ["sigma", "delta"])


def gaussian_max(r: random.Random) -> Problem:
    return Problem(
        "gaussian_max",
        "Let Z_1, ..., Z_p be (not necessarily independent) N(0, sigma^2) random variables. Using the "
        "moment-generating-function argument optimized over the free parameter, give the resulting upper "
        "bound on E[max_i Z_i] in terms of sigma and p. " + INSTRUCTION,
        "sigma*sqrt(2*log(p))", ["sigma", "p"])


def jl_dimension(r: random.Random) -> Problem:
    return Problem(
        "johnson_lindenstrauss",
        "In the Dasgupta-Gupta proof of the Johnson-Lindenstrauss lemma, a Gaussian projection to dimension k "
        "preserves all pairwise squared distances among N points within factor (1 +/- epsilon) with positive "
        "probability provided k >= c(epsilon) log N. Give c(epsilon). " + INSTRUCTION,
        "4/(epsilon**2/2 - epsilon**3/3)", ["epsilon"])


def matrix_bernstein(r: random.Random) -> Problem:
    d1, d2 = r.choice([(5, 5), (10, 20), (50, 3)])
    return Problem(
        "matrix_bernstein",
        f"Let S = sum_k X_k be a sum of independent, centered random {d1} x {d2} matrices with ||X_k|| <= L "
        f"almost surely and matrix variance statistic v. Give the rectangular matrix Bernstein tail bound on "
        f"P(||S|| >= t) (Tropp, 2015, Thm 6.1.1). " + INSTRUCTION,
        f"{d1 + d2}*exp(-(t**2/2)/(v + L*t/3))", ["t", "v", "L"])


def davis_kahan(r: random.Random) -> Problem:
    rr = r.choice([1, 2, 3])
    return Problem(
        "davis_kahan",
        f"In the Yu-Wang-Samworth (2015) variant of the Davis-Kahan theorem with r = {rr} eigenvectors, "
        f"eigengap delta, and perturbation E with operator norm e_op and Frobenius norm e_F satisfying "
        f"sqrt({rr})*e_op <= e_F, give the resulting bound on ||sin Theta||_F. " + INSTRUCTION,
        f"2*sqrt({rr})*e_op/delta", ["e_op", "delta"])


FAMILIES: Dict[str, Callable[[random.Random], Problem]] = {
    "hoeffding": hoeffding_sample_size,
    "subgaussian_tail": subgaussian_quantile,
    "gaussian_max": gaussian_max,
    "johnson_lindenstrauss": jl_dimension,
    "matrix_bernstein": matrix_bernstein,
    "davis_kahan": davis_kahan,
}
HELDOUT_FAMILIES = {"matrix_bernstein", "davis_kahan"}


def generate(n: int, split: str = "train", seed: int = 0) -> List[Problem]:
    names = [f for f in FAMILIES if (f in HELDOUT_FAMILIES) == (split == "heldout")]
    r = random.Random(seed)
    return [FAMILIES[r.choice(names)](r) for _ in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Write problems as JSONL.")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--split", choices=["train", "heldout"], default="train")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for p in generate(args.n, args.split, args.seed):
        print(json.dumps(asdict(p)))


if __name__ == "__main__":
    main()
