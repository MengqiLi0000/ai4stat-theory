"""Verifiable reward: 1 if the last boxed expression is symbolically equivalent to the reference.

The signature ``compute_score(data_source, solution_str, ground_truth, extra_info)``
matches the custom reward-function interface used by verl, on which
simpleRL-reason is built; ``ground_truth`` is a JSON string with keys
``answer`` and ``symbols``.
"""
from __future__ import annotations

import json
from typing import Optional

from ai4stat.symcheck import equivalent, extract_boxed


def score(response: str, answer: str, symbols) -> float:
    boxed = extract_boxed(response)
    if boxed is None:
        return 0.0
    return 1.0 if equivalent(boxed, answer, symbols) else 0.0


def compute_score(data_source: str, solution_str: str, ground_truth: str,
                  extra_info: Optional[dict] = None) -> float:
    gt = json.loads(ground_truth)
    return score(solution_str, gt["answer"], gt["symbols"])
