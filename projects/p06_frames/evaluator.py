"""OpenEvolve evaluator: mean ratio of coherence to the Welch bound over target sizes.

A ratio of 1 means an equiangular tight frame was found. Sizes for which ETF
existence is open or known to fail are the scientifically interesting targets;
results there are compared against best-known packings (see README).
"""
from __future__ import annotations

import importlib.util
import signal
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from projects.p06_frames.frames import coherence, welch_bound  # noqa: E402

TARGETS = [(3, 7), (4, 13), (5, 11), (5, 16), (6, 16), (6, 19), (7, 22), (8, 20), (8, 28), (10, 30)]
TIME_LIMIT_S = 300


def evaluate(program_path: str) -> dict:
    def _timeout(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(TIME_LIMIT_S)
    try:
        spec = importlib.util.spec_from_file_location("candidate", program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ratios = {}
        for d, N in TARGETS:
            F = np.asarray(mod.construct_frame(d, N))
            if F.shape != (d, N) or not np.all(np.isfinite(F)):
                return {"combined_score": 0.0, "error": f"bad shape/values at {(d, N)}"}
            ratios[f"{d}x{N}"] = coherence(F) / welch_bound(d, N)
        mean_ratio = float(np.mean(list(ratios.values())))
        return {"combined_score": 1.0 / mean_ratio, "mean_ratio": mean_ratio, **ratios}
    except Exception as exc:
        return {"combined_score": 0.0, "error": repr(exc)}
    finally:
        signal.alarm(0)
