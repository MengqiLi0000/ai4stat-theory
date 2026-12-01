"""OpenEvolve evaluator: fitness is the negative mean log relative MISE.

Relative MISE is the candidate's MISE divided by the Silverman baseline on the
same samples, so a score of 0 means parity and positive values mean
improvement. Only TRAIN densities enter the fitness; HELDOUT densities are
reported separately and must never be used for selection.
"""
from __future__ import annotations

import importlib.util
import signal
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from projects.p02_kde_bandwidth import densities as D  # noqa: E402
from projects.p02_kde_bandwidth.selectors import silverman  # noqa: E402

NS = (100, 400, 1600)
REPS = 8
TIME_LIMIT_S = 120


def _load(program_path: str):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.select_bandwidth


def _score(select, names, seed: int) -> float:
    rng = np.random.default_rng(seed)
    logs = []
    for name in names:
        dens = D.get(name)
        for n in NS:
            for _ in range(REPS):
                x = dens.sample(n, rng)
                h = float(select(x.copy()))
                if not np.isfinite(h) or h <= 0:
                    return -10.0
                logs.append(np.log(D.ise(dens, x, h) / D.ise(dens, x, silverman(x))))
    return float(-np.mean(logs))


def evaluate(program_path: str) -> dict:
    def _timeout(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(TIME_LIMIT_S)
    try:
        select = _load(program_path)
        train = _score(select, D.TRAIN, seed=1)
        heldout = _score(select, D.HELDOUT, seed=2)
        length = len(Path(program_path).read_text())
        combined = train - 1e-5 * length
        return {"combined_score": combined, "train_score": train,
                "heldout_score": heldout, "program_length": length}
    except Exception as exc:  # any failure is a zero-fitness candidate
        return {"combined_score": -10.0, "error": repr(exc)}
    finally:
        signal.alarm(0)
