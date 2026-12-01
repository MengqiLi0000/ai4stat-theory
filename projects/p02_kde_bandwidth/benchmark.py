"""Monte Carlo MISE benchmark for bandwidth selectors."""
from __future__ import annotations

import argparse
import json
from typing import Callable, Dict, Iterable

import numpy as np

from . import densities as D
from .selectors import BASELINES


def mise(selector: Callable[[np.ndarray], float], names: Iterable[str], ns: Iterable[int],
         reps: int = 20, seed: int = 0) -> Dict[str, Dict[int, float]]:
    rng = np.random.default_rng(seed)
    out: Dict[str, Dict[int, float]] = {}
    for name in names:
        dens = D.get(name)
        out[name] = {}
        for n in ns:
            errs = []
            for _ in range(reps):
                x = dens.sample(n, rng)
                h = float(selector(x))
                if not np.isfinite(h) or h <= 0:
                    errs.append(np.inf)
                    continue
                errs.append(D.ise(dens, x, h))
            out[name][n] = float(np.mean(errs))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ns", type=int, nargs="+", default=[100, 400, 1600])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--split", choices=["train", "heldout", "all"], default="all")
    args = ap.parse_args()
    names = {"train": D.TRAIN, "heldout": D.HELDOUT, "all": D.TRAIN + D.HELDOUT}[args.split]
    table = {k: mise(f, names, args.ns, args.reps) for k, f in BASELINES.items()}
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
