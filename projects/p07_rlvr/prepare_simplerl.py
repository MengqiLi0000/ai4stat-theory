"""Convert generated problems to the parquet layout expected by verl / simpleRL-reason.

Requires pandas and pyarrow. Each row carries ``prompt`` (chat messages),
``data_source``, and ``reward_model.ground_truth`` (JSON consumed by
``reward.compute_score``).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from projects.p07_rlvr.generator import generate


def rows(split: str, n: int, seed: int):
    for i, p in enumerate(generate(n, split, seed)):
        yield {
            "data_source": f"ai4stat/{p.family}",
            "prompt": [{"role": "user", "content": p.prompt}],
            "ability": "math",
            "reward_model": {"style": "rule",
                             "ground_truth": json.dumps({"answer": p.answer, "symbols": p.symbols})},
            "extra_info": {"index": i, "split": split},
        }


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/p07")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=500)
    args = ap.parse_args()
    from pathlib import Path

    Path(args.out).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows("train", args.n_train, 0))).to_parquet(f"{args.out}/train.parquet")
    pd.DataFrame(list(rows("heldout", args.n_test, 1))).to_parquet(f"{args.out}/test.parquet")


if __name__ == "__main__":
    main()
